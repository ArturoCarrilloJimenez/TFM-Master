"""ETL productivo de Sentimiento LLM para anexos SEC Form 8-K (reutilizando AnthropicSentimentEngine)."""

import argparse
import asyncio
from dataclasses import dataclass
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from articulos.etl_multisource import normalizar_fechas_ny
from articulos.models.sentiment import AnthropicSentimentEngine
from sec.procesador_exhibits import (
    aplicar_embudo_estructural_sec,
    preparar_entradas_sec,
    vincular_items_8k,
)
from shared.logging import Logger
from shared.parquet_cache import (
    cargar_parquet_cache,
    cargar_parquet_local_o_r2,
    guardar_parquet_cache,
    guardar_parquet_local_y_r2,
)

logger = Logger("ETLSentimientosSEC")

DEFAULT_EXHIBITS_S3_KEY: str = "raw/sec/8k-exhibits-2010-2023.parquet"
DEFAULT_8K_ITEMS_S3_KEY: str = "raw/sec/8k-2010-2023.parquet"
DEFAULT_EXHIBITS_LOCAL: Path = Path("data/raw/sec/8k-exhibits-2010-2023.parquet")
DEFAULT_8K_ITEMS_LOCAL: Path = Path("data/raw/sec/8k-2010-2023.parquet")

DEFAULT_SEC_CACHE_S3_KEY: str = "processed/sec/sentiment_cache.parquet"
DEFAULT_SEC_CACHE_LOCAL: Path = Path("data/sec_sentiment_cache.parquet")
DEFAULT_SEC_BATCH_STATE: Path = Path("data/sec_anthropic_batch_state.json")

DEFAULT_SEC_OUTPUT_S3_KEY: str = "processed/sec/8k-exhibits-sentiment-2010-2023.parquet"
DEFAULT_SEC_OUTPUT_LOCAL: Path = Path("data/sec_exhibits_sentiment.parquet")

# Tarifas oficiales Claude Haiku 5.5 con descuento Batch API -50% (USD por 1M tokens)
BATCH_IN_USD_1M: float = 0.05
BATCH_OUT_USD_1M: float = 0.25


@dataclass(frozen=True)
class SecETLPaths:
    """Rutas locales y en Cloudflare R2 para el ETL de sentimiento SEC 8-K."""

    exhibits_local: Path = DEFAULT_EXHIBITS_LOCAL
    exhibits_s3_key: str = DEFAULT_EXHIBITS_S3_KEY
    items_8k_local: Path = DEFAULT_8K_ITEMS_LOCAL
    items_8k_s3_key: str = DEFAULT_8K_ITEMS_S3_KEY
    cache_local: Path = DEFAULT_SEC_CACHE_LOCAL
    cache_s3_key: str = DEFAULT_SEC_CACHE_S3_KEY
    output_local: Path = DEFAULT_SEC_OUTPUT_LOCAL
    output_s3_key: str = DEFAULT_SEC_OUTPUT_S3_KEY
    batch_state_path: Path = DEFAULT_SEC_BATCH_STATE


def estimar_coste_batch_sec_usd(n_items: int, avg_in_tok: float = 662.0, avg_out_tok: float = 178.0) -> float:
    """Estima el coste USD en modo Anthropic Batch (-50%) usando el consumo medio medido en el piloto SEC."""
    return ((n_items * avg_in_tok) / 1e6) * BATCH_IN_USD_1M + ((n_items * avg_out_tok) / 1e6) * BATCH_OUT_USD_1M


def _registro_salida_sec(
    row: dict[str, Any],
    sent: dict[str, Any] | None = None,
    input_hash: str = "",
) -> dict[str, Any]:
    """Construye una fila homogénea SEC + sentimiento compatible con la capa Gold de artículos."""
    stage = str(row.get("funnel_stage") or "")
    out = {
        "accession_number": str(row.get("accession_number") or ""),
        "ticker": str(row.get("ticker") or ""),
        "company_name": str(row.get("company_name") or ""),
        "filing_date": str(row.get("filing_date") or ""),
        "report_date": str(row.get("report_date") or "")[:10],
        "acceptance_date_time": str(row.get("acceptance_date_time") or ""),
        "linked_item": str(row.get("linked_item") or ""),
        "resolved_8k_items": str(row.get("resolved_8k_items") or ""),
        "exhibit_type": str(row.get("exhibit_type") or ""),
        "exhibit_family": str(row.get("exhibit_family") or ""),
        "exhibit_description": str(row.get("exhibit_description") or ""),
        "funnel_stage": stage,
        "input_hash": input_hash,
    }
    if sent is not None:
        out.update(
            {
                "sentiment_label": int(sent["sentiment_label"]),
                "sentiment_score": float(sent["sentiment_score"]),
                "p_pos": float(sent["p_pos"]),
                "p_neg": float(sent["p_neg"]),
                "p_neu": float(sent["p_neu"]),
                "sentiment_motivo": str(sent["sentiment_motivo"]),
                "sentiment_model": str(sent["sentiment_model"]),
                "sentiment_prompt_ver": str(sent["sentiment_prompt_ver"]),
            }
        )
    else:
        out.update(
            {
                "sentiment_label": 0,
                "sentiment_score": 0.0,
                "p_pos": 0.0,
                "p_neg": 0.0,
                "p_neu": 1.0,
                "sentiment_motivo": stage or "deterministic_neutral",
                "sentiment_model": "deterministic_funnel",
                "sentiment_prompt_ver": "sec_funnel_v1",
            }
        )
    return out


def _enviar_batch_sec(
    llm: AnthropicSentimentEngine,
    requests_list: list[dict[str, Any]],
    chunk_map: dict[str, list[str]],
    batch_state_path: Path,
) -> str:
    """Envía el Message Batch a Anthropic y persiste su estado local."""
    resp_batch = llm.enviar_batch(requests_list)
    active_batch_id = str(resp_batch["id"])
    batch_state_path.parent.mkdir(parents=True, exist_ok=True)
    batch_state_path.write_text(
        json.dumps(
            {
                "batch_id": active_batch_id,
                "model": llm.model,
                "prompt_version": llm.prompt_version,
                "domain": llm.domain,
                "total_requests": len(requests_list),
                "chunk_map": chunk_map,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(f"Batch SEC enviado a Anthropic -> batch_id=[{active_batch_id}] ({len(requests_list)} chunks).")
    return active_batch_id


async def _recolectar_batch_sec(
    llm: AnthropicSentimentEngine,
    batch_state_path: Path,
    batch_id: str | None,
    poll_interval_s: int,
) -> dict[str, dict[str, Any]]:
    """Espera a que finalice el Batch en Anthropic y descarga los resultados."""
    if not batch_state_path.exists():
        raise FileNotFoundError(f"No existe estado Batch SEC en {batch_state_path}.")
    state_data = json.loads(batch_state_path.read_text(encoding="utf-8"))
    raw_id = batch_id or state_data["batch_id"]
    active_batch_id = re.sub(r"[^A-Za-z0-9_-]", "", str(raw_id))
    chunk_map_saved = state_data["chunk_map"]

    while True:
        info = llm.consultar_batch(active_batch_id)
        status = info.get("processing_status")
        logger.info(f"Estado Batch SEC [{active_batch_id}]: {status}")
        if status == "ended":
            results_url = info.get("results_url")
            if not results_url:
                raise RuntimeError(f"Batch {active_batch_id} finalizado sin results_url.")
            nuevos, chunks_ok, chunks_err = llm.descargar_resultados_batch(results_url, chunk_map_saved)
            logger.info(f"Batch SEC completado -> chunks OK={chunks_ok}, err={chunks_err}, nuevos={len(nuevos)}.")
            return nuevos
        await asyncio.sleep(poll_interval_s)


def _consolidar_registros_sec(
    llm_rows: list[dict[str, Any]],
    row_hashes: list[str],
    det_neutral_rows: list[dict[str, Any]],
    cache_actual: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combina predicciones LLM + neutros deterministas y normaliza timestamps a America/New_York."""
    registros_finales = [
        _registro_salida_sec(row, sent=cache_actual.get(h), input_hash=h)
        for row, h in zip(llm_rows, row_hashes)
    ] + [_registro_salida_sec(row, sent=None, input_hash="") for row in det_neutral_rows]

    if not registros_finales:
        return []

    df_norm = pd.DataFrame(registros_finales)
    # Fallback a filing_date (ISO medianoche UTC) si faltara acceptance_date_time en pandas 3
    df_norm["_ts_src"] = df_norm["acceptance_date_time"].where(
        df_norm["acceptance_date_time"].astype(str).str.strip() != "",
        df_norm["filing_date"].astype(str).str.slice(0, 10) + "T00:00:00.000Z",
    )
    df_norm = normalizar_fechas_ny(df_norm, source_col="_ts_src", preserve_utc_str_col=None).drop(columns=["_ts_src"])
    return df_norm.to_dict(orient="records")


async def ejecutar_sentimiento_sec(
    engine: AnthropicSentimentEngine | None = None,
    cache_map: dict[str, dict[str, Any]] | None = None,
    batch_size: int = 10,
    realtime: bool = False,
    step: str = "all",
    dry_run: bool = False,
    wait: bool = True,
    poll_interval_s: int = 30,
    batch_id: str | None = None,
    paths: SecETLPaths | None = None,
) -> dict[str, Any]:
    """Ejecuta el pipeline independiente de sentimiento SEC Form 8-K (embudo $0 + Batch/Realtime)."""
    p = paths or SecETLPaths()
    rows_ex = await cargar_parquet_local_o_r2(p.exhibits_local, p.exhibits_s3_key, nombre="8k-exhibits")
    rows_8k = await cargar_parquet_local_o_r2(p.items_8k_local, p.items_8k_s3_key, nombre="8k-items")
    if not rows_ex or not rows_8k:
        raise RuntimeError("No se pudieron cargar los parquets SEC desde disco local ni desde R2.")

    rel_rows = aplicar_embudo_estructural_sec(vincular_items_8k(rows_ex, rows_8k))
    llm_rows = [r for r in rel_rows if r["funnel_stage"] == "llm_target"]
    det_neutral_rows = [r for r in rel_rows if r["funnel_stage"] == "deterministic_neutral_legal_debt"]

    llm = engine or AnthropicSentimentEngine(prompt_version="sec_v2_rules", domain="sec")
    cache_actual = dict(cache_map) if cache_map is not None else await cargar_parquet_cache("input_hash", p.cache_local, p.cache_s3_key)

    row_hashes, unicas = preparar_entradas_sec(llm_rows, model=llm.model, prompt_version=llm.prompt_version, max_chars_ctx=1200)
    pendientes = [e for h, e in unicas.items() if h not in cache_actual]
    requests_list, chunk_map = llm.construir_batch_requests(pendientes, batch_size=batch_size)
    est_usd = estimar_coste_batch_sec_usd(len(pendientes))

    logger.info(
        f"Resumen SEC 8-K -> Brutos: {len(rel_rows):,} | Neutros deuda/legal ($0): {len(det_neutral_rows):,} | "
        f"LLM target: {len(llm_rows):,} | En caché ($0): {len(unicas) - len(pendientes):,} | "
        f"Pendientes API: {len(pendientes):,} ({len(requests_list):,} lotes de {batch_size}) | "
        f"Coste Batch est.: ~${est_usd:.4f}"
    )

    if dry_run or (not realtime and step == "prepare"):
        return {
            "status": "prepared",
            "total_exhibits": len(rel_rows),
            "deterministic_neutral": len(det_neutral_rows),
            "llm_target": len(llm_rows),
            "pendientes": len(pendientes),
            "lotes_batch": len(requests_list),
            "coste_estimado_usd": round(est_usd, 4),
            "cache_map": cache_actual,
        }

    if realtime and pendientes:
        cache_actual.update(await asyncio.to_thread(llm.clasificar_realtime, pendientes, batch_size))
        await guardar_parquet_cache(cache_actual, p.cache_local, p.cache_s3_key, "sentimiento_sec")
    elif not realtime and pendientes:
        active_batch_id = batch_id
        if step in {"all", "submit"}:
            active_batch_id = _enviar_batch_sec(llm, requests_list, chunk_map, p.batch_state_path)
            if step == "submit" or not wait:
                return {
                    "status": "submitted",
                    "batch_id": active_batch_id,
                    "lotes_batch": len(requests_list),
                    "pendientes": len(pendientes),
                }
        if step in {"all", "collect"}:
            nuevos = await _recolectar_batch_sec(llm, p.batch_state_path, active_batch_id, poll_interval_s)
            cache_actual.update(nuevos)
            await guardar_parquet_cache(cache_actual, p.cache_local, p.cache_s3_key, "sentimiento_sec")

    registros_finales = _consolidar_registros_sec(llm_rows, row_hashes, det_neutral_rows, cache_actual)
    await guardar_parquet_local_y_r2(registros_finales, p.output_local, p.output_s3_key, nombre="sec_exhibits_sentiment")
    return {
        "status": "completed",
        "total_output_rows": len(registros_finales),
        "llm_scored": sum(1 for h in row_hashes if h in cache_actual),
        "deterministic_neutral": len(det_neutral_rows),
        "output_local": str(p.output_local),
        "output_s3_key": p.output_s3_key,
    }


def main(argv: list[str] | None = None) -> None:
    """Punto de entrada CLI para ejecutar el ETL independiente de sentimiento SEC Form 8-K."""
    parser = argparse.ArgumentParser(description="ETL de sentimiento LLM para anexos SEC Form 8-K.")
    parser.add_argument("--exhibits-s3-key", default=DEFAULT_EXHIBITS_S3_KEY, help="Clave R2 Bronze de anexos 8-K.")
    parser.add_argument("--items-8k-s3-key", default=DEFAULT_8K_ITEMS_S3_KEY, help="Clave R2 Bronze de ítems 8-K.")
    parser.add_argument("--output-s3-key", default=DEFAULT_SEC_OUTPUT_S3_KEY, help="Clave R2 Silver destino.")
    parser.add_argument("--dry-run", action="store_true", help="Simula conteos y coste estimado sin llamar APIs ni escribir R2.")
    parser.add_argument("--realtime", action="store_true", help="Usa inferencia síncrona en lugar de Batch API (-50%%).")
    parser.add_argument("--step", choices=["all", "prepare", "submit", "collect"], default="all")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--poll-interval", type=int, default=30)
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--batch-id", type=str, default=None)
    args = parser.parse_args(argv)

    default_paths = SecETLPaths()
    paths = SecETLPaths(
        exhibits_s3_key=args.exhibits_s3_key,
        exhibits_local=(
            default_paths.exhibits_local
            if args.exhibits_s3_key == DEFAULT_EXHIBITS_S3_KEY
            else Path("data") / Path(args.exhibits_s3_key).name
        ),
        items_8k_s3_key=args.items_8k_s3_key,
        items_8k_local=(
            default_paths.items_8k_local
            if args.items_8k_s3_key == DEFAULT_8K_ITEMS_S3_KEY
            else Path("data") / Path(args.items_8k_s3_key).name
        ),
        output_s3_key=args.output_s3_key,
        output_local=(
            default_paths.output_local
            if args.output_s3_key == DEFAULT_SEC_OUTPUT_S3_KEY
            else Path("data") / Path(args.output_s3_key).name
        ),
    )

    res = asyncio.run(
        ejecutar_sentimiento_sec(
            batch_size=args.batch_size,
            realtime=args.realtime,
            step=args.step,
            dry_run=args.dry_run,
            wait=not args.no_wait,
            poll_interval_s=args.poll_interval,
            batch_id=args.batch_id,
            paths=paths,
        )
    )
    logger.info(f"Resultado ETL SEC: { {k: v for k, v in res.items() if k != 'cache_map'} }")


if __name__ == "__main__":
    main()
