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
    extraer_filings_sin_anexo,
    preparar_entradas_sec,
    vincular_items_8k,
)
from shared.ids import generar_record_id
from shared.logging import Logger
from shared.parquet_cache import (
    cargar_parquet_cache,
    cargar_parquet_local_o_r2,
    guardar_parquet_cache,
    guardar_parquet_local_y_r2,
)
from shared.tickets import TICKETS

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

DEFAULT_10K_10Q_S3_KEY: str = "raw/sec/10k-10q-2010-2023.parquet"
DEFAULT_10K_10Q_LOCAL: Path = Path("data/raw/sec/10k-10q-2010-2023.parquet")
DEFAULT_SEC_10K_10Q_OUTPUT_S3_KEY: str = "processed/sec/10k-10q-2010-2023.parquet"
DEFAULT_SEC_10K_10Q_OUTPUT_LOCAL: Path = Path("data/sec_10k_10q_silver.parquet")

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
    raw_10k_10q_local: Path = DEFAULT_10K_10Q_LOCAL
    raw_10k_10q_s3_key: str = DEFAULT_10K_10Q_S3_KEY
    output_10k_10q_local: Path = DEFAULT_SEC_10K_10Q_OUTPUT_LOCAL
    output_10k_10q_s3_key: str = DEFAULT_SEC_10K_10Q_OUTPUT_S3_KEY


def estimar_coste_batch_sec_usd(n_items: int, avg_in_tok: float = 662.0, avg_out_tok: float = 178.0) -> float:
    """Estima el coste USD en modo Anthropic Batch (-50%) usando el consumo medio medido en el piloto SEC."""
    return ((n_items * avg_in_tok) / 1e6) * BATCH_IN_USD_1M + ((n_items * avg_out_tok) / 1e6) * BATCH_OUT_USD_1M


def _normalizar_probabilidades(p_pos: float, p_neg: float, p_neu: float) -> tuple[float, float, float]:
    """Renormaliza las probabilidades de sentimiento si su suma se desvía >0.01 de 1.0."""
    vals = [max(0.0, float(p_pos)), max(0.0, float(p_neg)), max(0.0, float(p_neu))]
    total = sum(vals)
    if total > 0 and abs(total - 1.0) > 0.01:
        p0 = round(vals[0] / total, 4)
        p1 = round(vals[1] / total, 4)
        p2 = round(max(0.0, 1.0 - p0 - p1), 4)
        return p0, p1, p2
    return vals[0], vals[1], vals[2]


def _resolver_entidad_canonica(row: dict[str, Any]) -> tuple[str, str, str]:
    """Resuelve `(ticker, company_name, cik)` canónicos desde `shared.tickets.TICKETS`."""
    ticker = str(row.get("ticker") or "").strip().upper()
    meta = TICKETS.get(ticker, {})
    company_name = str(meta.get("name") or row.get("company_name") or "")
    cik = str(meta.get("cik") or "")
    return ticker, company_name, cik


def _registro_salida_sec(
    row: dict[str, Any],
    sent: dict[str, Any] | None = None,
    input_hash: str = "",
) -> dict[str, Any]:
    """Construye una fila homogénea SEC + sentimiento compatible con la capa Gold de artículos."""
    stage = str(row.get("funnel_stage") or "")
    acc = str(row.get("accession_number") or "")
    ticker, company_name, cik = _resolver_entidad_canonica(row)
    exhibit_type = str(row.get("exhibit_type") or "")
    source_ref = str(row.get("exhibit_url") or row.get("document_url") or exhibit_type).strip()
    out = {
        "record_id": generar_record_id(ticker, acc, source_ref),
        "accession_number": acc,
        "ticker": ticker,
        "company_name": company_name,
        "cik": cik,
        "filing_date": str(row.get("filing_date") or ""),
        "report_date": str(row.get("report_date") or "")[:10],
        "acceptance_date_time": str(row.get("acceptance_date_time") or ""),
        "linked_item": str(row.get("linked_item") or ""),
        "resolved_8k_items": str(row.get("resolved_8k_items") or ""),
        "exhibit_type": exhibit_type,
        "exhibit_family": str(row.get("exhibit_family") or ""),
        "exhibit_description": str(row.get("exhibit_description") or ""),
        "funnel_stage": stage,
        "input_hash": input_hash,
    }
    if sent is not None:
        p_pos, p_neg, p_neu = _normalizar_probabilidades(sent["p_pos"], sent["p_neg"], sent["p_neu"])
        out.update(
            {
                "sentiment_label": int(sent["sentiment_label"]),
                "sentiment_score": float(sent["sentiment_score"]),
                "p_pos": p_pos,
                "p_neg": p_neg,
                "p_neu": p_neu,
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


def _normalizar_timestamps_sec(registros: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normaliza `acceptance_date_time` (con fallback a `filing_date`) a America/New_York."""
    if not registros:
        return []
    df_norm = pd.DataFrame(registros)
    df_norm["_ts_src"] = df_norm["acceptance_date_time"].where(
        df_norm["acceptance_date_time"].astype(str).str.strip() != "",
        df_norm["filing_date"].astype(str).str.slice(0, 10) + "T00:00:00.000Z",
    )
    df_norm = normalizar_fechas_ny(df_norm, source_col="_ts_src", preserve_utc_str_col=None).drop(columns=["_ts_src"])
    return df_norm.to_dict(orient="records")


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
    return _normalizar_timestamps_sec(registros_finales)


def _normalizar_10k_10q_silver(rows_10k: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplica por `accession_number`, selecciona columnas Silver y normaliza timestamps NY."""
    vistos: set[str] = set()
    limpios: list[dict[str, Any]] = []
    for row in rows_10k:
        acc = str(row.get("accession_number") or "").strip()
        if not acc or acc in vistos:
            continue
        vistos.add(acc)
        ticker, company_name, cik = _resolver_entidad_canonica(row)
        form = str(row.get("form") or "")
        limpios.append(
            {
                "record_id": generar_record_id(ticker, acc, form),
                "accession_number": acc,
                "ticker": ticker,
                "company_name": company_name,
                "cik": cik,
                "form": form,
                "filing_date": str(row.get("filing_date") or "")[:10],
                "report_date": str(row.get("report_date") or "")[:10],
                "acceptance_date_time": str(row.get("acceptance_date_time") or ""),
            }
        )
    return _normalizar_timestamps_sec(limpios)


async def publicar_silver_10k_10q(paths: SecETLPaths | None = None) -> dict[str, Any]:
    """Promociona `raw/sec/10k-10q-2010-2023.parquet` a Silver con normalización horaria NY (coste $0)."""
    p = paths or SecETLPaths()
    rows_raw = await cargar_parquet_local_o_r2(p.raw_10k_10q_local, p.raw_10k_10q_s3_key, nombre="10k-10q")
    if not rows_raw:
        raise RuntimeError("No se pudo cargar el parquet Bronze 10k-10q desde disco local ni desde R2.")

    silver_rows = _normalizar_10k_10q_silver(rows_raw)
    await guardar_parquet_local_y_r2(
        silver_rows, p.output_10k_10q_local, p.output_10k_10q_s3_key, nombre="sec_10k_10q_silver"
    )
    logger.info(
        f"Silver SEC 10-K/10-Q publicado -> {len(silver_rows):,} filings en [{p.output_10k_10q_s3_key}]."
    )
    return {
        "status": "completed",
        "total_10k_10q_rows": len(silver_rows),
        "output_local": str(p.output_10k_10q_local),
        "output_s3_key": p.output_10k_10q_s3_key,
    }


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
    acc_cubiertos = {
        str(r.get("accession_number") or "")
        for r in rel_rows
        if r["funnel_stage"] in {"llm_target", "deterministic_neutral_legal_debt"}
    }
    body_rows = extraer_filings_sin_anexo(rows_8k, acc_cubiertos)
    all_rows = rel_rows + body_rows

    # Sin asunción de neutralidad heurística: todos los registros no duplicados/vacíos pasan por LLM
    # (reciclando caché existente y dejando fuera solo `dedup_secondary_ex99` y `discard_empty_or_error`).
    llm_rows = [
        r
        for r in all_rows
        if r["funnel_stage"]
        in {
            "llm_target",
            "llm_target_body",
            "deterministic_neutral_legal_debt",
            "deterministic_neutral_body",
        }
    ]
    det_neutral_rows: list[dict[str, Any]] = []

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
    parser.add_argument("--raw-10k-10q-s3-key", default=DEFAULT_10K_10Q_S3_KEY, help="Clave R2 Bronze 10-K/10-Q.")
    parser.add_argument("--output-10k-10q-s3-key", default=DEFAULT_SEC_10K_10Q_OUTPUT_S3_KEY, help="Clave R2 Silver 10-K/10-Q.")
    parser.add_argument("--dry-run", action="store_true", help="Simula conteos y coste estimado sin llamar APIs ni escribir R2.")
    parser.add_argument("--realtime", action="store_true", help="Usa inferencia síncrona en lugar de Batch API (-50%%).")
    parser.add_argument("--step", choices=["all", "prepare", "submit", "collect"], default="all")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--poll-interval", type=int, default=30)
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--batch-id", type=str, default=None)
    parser.add_argument(
        "--only-10kq",
        action="store_true",
        help="Publica únicamente el catálogo Silver 10-K/10-Q (coste $0, sin ejecutar 8-K).",
    )
    parser.add_argument(
        "--include-10kq",
        action="store_true",
        help="Publica también el catálogo Silver 10-K/10-Q tras consolidar los 8-K.",
    )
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
        raw_10k_10q_s3_key=args.raw_10k_10q_s3_key,
        raw_10k_10q_local=(
            default_paths.raw_10k_10q_local
            if args.raw_10k_10q_s3_key == DEFAULT_10K_10Q_S3_KEY
            else Path("data") / Path(args.raw_10k_10q_s3_key).name
        ),
        output_10k_10q_s3_key=args.output_10k_10q_s3_key,
        output_10k_10q_local=(
            default_paths.output_10k_10q_local
            if args.output_10k_10q_s3_key == DEFAULT_SEC_10K_10Q_OUTPUT_S3_KEY
            else Path("data") / Path(args.output_10k_10q_s3_key).name
        ),
    )

    if args.only_10kq:
        res_10k = asyncio.run(publicar_silver_10k_10q(paths=paths))
        logger.info(f"Resultado Silver 10-K/10-Q: {res_10k}")
        return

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
    if args.include_10kq and not args.dry_run:
        res["silver_10k_10q"] = asyncio.run(publicar_silver_10k_10q(paths=paths))
    logger.info(f"Resultado ETL SEC: { {k: v for k, v in res.items() if k != 'cache_map'} }")


if __name__ == "__main__":
    main()
