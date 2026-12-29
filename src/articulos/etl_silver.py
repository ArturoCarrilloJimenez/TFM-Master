"""Orquestador ETL Silver: encadena Categorización (`etl_categorizador`) + Sentimiento (`etl_sentimientos`)."""

import argparse
import asyncio
from collections.abc import Iterable
from datetime import date
from pathlib import Path
import time
from typing import Any

import pandas as pd

from articulos.etl_categorizador import (
    DEFAULT_CAT_CACHE_S3_KEY,
    DEFAULT_CATEGORIZED_S3_KEY,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_INPUT_S3_KEY,
    DEFAULT_LOCAL_CAT_CACHE_PATH,
    categorizar_relevantes_realtime,
    ejecutar_categorizacion,
)
from articulos.etl_multisource import MARKET_TZ, normalizar_fechas_ny
from articulos.etl_sentimientos import (
    DEFAULT_BATCH_STATE_PATH,
    DEFAULT_CACHE_S3_KEY,
    DEFAULT_LOCAL_CACHE_PATH,
    analizar_sentimiento_realtime,
    cargar_cache_sentimiento,
    ejecutar_sentimiento_batch,
    guardar_cache_sentimiento,
)
from articulos.models.categorizador import CategorizadorArticulos, is_running_in_lambda
from articulos.models.sentiment import AnthropicSentimentEngine
from config.settings import settings
from dependencies.dependencies import get_compactor, get_storage_repository
from mercado.etl_silver import DEFAULT_SILVER_STOCKS_S3_KEY, _to_date
from shared.logging import Logger
from shared.parquet_cache import guardar_parquet_local_y_r2

logger = Logger("ETLSilverArticulos")

# Poda Silver: elimina textos crudos redundantes y `article` extenso tras extraer `process_text` e `input_hash`
COLUMNAS_DESCARTAR_SILVER: set[str] = {"text", "publisher", "url", "source_dataset", "article"}

DEFAULT_OUTPUT_S3_KEY: str = "processed/huggingface/multisource_bancos_2010_2023.parquet"
DEFAULT_LOCAL_OUTPUT_PATH: Path = Path("data/silver_articulos_multisource_2010_2023.parquet")


async def cargar_sesiones_nyse(
    stocks_s3_key: str = DEFAULT_SILVER_STOCKS_S3_KEY,
    stocks_local_path: Path | None = None,
) -> set[date]:
    """Carga el calendario canónico de sesiones NYSE desde Silver Stocks (R2 por defecto o ruta explícita).

    No utiliza rutas locales implícitas ni fallbacks silenciosos: si el recurso explícito o remoto
    no está disponible o no contiene sesiones válidas, lanza un error explícito.

    Args:
        stocks_s3_key: Clave S3/R2 canónica de Silver Stocks (`processed/yfinance/stocks_2009_2023.parquet`).
        stocks_local_path: Ruta local explícita opcional. Si se especifica, debe existir en disco.

    Returns:
        Conjunto no vacío de fechas hábiles NYSE (`datetime.date`).
    """
    compactor = get_compactor()
    if stocks_local_path is not None:
        if not stocks_local_path.exists():
            raise FileNotFoundError(f"Silver Stocks explícito no encontrado en disco: [{stocks_local_path}].")
        raw_bytes = stocks_local_path.read_bytes()
    else:
        repo = get_storage_repository()
        try:
            raw_bytes = await repo.get(stocks_s3_key)
        finally:
            await repo.close()

    rows = compactor.decompact(raw_bytes)
    sessions = {_to_date(r["session_date"]) for r in rows if r.get("session_date") is not None}
    if not sessions:
        raise ValueError("El dataset Silver Stocks no contiene fechas `session_date` válidas para el calendario NYSE.")
    return sessions


def normalizar_timestamps_silver_noticias(
    records: list[dict[str, Any]],
    nyse_sessions: Iterable[date],
) -> tuple[list[dict[str, Any]], int]:
    """Estandariza timestamps Silver de noticias y reclasifica marcas `00:00:xx`/`00:01:00 ET` en sesiones NYSE.

    Reutiliza `normalizar_fechas_ny` cuando los registros de entrada aún no traen contrato horario
    (`datetime`/`has_exact_time`) y aplica la regla Point-in-Time (`ADR-NEWS-06`):
    - Reclasifica a `date_only` (`has_exact_time=False`, `market_session="date_only"`, `00:00:00 ET`
      del mismo día calendario ET) exclusivamente las noticias con hora `00:00:xx` o `00:01:00 ET`
      en fechas pertenecientes a `nyse_sessions`.
    - Conserva intactas las ediciones de fin de semana y festivos bursátiles, así como el 100 % de
      `record_id`, textos, `input_hash` y scores de sentimiento.

    Args:
        records: Lista de registros Silver (o pre-Silver) de noticias.
        nyse_sessions: Calendario obligatorio y no vacío de fechas hábiles NYSE (`datetime.date`).

    Returns:
        Tupla `(registros_normalizados, total_reclasificados)`.
    """
    nyse_set = {_to_date(d) for d in nyse_sessions}
    if not nyse_set:
        raise ValueError("`nyse_sessions` es obligatorio y no puede estar vacío en Silver de noticias.")
    if not records:
        return [], 0

    needs_base_norm = any(("datetime" not in r) or ("has_exact_time" not in r) for r in records)
    if needs_base_norm:
        df_time = pd.DataFrame([{"date": r.get("date"), "datetime": r.get("datetime")} for r in records])
        if len(df_time) != len(records):
            raise ValueError("Inconsistencia de longitud al normalizar timestamps de noticias.")
        df_norm = normalizar_fechas_ny(df_time, source_col="date", preserve_utc_str_col=None)
        if len(df_norm) != len(records):
            raise ValueError("Existen timestamps inválidos no parseables en registros candidatos a Silver.")
        dt_ny = df_norm["datetime"].dt.as_unit("us").reset_index(drop=True)
        has_exact = df_norm["has_exact_time"].astype(bool).reset_index(drop=True)
        mkt_sess = df_norm["market_session"].astype(str).reset_index(drop=True)
        date_str = df_norm["date"].astype(str).reset_index(drop=True)
    else:
        dt_ny = pd.to_datetime([r["datetime"] for r in records], utc=True).tz_convert(MARKET_TZ).as_unit("us")
        dt_ny = pd.Series(dt_ny)
        has_exact = pd.Series([bool(r["has_exact_time"]) for r in records], dtype=bool)
        mkt_sess = pd.Series([str(r.get("market_session", "")) for r in records], dtype="object")
        date_str = pd.Series([str(r.get("date", "")) for r in records], dtype="object")

    is_midnight_et = (dt_ny.dt.hour == 0) & (
        (dt_ny.dt.minute == 0) | ((dt_ny.dt.minute == 1) & (dt_ny.dt.second == 0))
    )
    in_nyse = pd.Series([d in nyse_set for d in dt_ny.dt.date], dtype=bool)
    mask_recl = has_exact & is_midnight_et & in_nyse
    n_recl = int(mask_recl.sum())

    if n_recl > 0:
        dt_midnight = dt_ny.dt.normalize()
        dt_ny = dt_ny.where(~mask_recl, dt_midnight)
        date_str = date_str.where(~mask_recl, dt_midnight.dt.strftime("%Y-%m-%d %H:%M:%S"))
        has_exact = has_exact.where(~mask_recl, False)
        mkt_sess = mkt_sess.where(~mask_recl, "date_only")

    out: list[dict[str, Any]] = []
    for idx, row in enumerate(records):
        if needs_base_norm or bool(mask_recl.iloc[idx]):
            updated = dict(row)
            updated["date"] = str(date_str.iloc[idx])
            updated["datetime"] = dt_ny.iloc[idx]
            updated["has_exact_time"] = bool(has_exact.iloc[idx])
            updated["market_session"] = str(mkt_sess.iloc[idx])
            out.append(updated)
        else:
            out.append(dict(row))

    return out, n_recl


def resolver_modo_ejecucion(mode: str = "auto") -> str:
    """Determina automáticamente si ejecutar en modo 'realtime' (AWS Lambda) o 'batch' (histórico)."""
    if mode in {"realtime", "batch"}:
        return mode
    return "realtime" if is_running_in_lambda() else "batch"


def podar_y_unir_silver(
    relevantes: list[dict[str, Any]],
    row_hashes: list[str],
    cache_map: dict[str, dict[str, Any]],
    nyse_sessions: Iterable[date],
) -> list[dict[str, Any]]:
    """Adjunta `input_hash` y sentimiento Claude, poda campos crudos y aplica corrección temporal NYSE."""
    silver_rows: list[dict[str, Any]] = []
    for row, h in zip(relevantes, row_hashes):
        sent = cache_map.get(h, {})
        base = {k: v for k, v in row.items() if k not in COLUMNAS_DESCARTAR_SILVER}
        base["input_hash"] = h
        base["sentiment_label"] = sent.get("sentiment_label")
        base["sentiment_score"] = sent.get("sentiment_score")
        base["p_pos"] = sent.get("p_pos")
        base["p_neg"] = sent.get("p_neg")
        base["p_neu"] = sent.get("p_neu")
        base["sentiment_motivo"] = sent.get("sentiment_motivo")
        base["sentiment_model"] = sent.get("sentiment_model")
        base["sentiment_prompt_ver"] = sent.get("sentiment_prompt_ver")
        silver_rows.append(base)
    normalizados, n_recl = normalizar_timestamps_silver_noticias(silver_rows, nyse_sessions=nyse_sessions)
    if n_recl:
        logger.info(f"[Silver Noticias] Reclasificados {n_recl:,} registros `00:00:xx`/`00:01:00 ET` en sesiones NYSE a `date_only`.")
    return normalizados


def transformar_a_silver_realtime(
    records: list[dict[str, Any]],
    nyse_sessions: Iterable[date],
    categorizador: CategorizadorArticulos | None = None,
    engine: AnthropicSentimentEngine | None = None,
    cache_map: dict[str, dict[str, Any]] | None = None,
    categorizador_batch_size: int = 128,
    sentiment_batch_size: int = settings.anthropic_batch_size,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Ejecuta el pipeline Silver completo en tiempo real (AWS Lambda / lotes cortos)."""
    nyse_set = {_to_date(d) for d in nyse_sessions}
    if not nyse_set:
        raise ValueError("`nyse_sessions` es obligatorio y no puede estar vacío en `transformar_a_silver_realtime`.")

    cache_actual = dict(cache_map or {})
    relevantes = categorizar_relevantes_realtime(
        records,
        categorizador=categorizador,
        batch_size=categorizador_batch_size,
    )
    if not relevantes:
        return [], cache_actual

    row_hashes, cache_actual = analizar_sentimiento_realtime(
        relevantes=relevantes,
        engine=engine,
        cache_map=cache_actual,
        sentiment_batch_size=sentiment_batch_size,
    )
    return podar_y_unir_silver(relevantes, row_hashes, cache_actual, nyse_sessions=nyse_set), cache_actual


async def persistir_silver_final(
    silver_rows: list[dict[str, Any]],
    output_s3_key: str,
    local_backup_path: Path,
) -> None:
    """Compacta la capa Silver final y la persiste en disco local y Cloudflare R2."""
    await guardar_parquet_local_y_r2(silver_rows, local_backup_path, output_s3_key, nombre="Silver")


async def process_data(
    input_s3_key: str = DEFAULT_INPUT_S3_KEY,
    output_s3_key: str = DEFAULT_OUTPUT_S3_KEY,
    local_backup_path: str | Path = DEFAULT_LOCAL_OUTPUT_PATH,
    cache_s3_key: str = DEFAULT_CACHE_S3_KEY,
    local_cache_path: str | Path = DEFAULT_LOCAL_CACHE_PATH,
    cat_cache_s3_key: str = DEFAULT_CAT_CACHE_S3_KEY,
    local_cat_cache_path: str | Path = DEFAULT_LOCAL_CAT_CACHE_PATH,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    categorized_s3_key: str = DEFAULT_CATEGORIZED_S3_KEY,
    batch_state_path: str | Path = DEFAULT_BATCH_STATE_PATH,
    stocks_s3_key: str = DEFAULT_SILVER_STOCKS_S3_KEY,
    stocks_local_path: Path | None = None,
    nyse_sessions: Iterable[date] | None = None,
    batch_size: int = 128,
    sentiment_batch_size: int = settings.anthropic_batch_size,
    mode: str = "auto",
    step: str = "all",
    wait: bool = True,
    dry_run: bool = False,
    use_checkpoint: bool = False,
    force_recategorize: bool = False,
    poll_interval_s: int = 30,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Orquesta el pipeline Silver completo (Paso 1 Categorización -> Paso 2 Sentimiento -> Silver R2)."""
    t_start = time.time()
    modo_real = resolver_modo_ejecucion(mode)
    backup_path = Path(local_backup_path)
    cache_path = Path(local_cache_path)

    cache_map = await cargar_cache_sentimiento(cache_path, cache_s3_key)
    logger.info(f"Modo detectado: [{modo_real}] | Step: [{step}] | Hashes sentimiento en caché: {len(cache_map):,}")

    if modo_real == "realtime":
        sesiones_nyse = (
            {_to_date(d) for d in nyse_sessions}
            if nyse_sessions is not None
            else await cargar_sesiones_nyse(stocks_s3_key=stocks_s3_key, stocks_local_path=stocks_local_path)
        )
        repo = get_storage_repository()
        try:
            raw_bytes = await repo.get(input_s3_key)
        finally:
            await repo.close()
        records = get_compactor().decompact(raw_bytes)
        silver_rows, cache_map = transformar_a_silver_realtime(
            records=records,
            nyse_sessions=sesiones_nyse,
            cache_map=cache_map,
            categorizador_batch_size=batch_size,
            sentiment_batch_size=sentiment_batch_size,
        )
        await guardar_cache_sentimiento(cache_map, cache_path, cache_s3_key)
        await persistir_silver_final(silver_rows, output_s3_key, backup_path)
        return {"mode": modo_real, "rows": len(silver_rows), "elapsed_s": round(time.time() - t_start, 2)}

    # --- MODO BATCH HISTÓRICO: Paso 1 (Categorizador) + Paso 2 (Sentimiento) ---
    usar_ckpt = use_checkpoint or step == "collect"
    relevantes = await ejecutar_categorizacion(
        input_s3_key=input_s3_key,
        checkpoint_path=checkpoint_path,
        categorized_s3_key=categorized_s3_key,
        cat_cache_path=local_cat_cache_path,
        cat_cache_s3_key=cat_cache_s3_key,
        categorizador_batch_size=batch_size,
        usar_checkpoint=usar_ckpt,
        force_recategorize=force_recategorize,
    )

    sent_res = await ejecutar_sentimiento_batch(
        relevantes=relevantes,
        cache_map=cache_map,
        sentiment_batch_size=sentiment_batch_size,
        step=step,
        dry_run=dry_run,
        wait=wait,
        poll_interval_s=poll_interval_s,
        batch_id=batch_id,
        cache_s3_key=cache_s3_key,
        local_cache_path=cache_path,
        batch_state_path=batch_state_path,
    )

    if sent_res["status"] != "completed":
        return {k: v for k, v in sent_res.items() if k not in {"row_hashes", "cache_map", "status"}}

    sesiones_nyse = (
        {_to_date(d) for d in nyse_sessions}
        if nyse_sessions is not None
        else await cargar_sesiones_nyse(stocks_s3_key=stocks_s3_key, stocks_local_path=stocks_local_path)
    )
    silver_rows = podar_y_unir_silver(
        relevantes,
        sent_res["row_hashes"],
        sent_res["cache_map"],
        nyse_sessions=sesiones_nyse,
    )
    await persistir_silver_final(silver_rows, output_s3_key, backup_path)
    logger.info(f"Pipeline Silver finalizado en {time.time() - t_start:.1f} s.")
    return {"mode": "batch", "step": step, "rows": len(silver_rows), "batch_id": sent_res.get("batch_id")}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ETL Silver Unificado: Categorización + Sentimiento Claude.")
    parser.add_argument("--input-s3-key", default=DEFAULT_INPUT_S3_KEY, help="Clave R2 Bronze de entrada.")
    parser.add_argument("--output-s3-key", default=DEFAULT_OUTPUT_S3_KEY, help="Clave R2 Silver de salida.")
    parser.add_argument(
        "--categorized-s3-key",
        default=DEFAULT_CATEGORIZED_S3_KEY,
        help="Clave R2 para el checkpoint intermedio categorizado.",
    )
    parser.add_argument("--step", choices=["all", "prepare", "submit", "collect"], default="all")
    parser.add_argument("--mode", choices=["auto", "batch", "realtime"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Calcula hashes y coste sin llamar a Anthropic.")
    parser.add_argument("--no-wait", action="store_true", help="Envía el Batch y sale sin esperar a collect.")
    parser.add_argument("--use-checkpoint", action="store_true", help="Reutiliza checkpoint categorizado local/R2.")
    parser.add_argument("--force-recategorize", action="store_true", help="Ignora caché del categorizador.")
    parser.add_argument("--poll-interval", type=int, default=30, help="Segundos entre consultas de estado Batch.")
    parser.add_argument("--batch-id", type=str, default=None, help="batch_id manual para --step collect.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    local_backup = (
        DEFAULT_LOCAL_OUTPUT_PATH
        if args.output_s3_key == DEFAULT_OUTPUT_S3_KEY
        else Path("data") / Path(args.output_s3_key).name
    )
    ckpt_path = (
        DEFAULT_CHECKPOINT_PATH
        if args.categorized_s3_key == DEFAULT_CATEGORIZED_S3_KEY
        else Path("data") / Path(args.categorized_s3_key).name
    )
    asyncio.run(
        process_data(
            input_s3_key=args.input_s3_key,
            output_s3_key=args.output_s3_key,
            local_backup_path=local_backup,
            checkpoint_path=ckpt_path,
            categorized_s3_key=args.categorized_s3_key,
            step=args.step,
            mode=args.mode,
            dry_run=args.dry_run,
            wait=not args.no_wait,
            use_checkpoint=args.use_checkpoint,
            force_recategorize=args.force_recategorize,
            poll_interval_s=args.poll_interval,
            batch_id=args.batch_id,
        )
    )
