"""ETL Silver de mercado (`yfinance`): limpieza, validación, ajuste por dividendos y métricas atómicas.

Sigue estrictamente el contrato Medallion (Capa Silver = registros atómicos conformados y validados,
sin ventanas móviles, sin cruces multi-fuente y sin targets `y_{t+1}`, preservando 2009-2023 íntegro
para el calentamiento de ventanas en Gold).
"""

import argparse
import asyncio
from bisect import bisect_left, bisect_right
from datetime import date, timedelta
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dependencies.dependencies import get_compactor, get_storage_repository
from infrastructure.compaction.base import BaseDataCompactor
from infrastructure.storage.base import BaseStorageRepository
from mercado.alfred_extractor import DEFAULT_ALFRED_S3_KEY
from mercado.etl_bronze import (
    DEFAULT_CALENDAR_LOCAL_PATH,
    DEFAULT_CALENDAR_S3_KEY,
    DEFAULT_MACRO_S3_KEY,
    DEFAULT_STOCKS_S3_KEY,
)
from shared.logging import Logger

logger = Logger("MercadoSilverETL")

DEFAULT_SILVER_STOCKS_S3_KEY: str = "processed/yfinance/stocks_2009_2023.parquet"
DEFAULT_SILVER_MACRO_S3_KEY: str = "processed/yfinance/macro_2009_2023.parquet"
DEFAULT_SILVER_ALFRED_S3_KEY: str = "processed/alfred/macro_releases_2008_2023.parquet"
DEFAULT_SILVER_CALENDAR_S3_KEY: str = "processed/calendar/macro_calendar_us.json"
DEFAULT_SILVER_STOCKS_LOCAL_PATH: Path = Path("data/silver_stocks_2009_2023.parquet")
DEFAULT_SILVER_MACRO_LOCAL_PATH: Path = Path("data/silver_macro_2009_2023.parquet")
DEFAULT_SILVER_ALFRED_LOCAL_PATH: Path = Path("data/silver_alfred_macro_2008_2023.parquet")

SILVER_ALFRED_COLUMNS: tuple[str, ...] = (
    "series_id",
    "observation_date",
    "release_date",
    "value",
)

EX_DIVIDEND_PCT_THRESHOLD: float = 1e-3

SILVER_STOCKS_COLUMNS: tuple[str, ...] = (
    "session_date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "adj_factor",
    "adj_open",
    "adj_high",
    "adj_low",
    "is_ex_dividend",
    "log_ret_1d",
    "overnight_gap",
    "intraday_ret",
    "clv",
    "day_of_week",
    "days_since_prev_session",
    "is_month_end",
    "is_quarter_end",
)

SILVER_MACRO_COLUMNS: tuple[str, ...] = (
    "session_date",
    "vix_close",
    "spx_close",
    "tnx_close",
    "irx_close",
    "term_spread_10y_3m",
    "spx_log_ret_1d",
    "vix_log_chg_1d",
    "tnx_chg_1d",
    "hyg_adj_close",
    "lqd_adj_close",
    "kre_adj_close",
    "tlt_adj_close",
    "hyg_log_ret_1d",
    "lqd_log_ret_1d",
    "kre_log_ret_1d",
    "tlt_log_ret_1d",
    "is_cpi_day",
    "is_fomc_prev_day",
)

MACRO_INDEX_TICKERS: tuple[str, ...] = ("^VIX", "^GSPC", "^TNX", "^IRX")
MACRO_ETF_TICKERS: tuple[str, ...] = ("HYG", "LQD", "KRE", "TLT")


def _to_date(value: Any) -> date:
    """Normaliza cualquier representación temporal a `datetime.date` puro (sin hora ni TZ)."""
    if type(value) is date:
        return value
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("America/New_York").tz_localize(None)
    return ts.date()


def _to_opt_float(value: Any) -> float | None:
    """Convierte a float nativo o None si es NaN/inf."""
    if value is None or pd.isna(value):
        return None
    fval = float(value)
    return None if not math.isfinite(fval) else fval


def _to_opt_int(value: Any) -> int | None:
    """Convierte a int nativo o None si es NaN."""
    if value is None or pd.isna(value):
        return None
    return int(round(float(value)))


def _next_weekday(d: date) -> date:
    """Devuelve el siguiente día laborable (lunes-viernes) posterior a `d`."""
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def _validar_integridad_stocks(df: pd.DataFrame) -> None:
    """Aplica Schema Enforcement sobre las cotizaciones bancarias antes de pasar a Silver."""
    required = ("session_date", "ticker", "open", "high", "low", "close", "adj_close", "volume")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Columnas obligatorias ausentes en Bronze stocks: {missing}")

    if df[list(required)].isna().any().any():
        nulos = df[list(required)].isna().sum()
        raise ValueError(f"Nulos detectados en Bronze stocks: {nulos[nulos > 0].to_dict()}")

    if (df["high"] < df["low"]).any():
        raise ValueError("Incoherencia OHLC: existen registros con high < low.")

    eps = 1e-4
    fuera_rango = (df["high"] < np.maximum(df["open"], df["close"]) - eps) | (
        df["low"] > np.minimum(df["open"], df["close"]) + eps
    )
    if fuera_rango.any():
        raise ValueError("Incoherencia OHLC: open o close fuera del rango [low, high].")

    if (df["close"] <= 0).any() or (df["adj_close"] <= 0).any() or (df["open"] <= 0).any():
        raise ValueError("Precios no positivos detectados en Bronze stocks.")

    if (df["volume"] <= 0).any():
        raise ValueError("Volumen <= 0 detectado en Bronze stocks.")


def _construir_calendario_nyse(fechas_ordenadas: list[date]) -> dict[date, dict[str, Any]]:
    """Calcula atributos atómicos de calendario NYSE a partir de las sesiones ordenadas."""
    cal: dict[date, dict[str, Any]] = {}
    n = len(fechas_ordenadas)
    for i, d in enumerate(fechas_ordenadas):
        days_since_prev = (d - fechas_ordenadas[i - 1]).days if i > 0 else None
        next_ref = fechas_ordenadas[i + 1] if i + 1 < n else _next_weekday(d)
        is_month_end = next_ref.month != d.month
        is_quarter_end = is_month_end and d.month in (3, 6, 9, 12)
        cal[d] = {
            "day_of_week": d.weekday(),
            "days_since_prev_session": days_since_prev,
            "is_month_end": is_month_end,
            "is_quarter_end": is_quarter_end,
        }
    return cal


def transformar_stocks_silver(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transforma cotizaciones bancarias Bronze a Silver atómico (sin ventanas móviles ni targets).

    Aplica deduplicación por `(session_date, ticker)`, validación estricta OHLCV, ajuste coherente
    por dividendos (`adj_open/high/low`, `is_ex_dividend`), métricas atómicas de 1 sesión
    (`log_ret_1d`, `overnight_gap`, `intraday_ret`, `clv`) y calendario NYSE.

    Args:
        rows: Registros crudos descompactados desde `raw/yfinance/stocks_*.parquet`.

    Returns:
        list[dict[str, Any]]: Registros Silver ordenados por `(session_date, ticker)`.
    """
    if not rows:
        return []

    df = pd.DataFrame(rows)
    df["session_date"] = df["session_date"].map(_to_date)
    df["ticker"] = df["ticker"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["session_date", "ticker"], keep="last")
    _validar_integridad_stocks(df)

    fechas_unicas = sorted(df["session_date"].unique())
    calendario = _construir_calendario_nyse(fechas_unicas)

    partes: list[pd.DataFrame] = []
    for _, grp in df.sort_values(["ticker", "session_date"]).groupby("ticker", sort=True):
        g = grp.copy()
        factor = g["adj_close"] / g["close"]
        adj_o = g["open"] * factor
        adj_h = g["high"] * factor
        adj_l = g["low"] * factor
        adj_c = g["adj_close"]

        prev_adj_c = adj_c.shift(1)
        prev_factor = factor.shift(1)
        factor_pct_chg = (factor / prev_factor) - 1.0

        rango = (adj_h - adj_l).replace(0.0, np.nan)
        clv = ((adj_c - adj_l) - (adj_h - adj_c)) / rango

        g["adj_factor"] = factor
        g["adj_open"] = adj_o
        g["adj_high"] = adj_h
        g["adj_low"] = adj_l
        g["is_ex_dividend"] = (factor_pct_chg.abs() > EX_DIVIDEND_PCT_THRESHOLD).fillna(False)
        g["log_ret_1d"] = np.log(adj_c / prev_adj_c)
        g["overnight_gap"] = np.log(adj_o / prev_adj_c)
        g["intraday_ret"] = np.log(adj_c / adj_o)
        g["clv"] = clv
        partes.append(g)

    df_silver = pd.concat(partes, ignore_index=True)
    df_silver = df_silver.sort_values(["session_date", "ticker"]).reset_index(drop=True)

    records: list[dict[str, Any]] = []
    for row in df_silver.to_dict(orient="records"):
        d = row["session_date"]
        cal_d = calendario[d]
        records.append(
            {
                "session_date": d,
                "ticker": row["ticker"],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "adj_close": float(row["adj_close"]),
                "volume": int(row["volume"]),
                "adj_factor": float(row["adj_factor"]),
                "adj_open": float(row["adj_open"]),
                "adj_high": float(row["adj_high"]),
                "adj_low": float(row["adj_low"]),
                "is_ex_dividend": bool(row["is_ex_dividend"]),
                "log_ret_1d": _to_opt_float(row["log_ret_1d"]),
                "overnight_gap": _to_opt_float(row["overnight_gap"]),
                "intraday_ret": _to_opt_float(row["intraday_ret"]),
                "clv": _to_opt_float(row["clv"]),
                "day_of_week": int(cal_d["day_of_week"]),
                "days_since_prev_session": _to_opt_int(cal_d["days_since_prev_session"]),
                "is_month_end": bool(cal_d["is_month_end"]),
                "is_quarter_end": bool(cal_d["is_quarter_end"]),
            }
        )
    return records


def _cargar_calendario_macro_local(path: Path = DEFAULT_CALENDAR_LOCAL_PATH) -> dict[str, Any]:
    """Carga el calendario oficial CPI/FOMC desde el maestro versionado en `src/shared/`."""
    return json.loads(path.read_text(encoding="utf-8"))


def _mapear_flags_calendario_macro(
    fechas_ordenadas: list[date],
    macro_calendar: dict[str, Any],
) -> tuple[set[date], set[date]]:
    """Mapea fechas oficiales CPI y FOMC al calendario real de sesiones NYSE.

    - CPI (08:30 AM ET): cae en la misma sesión si NYSE abre ese día, o en la primera
      sesión hábil posterior si coincidió con cierre NYSE (p. ej. Viernes Santo).
    - FOMC programada (14:00 ET): cae siempre en la primera sesión hábil NYSE estrictamente
      posterior (robusto frente a festivos).
    """
    cpi_sessions: set[date] = set()
    fomc_prev_sessions: set[date] = set()
    if not fechas_ordenadas:
        return cpi_sessions, fomc_prev_sessions

    min_d, max_d = fechas_ordenadas[0], fechas_ordenadas[-1]

    for raw_d in macro_calendar.get("cpi_release_dates", []):
        d = _to_date(raw_d)
        if d < min_d or d > max_d:
            continue
        idx = bisect_left(fechas_ordenadas, d)
        if idx < len(fechas_ordenadas):
            cpi_sessions.add(fechas_ordenadas[idx])

    for raw_d in macro_calendar.get("fomc_scheduled_dates", []):
        d = _to_date(raw_d)
        if d < min_d or d > max_d:
            continue
        idx = bisect_right(fechas_ordenadas, d)
        if idx < len(fechas_ordenadas):
            fomc_prev_sessions.add(fechas_ordenadas[idx])

    return cpi_sessions, fomc_prev_sessions


def transformar_macro_silver(
    macro_rows: list[dict[str, Any]],
    nyse_dates: list[date] | None = None,
    macro_calendar: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Transforma series macro Bronze (4 índices + 4 ETFs) y calendario oficial a tabla diaria atómica.

    Alinea exactamente al calendario NYSE (`nyse_dates`) rellenando festivos puntuales del mercado
    de bonos (`^TNX`/`^IRX`) mediante `ffill` sin fuga de futuro. Usa `close` para índices y
    `adj_close` (con fallback a `close`) para los ETFs (`HYG`, `LQD`, `KRE`, `TLT`) para evitar
    caídas artificiales por dividendos mensuales/trimestrales.

    Args:
        macro_rows: Registros crudos descompactados desde `raw/yfinance/macro_*.parquet`.
        nyse_dates: Lista opcional de fechas NYSE objetivo (procedentes de `stocks_silver`).
        macro_calendar: Diccionario con `cpi_release_dates` y `fomc_scheduled_dates`. Si es None,
            se carga automáticamente desde `src/shared/macro_calendar_us.json`.

    Returns:
        list[dict[str, Any]]: Registros macro diarios ordenados por `session_date`.
    """
    if not macro_rows:
        return []

    df = pd.DataFrame(macro_rows)
    df["session_date"] = df["session_date"].map(_to_date)
    df["ticker"] = df["ticker"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["session_date", "ticker"], keep="last")

    required_macro = MACRO_INDEX_TICKERS + MACRO_ETF_TICKERS
    piv_close = df.pivot(index="session_date", columns="ticker", values="close").sort_index()
    if "adj_close" in df.columns:
        piv_adj = df.pivot(index="session_date", columns="ticker", values="adj_close").sort_index()
        piv_adj = piv_adj.combine_first(piv_close)
    else:
        piv_adj = piv_close

    missing = [tk for tk in required_macro if tk not in piv_close.columns]
    if missing:
        raise ValueError(f"Series macro obligatorias ausentes en Bronze macro: {missing}")

    if nyse_dates:
        target_index = sorted(set(nyse_dates))
        piv_close = piv_close.reindex(target_index)
        piv_adj = piv_adj.reindex(target_index)

    # Forward-fill estrictamente causal para festivos del mercado de bonos (^TNX/^IRX)
    piv_close = piv_close.ffill()
    piv_adj = piv_adj.ffill()
    if piv_close[list(MACRO_INDEX_TICKERS)].isna().any().any():
        nulos = piv_close[list(MACRO_INDEX_TICKERS)].isna().sum()
        raise ValueError(f"Nulos persistentes en índices macro tras ffill: {nulos[nulos > 0].to_dict()}")
    if piv_adj[list(MACRO_ETF_TICKERS)].isna().any().any():
        nulos = piv_adj[list(MACRO_ETF_TICKERS)].isna().sum()
        raise ValueError(f"Nulos persistentes en ETFs macro tras ffill: {nulos[nulos > 0].to_dict()}")

    cal = macro_calendar if macro_calendar is not None else _cargar_calendario_macro_local()
    fechas_ordenadas = list(piv_close.index)
    cpi_sessions, fomc_prev_sessions = _mapear_flags_calendario_macro(fechas_ordenadas, cal)

    out = pd.DataFrame(index=piv_close.index)
    out["vix_close"] = piv_close["^VIX"]
    out["spx_close"] = piv_close["^GSPC"]
    out["tnx_close"] = piv_close["^TNX"]
    out["irx_close"] = piv_close["^IRX"]
    out["term_spread_10y_3m"] = piv_close["^TNX"] - piv_close["^IRX"]
    out["spx_log_ret_1d"] = np.log(piv_close["^GSPC"] / piv_close["^GSPC"].shift(1))
    out["vix_log_chg_1d"] = np.log(piv_close["^VIX"] / piv_close["^VIX"].shift(1))
    out["tnx_chg_1d"] = piv_close["^TNX"] - piv_close["^TNX"].shift(1)

    for tk, prefix in (("HYG", "hyg"), ("LQD", "lqd"), ("KRE", "kre"), ("TLT", "tlt")):
        out[f"{prefix}_adj_close"] = piv_adj[tk]
        out[f"{prefix}_log_ret_1d"] = np.log(piv_adj[tk] / piv_adj[tk].shift(1))

    records: list[dict[str, Any]] = []
    for session_d, row in out.iterrows():
        records.append(
            {
                "session_date": session_d,
                "vix_close": float(row["vix_close"]),
                "spx_close": float(row["spx_close"]),
                "tnx_close": float(row["tnx_close"]),
                "irx_close": float(row["irx_close"]),
                "term_spread_10y_3m": float(row["term_spread_10y_3m"]),
                "spx_log_ret_1d": _to_opt_float(row["spx_log_ret_1d"]),
                "vix_log_chg_1d": _to_opt_float(row["vix_log_chg_1d"]),
                "tnx_chg_1d": _to_opt_float(row["tnx_chg_1d"]),
                "hyg_adj_close": float(row["hyg_adj_close"]),
                "lqd_adj_close": float(row["lqd_adj_close"]),
                "kre_adj_close": float(row["kre_adj_close"]),
                "tlt_adj_close": float(row["tlt_adj_close"]),
                "hyg_log_ret_1d": _to_opt_float(row["hyg_log_ret_1d"]),
                "lqd_log_ret_1d": _to_opt_float(row["lqd_log_ret_1d"]),
                "kre_log_ret_1d": _to_opt_float(row["kre_log_ret_1d"]),
                "tlt_log_ret_1d": _to_opt_float(row["tlt_log_ret_1d"]),
                "is_cpi_day": session_d in cpi_sessions,
                "is_fomc_prev_day": session_d in fomc_prev_sessions,
            }
        )
    return records


def transformar_alfred_silver(alfred_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Valida, deduplica y estandariza series Point-in-Time de ALFRED para Capa Silver (`processed/alfred/`).

    Reglas de Schema Enforcement y Zero Data Leakage:
    - Columnas obligatorias: `series_id`, `observation_date`, `release_date`, `value`.
    - Conserva estrictamente la primera publicación (`min(release_date)`) por `(series_id, observation_date)`.
    - Rechaza fechas inconsistentes (`release_date < observation_date`) o valores no finitos.

    Args:
        alfred_rows: Registros crudos descompactados desde `raw/alfred/macro_releases_*.parquet`.

    Returns:
        list[dict[str, Any]]: Registros Silver ordenados por `(series_id, release_date, observation_date)`.
    """
    if not alfred_rows:
        return []

    required = set(SILVER_ALFRED_COLUMNS)
    por_clave: dict[tuple[str, date], dict[str, Any]] = {}

    for row in alfred_rows:
        missing = required - set(row.keys())
        if missing:
            raise ValueError(f"Columnas obligatorias ausentes en Bronze ALFRED: {sorted(missing)}")

        sid = str(row["series_id"]).strip()
        if not sid:
            raise ValueError("series_id vacío detectado en Bronze ALFRED.")

        fval = _to_opt_float(row["value"])
        if fval is None:
            raise ValueError(f"Valor nulo o no finito detectado en Bronze ALFRED para {sid}.")

        obs_d = _to_date(row["observation_date"])
        rel_d = _to_date(row["release_date"])
        if rel_d < obs_d:
            raise ValueError(
                f"Incoherencia temporal en Bronze ALFRED ({sid}): release_date {rel_d} < observation_date {obs_d}."
            )

        key = (sid, obs_d)
        prev = por_clave.get(key)
        if prev is None or rel_d < prev["release_date"]:
            por_clave[key] = {
                "series_id": sid,
                "observation_date": obs_d,
                "release_date": rel_d,
                "value": fval,
            }

    return sorted(por_clave.values(), key=lambda r: (r["series_id"], r["release_date"], r["observation_date"]))


class MercadoSilverETL:
    """Orquestador ETL Silver de mercado (bancos + macro atómicos) con Inyección de Dependencias."""

    def __init__(
        self,
        compactor: BaseDataCompactor | None = None,
        storage: BaseStorageRepository | None = None,
    ) -> None:
        """Inicializa el orquestador reutilizando adaptadores centrales de compactación y R2."""
        self.compactor = compactor or get_compactor()
        self.storage = storage or get_storage_repository()

    async def close(self) -> None:
        """Cierra limpiamente el pool de conexiones S3/R2."""
        await self.storage.close()

    async def _persistir(
        self,
        rows: list[dict[str, Any]],
        s3_key: str,
        local_path: Path | None,
        dry_run: bool,
        nombre: str,
    ) -> dict[str, Any]:
        """Compacta en Parquet ZSTD y persiste en disco local (opcional) y Cloudflare R2."""
        date_col = "session_date" if (rows and "session_date" in rows[0]) else "release_date"
        fechas = [r[date_col] for r in rows] if rows else []
        summary: dict[str, Any] = {
            "dataset": nombre,
            "rows": len(rows),
            "columns": len(rows[0]) if rows else 0,
            "min_date": str(min(fechas)) if fechas else None,
            "max_date": str(max(fechas)) if fechas else None,
            "bytes": 0,
            "s3_key": s3_key,
            "dry_run": dry_run,
        }
        if dry_run or not rows:
            logger.info(f"[{nombre}] DRY-RUN / vacío: {len(rows):,} filas ({summary['min_date']} -> {summary['max_date']}).")
            return summary

        parquet_bytes = self.compactor.compact(rows)
        summary["bytes"] = len(parquet_bytes)

        if local_path is not None:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(parquet_bytes)
            logger.info(f"[{nombre}] Copia local Silver guardada en [{local_path}] ({len(parquet_bytes):,} bytes).")

        await self.storage.save(s3_key, parquet_bytes)
        logger.info(
            f"[{nombre}] Silver publicado en R2 [{s3_key}] | {len(rows):,} filas | "
            f"{summary['min_date']} -> {summary['max_date']} | {len(parquet_bytes):,} bytes."
        )
        return summary

    async def _cargar_calendario_macro(self, calendar_bronze_key: str) -> dict[str, Any]:
        """Lee el calendario macro oficial desde R2 con fallback al maestro local en `src/shared/`."""
        try:
            raw_cal_bytes = await self.storage.get(calendar_bronze_key)
            return json.loads(raw_cal_bytes.decode("utf-8"))
        except Exception as exc:
            logger.warning(
                f"Calendario [{calendar_bronze_key}] no disponible en R2 ({exc}); usando maestro local [{DEFAULT_CALENDAR_LOCAL_PATH}]."
            )
            return _cargar_calendario_macro_local()

    async def ejecutar(
        self,
        stocks_bronze_key: str = DEFAULT_STOCKS_S3_KEY,
        macro_bronze_key: str = DEFAULT_MACRO_S3_KEY,
        calendar_bronze_key: str = DEFAULT_CALENDAR_S3_KEY,
        alfred_bronze_key: str = DEFAULT_ALFRED_S3_KEY,
        stocks_silver_key: str = DEFAULT_SILVER_STOCKS_S3_KEY,
        macro_silver_key: str = DEFAULT_SILVER_MACRO_S3_KEY,
        alfred_silver_key: str = DEFAULT_SILVER_ALFRED_S3_KEY,
        calendar_silver_key: str = DEFAULT_SILVER_CALENDAR_S3_KEY,
        stocks_local_path: Path | None = DEFAULT_SILVER_STOCKS_LOCAL_PATH,
        macro_local_path: Path | None = DEFAULT_SILVER_MACRO_LOCAL_PATH,
        alfred_local_path: Path | None = DEFAULT_SILVER_ALFRED_LOCAL_PATH,
        dry_run: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Ejecuta el pipeline Silver completo leyendo Bronze (stocks, macro, calendario y ALFRED) desde R2."""
        logger.info(
            f"Leyendo Bronze desde R2: [{stocks_bronze_key}], [{macro_bronze_key}], "
            f"[{calendar_bronze_key}] y [{alfred_bronze_key}]..."
        )
        raw_stocks_bytes = await self.storage.get(stocks_bronze_key)
        raw_macro_bytes = await self.storage.get(macro_bronze_key)
        macro_calendar = await self._cargar_calendario_macro(calendar_bronze_key)

        stocks_bronze = self.compactor.decompact(raw_stocks_bytes)
        macro_bronze = self.compactor.decompact(raw_macro_bytes)

        stocks_silver = transformar_stocks_silver(stocks_bronze)
        nyse_dates = sorted({r["session_date"] for r in stocks_silver})
        macro_silver = transformar_macro_silver(
            macro_bronze,
            nyse_dates=nyse_dates,
            macro_calendar=macro_calendar,
        )

        res_stocks = await self._persistir(
            rows=stocks_silver,
            s3_key=stocks_silver_key,
            local_path=stocks_local_path,
            dry_run=dry_run,
            nombre="silver_stocks",
        )
        res_macro = await self._persistir(
            rows=macro_silver,
            s3_key=macro_silver_key,
            local_path=macro_local_path,
            dry_run=dry_run,
            nombre="silver_macro",
        )

        # Publicación Silver del calendario macro validado (para que Gold lea exclusivamente desde `processed/`)
        cal_bytes = json.dumps(macro_calendar, indent=2, ensure_ascii=False).encode("utf-8")
        res_cal: dict[str, Any] = {
            "dataset": "silver_calendar",
            "cpi_count": len(macro_calendar.get("cpi_release_dates", [])),
            "nfp_count": len(macro_calendar.get("nfp_release_dates", [])),
            "fomc_count": len(macro_calendar.get("fomc_scheduled_dates", [])),
            "bytes": len(cal_bytes),
            "s3_key": calendar_silver_key,
            "dry_run": dry_run,
        }
        if not dry_run:
            await self.storage.save(calendar_silver_key, cal_bytes)
            logger.info(f"[silver_calendar] Publicado en R2 [{calendar_silver_key}] ({len(cal_bytes):,} bytes).")

        # Transformación Silver de series Point-in-Time ALFRED (`raw/alfred/` -> `processed/alfred/`)
        resultados: dict[str, dict[str, Any]] = {
            "stocks": res_stocks,
            "macro": res_macro,
            "calendar": res_cal,
        }
        try:
            raw_alfred_bytes = await self.storage.get(alfred_bronze_key)
            alfred_bronze = self.compactor.decompact(raw_alfred_bytes)
            alfred_silver = transformar_alfred_silver(alfred_bronze)
            resultados["alfred"] = await self._persistir(
                rows=alfred_silver,
                s3_key=alfred_silver_key,
                local_path=alfred_local_path,
                dry_run=dry_run,
                nombre="silver_alfred",
            )
        except Exception as exc:
            logger.warning(f"No se encontró [{alfred_bronze_key}] en R2 ({exc}); se omite Silver ALFRED.")

        return resultados


async def run_silver_pipeline(
    stocks_bronze_key: str = DEFAULT_STOCKS_S3_KEY,
    macro_bronze_key: str = DEFAULT_MACRO_S3_KEY,
    alfred_bronze_key: str = DEFAULT_ALFRED_S3_KEY,
    stocks_silver_key: str = DEFAULT_SILVER_STOCKS_S3_KEY,
    macro_silver_key: str = DEFAULT_SILVER_MACRO_S3_KEY,
    alfred_silver_key: str = DEFAULT_SILVER_ALFRED_S3_KEY,
    dry_run: bool = False,
    save_local: bool = True,
) -> dict[str, dict[str, Any]]:
    """Punto de entrada asíncrono para ejecutar el ETL Silver de mercado."""
    etl = MercadoSilverETL()
    try:
        return await etl.ejecutar(
            stocks_bronze_key=stocks_bronze_key,
            macro_bronze_key=macro_bronze_key,
            alfred_bronze_key=alfred_bronze_key,
            stocks_silver_key=stocks_silver_key,
            macro_silver_key=macro_silver_key,
            alfred_silver_key=alfred_silver_key,
            stocks_local_path=DEFAULT_SILVER_STOCKS_LOCAL_PATH if save_local else None,
            macro_local_path=DEFAULT_SILVER_MACRO_LOCAL_PATH if save_local else None,
            alfred_local_path=DEFAULT_SILVER_ALFRED_LOCAL_PATH if save_local else None,
            dry_run=dry_run,
        )
    finally:
        await etl.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ETL Silver de mercado (yfinance): stocks + macro atómicos sin ventanas móviles."
    )
    parser.add_argument("--stocks-bronze-key", default=DEFAULT_STOCKS_S3_KEY, help="Clave R2 Bronze de stocks.")
    parser.add_argument("--macro-bronze-key", default=DEFAULT_MACRO_S3_KEY, help="Clave R2 Bronze de macro.")
    parser.add_argument("--alfred-bronze-key", default=DEFAULT_ALFRED_S3_KEY, help="Clave R2 Bronze de ALFRED.")
    parser.add_argument("--stocks-silver-key", default=DEFAULT_SILVER_STOCKS_S3_KEY, help="Clave R2 Silver de stocks.")
    parser.add_argument("--macro-silver-key", default=DEFAULT_SILVER_MACRO_S3_KEY, help="Clave R2 Silver de macro.")
    parser.add_argument("--alfred-silver-key", default=DEFAULT_SILVER_ALFRED_S3_KEY, help="Clave R2 Silver de ALFRED.")
    parser.add_argument("--dry-run", action="store_true", help="Ejecuta validaciones sin escribir en disco ni R2.")
    parser.add_argument("--no-local-backup", action="store_true", help="No guarda copia local en data/ (útil en Lambda).")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(
        run_silver_pipeline(
            stocks_bronze_key=args.stocks_bronze_key,
            macro_bronze_key=args.macro_bronze_key,
            alfred_bronze_key=args.alfred_bronze_key,
            stocks_silver_key=args.stocks_silver_key,
            macro_silver_key=args.macro_silver_key,
            alfred_silver_key=args.alfred_silver_key,
            dry_run=args.dry_run,
            save_local=not args.no_local_backup,
        )
    )
