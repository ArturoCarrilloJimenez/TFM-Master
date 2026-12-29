"""ETL Silver de mercado (`yfinance`): limpieza, validación, ajuste por dividendos y métricas atómicas.

Sigue estrictamente el contrato Medallion (Capa Silver = registros atómicos conformados y validados,
sin ventanas móviles, sin cruces multi-fuente y sin targets `y_{t+1}`, preservando 2009-2023 íntegro
para el calentamiento de ventanas en Gold).
"""

import argparse
import asyncio
from datetime import date, timedelta
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dependencies.dependencies import get_compactor, get_storage_repository
from infrastructure.compaction.base import BaseDataCompactor
from infrastructure.storage.base import BaseStorageRepository
from mercado.etl_bronze import DEFAULT_MACRO_S3_KEY, DEFAULT_STOCKS_S3_KEY
from shared.logging import Logger

logger = Logger("MercadoSilverETL")

DEFAULT_SILVER_STOCKS_S3_KEY: str = "processed/yfinance/stocks_2009_2023.parquet"
DEFAULT_SILVER_MACRO_S3_KEY: str = "processed/yfinance/macro_2009_2023.parquet"
DEFAULT_SILVER_STOCKS_LOCAL_PATH: Path = Path("data/silver_stocks_2009_2023.parquet")
DEFAULT_SILVER_MACRO_LOCAL_PATH: Path = Path("data/silver_macro_2009_2023.parquet")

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
)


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


def transformar_macro_silver(
    macro_rows: list[dict[str, Any]],
    nyse_dates: list[date] | None = None,
) -> list[dict[str, Any]]:
    """Transforma series macro Bronze (`^VIX`, `^GSPC`, `^TNX`, `^IRX`) a tabla diaria atómica.

    Alinea exactamente al calendario NYSE (`nyse_dates`) rellenando festivos puntuales del mercado
    de bonos (`^TNX`/`^IRX`) mediante `ffill` sin fuga de futuro, y calcula `term_spread_10y_3m`
    y variaciones atómicas de 1 día.

    Args:
        macro_rows: Registros crudos descompactados desde `raw/yfinance/macro_*.parquet`.
        nyse_dates: Lista opcional de fechas NYSE objetivo (procedentes de `stocks_silver`).

    Returns:
        list[dict[str, Any]]: Registros macro diarios ordenados por `session_date`.
    """
    if not macro_rows:
        return []

    df = pd.DataFrame(macro_rows)
    df["session_date"] = df["session_date"].map(_to_date)
    df["ticker"] = df["ticker"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["session_date", "ticker"], keep="last")

    required_macro = ("^VIX", "^GSPC", "^TNX", "^IRX")
    piv = df.pivot(index="session_date", columns="ticker", values="close").sort_index()
    missing = [tk for tk in required_macro if tk not in piv.columns]
    if missing:
        raise ValueError(f"Series macro obligatorias ausentes en Bronze macro: {missing}")

    if nyse_dates:
        target_index = sorted(set(nyse_dates))
        piv = piv.reindex(target_index)

    # Forward-fill estrictamente causal para festivos del mercado de bonos (^TNX/^IRX)
    piv = piv.ffill()
    if piv[list(required_macro)].isna().any().any():
        nulos = piv[list(required_macro)].isna().sum()
        raise ValueError(f"Nulos persistentes en Bronze macro tras ffill: {nulos[nulos > 0].to_dict()}")

    out = pd.DataFrame(index=piv.index)
    out["vix_close"] = piv["^VIX"]
    out["spx_close"] = piv["^GSPC"]
    out["tnx_close"] = piv["^TNX"]
    out["irx_close"] = piv["^IRX"]
    out["term_spread_10y_3m"] = piv["^TNX"] - piv["^IRX"]
    out["spx_log_ret_1d"] = np.log(piv["^GSPC"] / piv["^GSPC"].shift(1))
    out["vix_log_chg_1d"] = np.log(piv["^VIX"] / piv["^VIX"].shift(1))
    out["tnx_chg_1d"] = piv["^TNX"] - piv["^TNX"].shift(1)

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
            }
        )
    return records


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
        fechas = [r["session_date"] for r in rows]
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

    async def ejecutar(
        self,
        stocks_bronze_key: str = DEFAULT_STOCKS_S3_KEY,
        macro_bronze_key: str = DEFAULT_MACRO_S3_KEY,
        stocks_silver_key: str = DEFAULT_SILVER_STOCKS_S3_KEY,
        macro_silver_key: str = DEFAULT_SILVER_MACRO_S3_KEY,
        stocks_local_path: Path | None = DEFAULT_SILVER_STOCKS_LOCAL_PATH,
        macro_local_path: Path | None = DEFAULT_SILVER_MACRO_LOCAL_PATH,
        dry_run: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Ejecuta el pipeline Silver completo leyendo ambos Bronze desde R2."""
        logger.info(f"Leyendo Bronze desde R2: [{stocks_bronze_key}] y [{macro_bronze_key}]...")
        raw_stocks_bytes = await self.storage.get(stocks_bronze_key)
        raw_macro_bytes = await self.storage.get(macro_bronze_key)

        stocks_bronze = self.compactor.decompact(raw_stocks_bytes)
        macro_bronze = self.compactor.decompact(raw_macro_bytes)

        stocks_silver = transformar_stocks_silver(stocks_bronze)
        nyse_dates = sorted({r["session_date"] for r in stocks_silver})
        macro_silver = transformar_macro_silver(macro_bronze, nyse_dates=nyse_dates)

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
        return {"stocks": res_stocks, "macro": res_macro}


async def run_silver_pipeline(
    stocks_bronze_key: str = DEFAULT_STOCKS_S3_KEY,
    macro_bronze_key: str = DEFAULT_MACRO_S3_KEY,
    stocks_silver_key: str = DEFAULT_SILVER_STOCKS_S3_KEY,
    macro_silver_key: str = DEFAULT_SILVER_MACRO_S3_KEY,
    dry_run: bool = False,
    save_local: bool = True,
) -> dict[str, dict[str, Any]]:
    """Punto de entrada asíncrono para ejecutar el ETL Silver de mercado."""
    etl = MercadoSilverETL()
    try:
        return await etl.ejecutar(
            stocks_bronze_key=stocks_bronze_key,
            macro_bronze_key=macro_bronze_key,
            stocks_silver_key=stocks_silver_key,
            macro_silver_key=macro_silver_key,
            stocks_local_path=DEFAULT_SILVER_STOCKS_LOCAL_PATH if save_local else None,
            macro_local_path=DEFAULT_SILVER_MACRO_LOCAL_PATH if save_local else None,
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
    parser.add_argument("--stocks-silver-key", default=DEFAULT_SILVER_STOCKS_S3_KEY, help="Clave R2 Silver de stocks.")
    parser.add_argument("--macro-silver-key", default=DEFAULT_SILVER_MACRO_S3_KEY, help="Clave R2 Silver de macro.")
    parser.add_argument("--dry-run", action="store_true", help="Ejecuta validaciones sin escribir en disco ni R2.")
    parser.add_argument("--no-local-backup", action="store_true", help="No guarda copia local en data/ (útil en Lambda).")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(
        run_silver_pipeline(
            stocks_bronze_key=args.stocks_bronze_key,
            macro_bronze_key=args.macro_bronze_key,
            stocks_silver_key=args.stocks_silver_key,
            macro_silver_key=args.macro_silver_key,
            dry_run=args.dry_run,
            save_local=not args.no_local_backup,
        )
    )
