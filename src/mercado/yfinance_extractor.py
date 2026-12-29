"""Módulo para la extracción y normalización en formato panel largo de cotizaciones vía yfinance."""

from datetime import date
import math
from typing import Any

import pandas as pd
import yfinance as yf

from shared.logging import Logger
from shared.tickets import TICKETS

logger = Logger("YFinanceExtractor")

BANCOS_TICKERS_DEFAULT: list[str] = list(TICKETS.keys())
MACRO_TICKERS_DEFAULT: list[str] = ["^VIX", "^GSPC", "^TNX", "^IRX", "HYG", "LQD", "KRE", "TLT"]
DEFAULT_START_DATE: str = "2009-01-01"
DEFAULT_END_DATE: str = "2024-01-01"

COLUMN_MAPPING: dict[str, str] = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}
PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "adj_close")
PANEL_COLUMNS: tuple[str, ...] = ("session_date", "ticker", "open", "high", "low", "close", "adj_close", "volume")


def _to_session_date(value: Any) -> date:
    """Convierte un índice temporal de yfinance a fecha calendario pura (YYYY-MM-DD, sin hora ni TZ)."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("America/New_York").tz_localize(None)
    return ts.date()


def _to_clean_float(value: Any) -> float | None:
    """Convierte valores numéricos a float nativo de Python, devolviendo None ante NaN/inf."""
    if value is None or pd.isna(value):
        return None
    fval = float(value)
    return None if not math.isfinite(fval) else fval


def _to_clean_int(value: Any) -> int | None:
    """Convierte volúmenes a int nativo de Python, devolviendo None ante NaN/inf."""
    fval = _to_clean_float(value)
    return None if fval is None else int(round(fval))


def _extraer_frames_por_ticker(
    df: pd.DataFrame,
    tickers: list[str] | None = None,
) -> list[tuple[str, pd.DataFrame]]:
    """Separa un DataFrame de yfinance (MultiIndex o simple) en pares (ticker, sub_df)."""
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = {str(x).strip() for x in df.columns.get_level_values(0)}
        lvl1 = {str(x).strip() for x in df.columns.get_level_values(1)}
        known_fields = set(COLUMN_MAPPING.keys())

        if lvl0 & known_fields:
            # Formato estándar de yfinance: (Campo, Ticker)
            df_work = df
            ticker_list = list(dict.fromkeys(str(t).strip() for t in df_work.columns.get_level_values(1)))
            return [(tk, df_work.xs(tk, axis=1, level=1)) for tk in ticker_list]

        if lvl1 & known_fields:
            # Formato group_by="ticker": (Ticker, Campo)
            df_work = df
            ticker_list = list(dict.fromkeys(str(t).strip() for t in df_work.columns.get_level_values(0)))
            return [(tk, df_work.xs(tk, axis=1, level=0)) for tk in ticker_list]

        raise ValueError("El MultiIndex de columnas no contiene campos OHLCV reconocidos de yfinance.")

    if not tickers or len(tickers) != 1:
        raise ValueError(
            "Para un DataFrame con columnas simples (sin MultiIndex) debe especificarse exactamente 1 ticker."
        )
    return [(str(tickers[0]).strip(), df)]


def normalizar_a_panel_largo(
    df: pd.DataFrame,
    tickers: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Transforma el DataFrame crudo de yfinance a formato panel largo (session_date, ticker).

    Devuelve una lista de diccionarios planos compatible directamente con `ParquetCompactor`,
    ordenada estrictamente por `(session_date, ticker)` y con `session_date` como `datetime.date`
    (solo día calendario, sin hora ni zona horaria).

    Args:
        df: DataFrame devuelto por `yf.download(...)`.
        tickers: Lista de tickers solicitados (necesaria solo si `df` no tiene MultiIndex).

    Returns:
        list[dict[str, Any]]: Registros normalizados listos para compactación Parquet.
    """
    if df is None or df.empty:
        return []

    records_by_key: dict[tuple[date, str], dict[str, Any]] = {}

    for ticker, sub_df in _extraer_frames_por_ticker(df, tickers=tickers):
        renamed = sub_df.rename(columns={k: v for k, v in COLUMN_MAPPING.items() if k in sub_df.columns})
        for idx, row in renamed.iterrows():
            record: dict[str, Any] = {
                "session_date": _to_session_date(idx),
                "ticker": ticker,
                "open": _to_clean_float(row.get("open")),
                "high": _to_clean_float(row.get("high")),
                "low": _to_clean_float(row.get("low")),
                "close": _to_clean_float(row.get("close")),
                "adj_close": _to_clean_float(row.get("adj_close")),
                "volume": _to_clean_int(row.get("volume")),
            }
            if all(record[col] is None for col in PRICE_COLUMNS):
                continue
            records_by_key[(record["session_date"], ticker)] = record

    ordered_keys = sorted(records_by_key.keys())
    return [records_by_key[key] for key in ordered_keys]


def descargar_cotizaciones_raw(
    tickers: list[str] | None = None,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
) -> list[dict[str, Any]]:
    """Descarga cotizaciones históricas sin ajuste automático y las normaliza a panel largo.

    Conserva precios nominales (`open`, `high`, `low`, `close`) junto con `adj_close`
    (`auto_adjust=False`) para preservar fidelidad en Bronze y permitir ajuste exacto
    por dividendos y detección de fechas ex-dividendo en Silver.

    Args:
        tickers: Lista de símbolos a descargar. Por defecto, los 6 bancos US Big 6.
        start_date: Fecha inicial inclusive en formato `YYYY-MM-DD` (por defecto `2009-01-01`).
        end_date: Fecha final exclusiva en formato `YYYY-MM-DD` (por defecto `2024-01-01`).

    Returns:
        list[dict[str, Any]]: Registros ordenados por `(session_date, ticker)`.
    """
    simbolos = list(tickers) if tickers else list(BANCOS_TICKERS_DEFAULT)
    logger.info(f"Descargando yfinance ({len(simbolos)} tickers) [{start_date} -> {end_date})...")

    df_raw = yf.download(
        tickers=simbolos,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        threads=True,
        progress=False,
    )
    records = normalizar_a_panel_largo(df_raw, tickers=simbolos)
    logger.info(f"Normalizados {len(records):,} registros en panel largo para {simbolos}.")
    return records
