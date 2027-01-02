"""ETL Gold: unificación multi-fuente (Stocks, Macro, SEC EDGAR y Prensa) en matriz tabular de modelado.

Implementa estrictamente el contrato de Capa Gold (`gold/market_sentiment_2010_2023.parquet`):
- Grano: `(session_date, ticker)` para los Big 6 bancos de EE. UU. en `2010-2023` (usando `2009`
  exclusivamente como *warm-up* para ventanas móviles).
- Zero Data Leakage: `shift(1)` estricto en mercado y macro; mapeo por timestamp real frente al
  calendario NYSE en SEC y prensa (`cutoff_time` configurable, por defecto `09:30` ET); `date_only`
  desplazado a la primera sesión NYSE estrictamente posterior.
- Zero Ticker Leakage: solo retornos, ratios adimensionales y volúmenes relativos por banco.
"""

import argparse
import asyncio
from bisect import bisect_left, bisect_right
from datetime import date, time
import json
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from dependencies.dependencies import get_compactor, get_storage_repository
from infrastructure.compaction.base import BaseDataCompactor
from infrastructure.storage.base import BaseStorageRepository
from mercado.etl_silver import (
    DEFAULT_SILVER_ALFRED_S3_KEY,
    DEFAULT_SILVER_CALENDAR_S3_KEY,
    DEFAULT_SILVER_MACRO_S3_KEY,
    DEFAULT_SILVER_STOCKS_S3_KEY,
)
from shared.logging import Logger

logger = Logger("GoldETL")

# Claves Silver canónicas en R2 (Gold lee estrictamente desde Capa Silver `processed/`)
DEFAULT_SILVER_ARTICULOS_S3_KEY: str = "processed/huggingface/multisource_bancos_2010_2023.parquet"
DEFAULT_SILVER_SEC_8K_S3_KEY: str = "processed/sec/8k-exhibits-sentiment-2010-2023.parquet"
DEFAULT_SILVER_SEC_10K_10Q_S3_KEY: str = "processed/sec/10k-10q-2010-2023.parquet"
DEFAULT_ALFRED_S3_KEY: str = "raw/alfred/macro_releases_2008_2023.parquet"

NY_TZ = ZoneInfo("America/New_York")
NYSE_CLOSE_TIME = time(16, 0)
BLS_RELEASE_TIME = time(8, 30)
DEFAULT_CUTOFF_TIME = "09:30"
DEFAULT_START_YEAR = 2010
DEFAULT_END_YEAR = 2023

DEFAULT_GOLD_S3_KEY: str = "gold/market_sentiment_2010_2023.parquet"
DEFAULT_GOLD_LOCAL_PATH: Path = Path("data/gold_market_sentiment_2010_2023.parquet")

SEC_LLM_FUNNEL_STAGES: frozenset[str] = frozenset({"llm_target", "llm_target_body"})
SEC_SUBSTANTIVE_ITEMS: frozenset[str] = frozenset(
    {
        "Item 2.02",
        "Item 8.01",
        "Item 7.01",
        "Item 1.01",
        "Item 2.01",
        "Item 2.05",
        "Item 2.06",
    }
)

CAP_DAYS_8K_LLM: int = 65
CAP_DAYS_10Q: int = 10
CAP_DAYS_10K: int = 15
CAP_DAYS_FOMC: int = 5
CAP_DAYS_NFP: int = 5
FOMC_SEP_MONTHS: frozenset[int] = frozenset({3, 6, 9, 12})
FOMC_SEP_WINDOW_MAX_TAU: int = 3
DEFAULT_MACRO_CALENDAR_PATH: Path = Path(__file__).resolve().parents[1] / "shared" / "macro_calendar_us.json"
NEWS_EMA_HALFLIFE: float = 3.0

REQUIRED_SILVER_MACRO_COLUMNS: frozenset[str] = frozenset(
    {
        "session_date",
        "vix_close",
        "spx_log_ret_1d",
        "tnx_chg_1d",
        "hyg_log_ret_1d",
        "lqd_log_ret_1d",
        "kre_log_ret_1d",
        "tlt_log_ret_1d",
    }
)

GOLD_KEY_COLUMNS: tuple[str, ...] = ("session_date", "ticker")
GOLD_TARGET_COLUMN: str = "target_overnight_gap"

GOLD_SEC_COLUMNS: tuple[str, ...] = (
    "sec_8k_sent_t0",
    "sec_8k_sent_prev_1_3d",
    "sec_8k_is_earnings_today",
    "sec_8k_has_overnight_t0",
    "days_since_last_8k_llm",
    "days_since_last_10q",
    "days_since_last_10k",
)

GOLD_NEWS_COLUMNS: tuple[str, ...] = (
    "news_sent_overnight_t0",
    "news_sent_intraday_prev_t0",
    "news_sent_date_only_t0",
    "news_sent_decay_3d",
    "news_sent_max_t0",
    "news_sent_min_t0",
    "news_rel_vol_20d",
)

GOLD_STOCKS_COLUMNS: tuple[str, ...] = (
    "log_ret_1d_t1",
    "overnight_gap_t1",
    "clv_t1",
    "range_1d_t1",
    "rv_5d",
    "rv_60d",
    "gk_vol_20d",
    "overnight_vol_20d",
    "vol_ratio_5_60",
    "downside_vol_20d",
    "ret_5d",
    "ret_20d",
    "pos_in_range_20d",
    "drawdown_60d",
    "dist_sma_200",
    "log_rel_vol_20d",
    "amihud_rel_20_60",
)

GOLD_CALENDAR_COLUMNS: tuple[str, ...] = (
    "days_since_prev_session",
    "is_quarter_end",
    "is_ex_dividend",
)

GOLD_MACRO_COLUMNS: tuple[str, ...] = (
    "vix_close_t1",
    "vix_ratio_20d",
    "tlt_rv_20d_t1",
    "hyg_lqd_spread_5d_t1",
    "kre_vs_spx_1d_t1",
    "kre_rv_20d_t1",
    "spx_log_ret_1d_t1",
    "spx_ret_5d_t1",
    "rel_ret_vs_spx_1d_t1",
    "beta_spx_60d",
    "tnx_chg_1d_t1",
    "cpi_core_accel_z_t0",
    "unemp_sahm_proxy",
    "days_to_next_nfp",
    "days_since_last_nfp",
    "days_to_next_fomc",
    "days_since_last_fomc",
    "is_fomc_sep_window",
)

GOLD_FEATURE_COLUMNS: tuple[str, ...] = (
    GOLD_SEC_COLUMNS
    + GOLD_NEWS_COLUMNS
    + GOLD_STOCKS_COLUMNS
    + GOLD_CALENDAR_COLUMNS
    + GOLD_MACRO_COLUMNS
)

GOLD_COLUMNS: tuple[str, ...] = GOLD_KEY_COLUMNS + (GOLD_TARGET_COLUMN,) + GOLD_FEATURE_COLUMNS

GOLD_NULLABLE_SENTIMENT_COLUMNS: frozenset[str] = frozenset(
    {
        "sec_8k_sent_t0",
        "sec_8k_sent_prev_1_3d",
        "news_sent_overnight_t0",
        "news_sent_intraday_prev_t0",
        "news_sent_date_only_t0",
        "news_sent_max_t0",
        "news_sent_min_t0",
        "cpi_core_accel_z_t0",
        "unemp_sahm_proxy",
    }
)


def _parse_cutoff_time(cutoff_str: str) -> time:
    """Convierte `'HH:MM'` en `datetime.time` validado."""
    parts = cutoff_str.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Formato inválido de cutoff_time: {cutoff_str!r}. Usa 'HH:MM'.")
    return time(int(parts[0]), int(parts[1]))


def _to_date(value: Any) -> date:
    """Normaliza cualquier representación temporal a `datetime.date` puro."""
    if type(value) is date:
        return value
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(NY_TZ).tz_localize(None)
    return ts.date()


def _to_ny_timestamp(value: Any) -> pd.Timestamp:
    """Convierte un valor temporal a `pd.Timestamp` con zona horaria `America/New_York`."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(NY_TZ)
    return ts.tz_convert(NY_TZ)


def _to_opt_float(value: Any) -> float | None:
    """Convierte a float nativo o None si es NaN/inf."""
    if value is None or pd.isna(value):
        return None
    fval = float(value)
    return None if not math.isfinite(fval) else fval


def mapear_eventos_a_sesion(
    df_events: pd.DataFrame,
    nyse_dates: list[date],
    cutoff_time: str = DEFAULT_CUTOFF_TIME,
) -> pd.DataFrame:
    """Asigna cada evento (SEC o Prensa) a su sesión NYSE efectiva y canal (`overnight`/`intraday`/`date_only`).

    Reglas anti-leakage estrictas:
    - Si `has_exact_time == False` (`date_only`): se ignora la hora ficticia (`00:00`) y se mapea
      a la **primera sesión NYSE estrictamente posterior** a su fecha en canal `date_only`
      (variable exclusiva de entrenamiento; en producción YFinance/Benzinga siempre traen hora).
    - Si `has_exact_time == True`: se busca la primera sesión NYSE cuya hora de corte
      (`cutoff_time`, por defecto `09:30 AM ET`) es estrictamente posterior al timestamp del evento.
      - Si el evento ocurrió después del cierre (`16:00 ET`) de la sesión NYSE anterior (incluye
        `afterhours` previo, fines de semana, festivos y `premarket` de hoy), va a `overnight`.
      - En caso contrario (ocurrió durante horario regular anterior), va a `intraday`.

    Args:
        df_events: DataFrame con columnas `datetime`, `has_exact_time` y opcionalmente `date`.
        nyse_dates: Lista ordenada de fechas hábiles NYSE (`datetime.date`).
        cutoff_time: Hora límite pre-apertura en formato `'HH:MM'` (ET).

    Returns:
        Copia del DataFrame con columnas `effective_session` y `effective_channel`, filtrando
        eventos posteriores a la última sesión disponible.
    """
    if df_events.empty or not nyse_dates:
        out = df_events.copy()
        out["effective_session"] = pd.Series(dtype="object")
        out["effective_channel"] = pd.Series(dtype="object")
        return out

    fechas_ord = sorted(nyse_dates)
    cutoff_t = _parse_cutoff_time(cutoff_time)
    cutoff_ts_list: list[pd.Timestamp] = [
        pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=cutoff_t.hour, minute=cutoff_t.minute, tz=NY_TZ)
        for d in fechas_ord
    ]
    close_ts_list: list[pd.Timestamp] = [
        pd.Timestamp(
            year=d.year,
            month=d.month,
            day=d.day,
            hour=NYSE_CLOSE_TIME.hour,
            minute=NYSE_CLOSE_TIME.minute,
            tz=NY_TZ,
        )
        for d in fechas_ord
    ]

    effective_sessions: list[date | None] = []
    effective_channels: list[str | None] = []

    has_exact_col = df_events["has_exact_time"].fillna(False).astype(bool).tolist()
    dt_col = df_events["datetime"].tolist()
    date_fallback_col = df_events["date"].tolist() if "date" in df_events.columns else [None] * len(df_events)

    for has_exact, raw_dt, raw_date in zip(has_exact_col, dt_col, date_fallback_col):
        if not has_exact:
            base_d = _to_date(raw_date if raw_date is not None and not pd.isna(raw_date) else raw_dt)
            idx = bisect_right(fechas_ord, base_d)
            if idx >= len(fechas_ord):
                effective_sessions.append(None)
                effective_channels.append(None)
            else:
                effective_sessions.append(fechas_ord[idx])
                effective_channels.append("date_only")
            continue

        ts_ny = _to_ny_timestamp(raw_dt)
        idx = bisect_right(cutoff_ts_list, ts_ny)
        if idx >= len(fechas_ord):
            effective_sessions.append(None)
            effective_channels.append(None)
            continue

        session_d = fechas_ord[idx]
        if idx == 0:
            # Primera sesión del calendario: solo es overnight si fue antes del corte el mismo día
            channel = "overnight" if ts_ny.date() == session_d else "intraday"
        else:
            prev_close = close_ts_list[idx - 1]
            channel = "overnight" if ts_ny > prev_close else "intraday"

        effective_sessions.append(session_d)
        effective_channels.append(channel)

    out = df_events.copy()
    out["effective_session"] = effective_sessions
    out["effective_channel"] = effective_channels
    return out[out["effective_session"].notna()].reset_index(drop=True)


def _calcular_dias_desde_evento(event_flags: pd.Series, cap: int) -> pd.Series:
    """Calcula sesiones NYSE desde el último evento (`0` el día del evento, tope `cap`).

    Los días previos al primer evento observado se inicializan al tope `cap` para evitar
    valores nulos o ceros falsos en enero de 2010.
    """
    result: list[int] = []
    days_since = cap
    for is_event in event_flags.astype(bool).tolist():
        if is_event:
            days_since = 0
        else:
            days_since = min(days_since + 1, cap)
        result.append(days_since)
    return pd.Series(result, index=event_flags.index, dtype="int64")


def construir_features_stocks(stocks_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Construye las 17 variables de cotizaciones (con `shift(1)`), 3 de calendario NYSE y el target.

    Preserva `2009–2023` completo para el cálculo de ventanas móviles (`200d`) y devuelve
    también `log_ret_1d` auxiliar (`_raw_log_ret_1d`) para el cálculo de `beta_spx_60d`.
    """
    if not stocks_rows:
        raise ValueError("El dataset Silver de stocks está vacío.")

    df = pd.DataFrame(stocks_rows)
    df["session_date"] = df["session_date"].map(_to_date)
    df = df.sort_values(["ticker", "session_date"]).reset_index(drop=True)

    gk_const = 2.0 * math.log(2.0) - 1.0
    bloques: list[pd.DataFrame] = []

    for _, g in df.groupby("ticker", sort=True):
        g = g.sort_values("session_date").copy()

        log_ret = g["log_ret_1d"].astype(float)
        gap = g["overnight_gap"].astype(float)
        clv = g["clv"].astype(float)
        adj_o = g["adj_open"].astype(float)
        adj_h = g["adj_high"].astype(float)
        adj_l = g["adj_low"].astype(float)
        adj_c = g["adj_close"].astype(float)
        close_raw = g["close"].astype(float)
        vol = g["volume"].astype(float)

        range_1d = np.log(adj_h / adj_l)
        rv_5 = log_ret.rolling(5, min_periods=5).std()
        rv_60 = log_ret.rolling(60, min_periods=60).std()

        hl_sq = np.log(adj_h / adj_l).pow(2)
        co_sq = np.log(adj_c / adj_o).pow(2)
        gk_var = (0.5 * hl_sq - gk_const * co_sq).rolling(20, min_periods=20).mean().clip(lower=0.0)
        gk_vol_20 = np.sqrt(gk_var)

        overnight_vol_20 = gap.rolling(20, min_periods=20).std()
        downside_vol_20 = np.sqrt(np.minimum(log_ret, 0.0).pow(2).rolling(20, min_periods=20).mean())

        ret_5 = log_ret.rolling(5, min_periods=5).sum()
        ret_20 = log_ret.rolling(20, min_periods=20).sum()

        low_20 = adj_l.rolling(20, min_periods=20).min()
        high_20 = adj_h.rolling(20, min_periods=20).max()
        pos_in_range_20 = (adj_c - low_20) / (high_20 - low_20 + 1e-8)

        drawdown_60 = adj_c / adj_c.rolling(60, min_periods=60).max() - 1.0
        dist_sma_200 = adj_c / adj_c.rolling(200, min_periods=200).mean() - 1.0

        log_rel_vol_20 = np.log((vol.shift(1) + 1.0) / (vol.shift(2).rolling(20, min_periods=20).mean() + 1.0))

        dollar_vol = close_raw * vol + 1e-8
        amihud_1d = log_ret.abs() / dollar_vol
        amihud_rel_20_60 = amihud_1d.rolling(20, min_periods=20).mean() / (
            amihud_1d.rolling(60, min_periods=60).mean() + 1e-18
        )

        rv_5_t1 = rv_5.shift(1)
        rv_60_t1 = rv_60.shift(1)

        out = pd.DataFrame(
            {
                "session_date": g["session_date"],
                "ticker": g["ticker"],
                "_raw_log_ret_1d": log_ret,
                GOLD_TARGET_COLUMN: gap,
                "log_ret_1d_t1": log_ret.shift(1),
                "overnight_gap_t1": gap.shift(1),
                "clv_t1": clv.shift(1),
                "range_1d_t1": range_1d.shift(1),
                "rv_5d": rv_5_t1,
                "rv_60d": rv_60_t1,
                "gk_vol_20d": gk_vol_20.shift(1),
                "overnight_vol_20d": overnight_vol_20.shift(1),
                "vol_ratio_5_60": rv_5_t1 / (rv_60_t1 + 1e-6),
                "downside_vol_20d": downside_vol_20.shift(1),
                "ret_5d": ret_5.shift(1),
                "ret_20d": ret_20.shift(1),
                "pos_in_range_20d": pos_in_range_20.shift(1),
                "drawdown_60d": drawdown_60.shift(1),
                "dist_sma_200": dist_sma_200.shift(1),
                "log_rel_vol_20d": log_rel_vol_20,
                "amihud_rel_20_60": amihud_rel_20_60.shift(1),
                "days_since_prev_session": g["days_since_prev_session"],
                "is_quarter_end": g["is_quarter_end"].astype(bool).astype("int64"),
                "is_ex_dividend": g["is_ex_dividend"].astype(bool).astype("int64"),
            }
        )
        bloques.append(out)

    return pd.concat(bloques, ignore_index=True)


def _cargar_fechas_calendario_local(
    key: str,
    calendar_path: Path = DEFAULT_MACRO_CALENDAR_PATH,
) -> list[date]:
    """Carga una lista de fechas oficiales (`fomc_scheduled_dates`, `nfp_release_dates`) desde JSON local."""
    payload = json.loads(calendar_path.read_text(encoding="utf-8"))
    raw = payload.get(key, [])
    if not raw:
        raise ValueError(f"Calendario [{key}] vacío o inválido en [{calendar_path}].")
    return sorted(_to_date(d) for d in raw)


def _cargar_fechas_fomc_programadas(calendar_path: Path = DEFAULT_MACRO_CALENDAR_PATH) -> list[date]:
    """Carga las fechas oficiales de anuncios FOMC programados desde `macro_calendar_us.json`."""
    return _cargar_fechas_calendario_local("fomc_scheduled_dates", calendar_path=calendar_path)


def _cargar_fechas_nfp_programadas(calendar_path: Path = DEFAULT_MACRO_CALENDAR_PATH) -> list[date]:
    """Carga las fechas oficiales de publicación NFP / Employment Situation desde `macro_calendar_us.json`."""
    return _cargar_fechas_calendario_local("nfp_release_dates", calendar_path=calendar_path)


def _construir_contadores_calendario_evento(
    session_dates: list[date],
    event_dates: list[date],
    cap_days: int,
) -> tuple[list[int], list[int], list[tuple[int, date]], list[int]]:
    """Calcula contadores acotados (`days_to_next` en `0..cap`, `days_since_last` en `1..cap`) para eventos programados."""
    fechas_ev = sorted(event_dates)
    n_sessions = len(session_dates)

    ev_idx_and_date: list[tuple[int, date]] = []
    first_session = session_dates[0] if session_dates else None
    for ed in fechas_ev:
        if first_session is not None and ed < first_session:
            continue
        pos = bisect_left(session_dates, ed)
        if pos < n_sessions:
            ev_idx_and_date.append((pos, ed))

    ev_indices = [x[0] for x in ev_idx_and_date]
    days_to_next: list[int] = []
    days_since_last: list[int] = []

    for idx, d in enumerate(session_dates):
        pos_next = bisect_left(ev_indices, idx)
        if pos_next < len(ev_indices):
            next_idx, _ = ev_idx_and_date[pos_next]
            d_to_next = min(next_idx - idx, cap_days)
        else:
            pos_raw = bisect_left(fechas_ev, d)
            if pos_raw < len(fechas_ev):
                cal_diff = (fechas_ev[pos_raw] - d).days
                d_to_next = min(max(cal_diff, 0), cap_days)
            else:
                d_to_next = cap_days

        pos_prev = pos_next - 1
        if pos_prev >= 0:
            prev_idx, _ = ev_idx_and_date[pos_prev]
            d_since_last = min(idx - prev_idx, cap_days)
        else:
            d_since_last = cap_days

        days_to_next.append(int(d_to_next))
        days_since_last.append(int(d_since_last))

    return days_to_next, days_since_last, ev_idx_and_date, ev_indices


def _construir_features_calendario_fomc(
    session_dates: list[date],
    fomc_dates: list[date] | None = None,
    cap_days: int = CAP_DAYS_FOMC,
) -> pd.DataFrame:
    """Construye los contadores acotados FOMC (`0..cap_days`, `1..cap_days`) y `is_fomc_sep_window`.

    Regla estricta de Zero Data Leakage (corte 09:30 AM ET vs anuncio FOMC 14:00 ET):
    - En la mañana del día del anuncio (`tau = 0`), `days_to_next_fomc = 0` y `days_since_last_fomc`
      mide las sesiones desde la reunión *anterior* (no la de hoy, que aún no ha ocurrido).
    - En la primera apertura posterior (`tau = +1`), `days_since_last_fomc = 1` (subsume `is_fomc_prev_day`).
    - `is_fomc_sep_window = 1` únicamente en `tau in [0, +3]` para reuniones trimestrales con SEP / Dot Plot
      (marzo, junio, septiembre y diciembre), 100 % públicas con >1 año de antelación.
    """
    fechas_fomc = sorted(fomc_dates) if fomc_dates is not None else _cargar_fechas_fomc_programadas()
    days_to_next, days_since_last, fomc_idx_and_date, fomc_indices = _construir_contadores_calendario_evento(
        session_dates=session_dates,
        event_dates=fechas_fomc,
        cap_days=cap_days,
    )

    is_sep_window: list[int] = []
    for idx, d in enumerate(session_dates):
        pos_next = bisect_left(fomc_indices, idx)
        if pos_next < len(fomc_indices):
            next_idx, next_fd = fomc_idx_and_date[pos_next]
            is_sep_today = (next_idx == idx) and (next_fd.month in FOMC_SEP_MONTHS)
        else:
            pos_raw = bisect_left(fechas_fomc, d)
            is_sep_today = (
                pos_raw < len(fechas_fomc)
                and (fechas_fomc[pos_raw] - d).days == 0
                and (fechas_fomc[pos_raw].month in FOMC_SEP_MONTHS)
            )

        pos_prev = pos_next - 1
        if pos_prev >= 0:
            prev_idx, prev_fd = fomc_idx_and_date[pos_prev]
            raw_since = idx - prev_idx
            is_sep_post = (1 <= raw_since <= FOMC_SEP_WINDOW_MAX_TAU) and (prev_fd.month in FOMC_SEP_MONTHS)
        else:
            is_sep_post = False

        is_sep_window.append(1 if (is_sep_today or is_sep_post) else 0)

    return pd.DataFrame(
        {
            "days_to_next_fomc": pd.Series(days_to_next, dtype="int64"),
            "days_since_last_fomc": pd.Series(days_since_last, dtype="int64"),
            "is_fomc_sep_window": pd.Series(is_sep_window, dtype="int64"),
        }
    )


def _construir_features_calendario_nfp(
    session_dates: list[date],
    nfp_dates: list[date] | None = None,
    cap_days: int = CAP_DAYS_NFP,
) -> pd.DataFrame:
    """Construye los contadores acotados NFP (`days_to_next_nfp` en `0..5` y `days_since_last_nfp` en `1..5`).

    Análogo a FOMC (`cap = 5`, sin NaN ni solapamiento mensual):
    - `days_to_next_nfp == 1` en `t-1` (compresión previa `0.76x`).
    - `days_to_next_nfp == 0` en `t=0` (mañana de publicación NFP `08:30 ET`, choque `1.20x`).
    - `days_since_last_nfp == 1` en `t+1` (arrastre post-NFP `1.22x`).
    """
    fechas_nfp = sorted(nfp_dates) if nfp_dates is not None else _cargar_fechas_nfp_programadas()
    days_to_next, days_since_last, _, _ = _construir_contadores_calendario_evento(
        session_dates=session_dates,
        event_dates=fechas_nfp,
        cap_days=cap_days,
    )
    return pd.DataFrame(
        {
            "days_to_next_nfp": pd.Series(days_to_next, dtype="int64"),
            "days_since_last_nfp": pd.Series(days_since_last, dtype="int64"),
        }
    )


def _construir_unemp_sahm_proxy(
    session_dates: list[date],
    alfred_rows: list[dict[str, Any]] | None = None,
    cutoff_time: str = DEFAULT_CUTOFF_TIME,
) -> pd.Series:
    """Calcula `unemp_sahm_proxy` (Regla de Sahm causal sobre `UNRATE` Point-in-Time).

    Fórmula (Sahm, 2019): `ma3(UNRATE) - min_12m(ma3(UNRATE)) >= 0`, alineada a `session_date`
    estrictamente por `release_date` (`08:30 AM ET`) mediante `merge_asof(direction="backward")`:
    - Si `cutoff_time >= 08:30`, el dato publicado hoy ya es visible en `t+0` (`allow_exact_matches=True`).
    - Si `cutoff_time < 08:30`, solo son visibles publicaciones estrictamente anteriores (`allow_exact_matches=False`).
    """
    if not alfred_rows or not session_dates:
        return pd.Series([np.nan] * len(session_dates), dtype="float64")

    df_a = pd.DataFrame(alfred_rows)
    if df_a.empty or "series_id" not in df_a.columns:
        return pd.Series([np.nan] * len(session_dates), dtype="float64")

    df_u = df_a[df_a["series_id"] == "UNRATE"].copy()
    if df_u.empty:
        return pd.Series([np.nan] * len(session_dates), dtype="float64")

    df_u["observation_date"] = df_u["observation_date"].map(_to_date)
    df_u["release_date"] = df_u["release_date"].map(_to_date)
    df_u["value"] = df_u["value"].astype(float)
    df_u = df_u.sort_values("observation_date").reset_index(drop=True)

    ma3 = df_u["value"].rolling(3, min_periods=3).mean()
    min12 = ma3.rolling(12, min_periods=12).min()
    df_u["unemp_sahm_proxy"] = (ma3 - min12).clip(lower=0.0)
    df_u = df_u.dropna(subset=["unemp_sahm_proxy"]).sort_values("release_date")
    if df_u.empty:
        return pd.Series([np.nan] * len(session_dates), dtype="float64")

    # Si hubiera dos observaciones publicadas el mismo día, conservar la observación más reciente
    df_u = df_u.drop_duplicates(subset=["release_date"], keep="last")

    left = pd.DataFrame({"session_ts": pd.to_datetime(session_dates)})
    right = pd.DataFrame(
        {
            "release_ts": pd.to_datetime(df_u["release_date"]),
            "unemp_sahm_proxy": df_u["unemp_sahm_proxy"].to_numpy(dtype=float),
        }
    ).sort_values("release_ts")

    allow_exact = _parse_cutoff_time(cutoff_time) >= BLS_RELEASE_TIME
    merged = pd.merge_asof(
        left,
        right,
        left_on="session_ts",
        right_on="release_ts",
        direction="backward",
        allow_exact_matches=allow_exact,
    )
    return merged["unemp_sahm_proxy"].astype("float64")


def _construir_cpi_core_accel_z(
    session_dates: list[date],
    alfred_rows: list[dict[str, Any]] | None = None,
) -> pd.Series:
    """Calcula `cpi_core_accel_z_t0` a partir de `CPILFENS` (IPC Subyacente NSA, sin revisiones).

    Mide si la inflación subyacente interanual se acelera (`>0`) o se frena (`<0`) respecto a su
    ritmo de los 12 meses previos ya publicados (z-score estrictamente causal). Solo toma valor el
    día de publicación (`08:30 AM ET -> t+0`) y es `NaN` el resto de sesiones.
    """
    if not alfred_rows:
        return pd.Series([np.nan] * len(session_dates), dtype="float64")

    df_a = pd.DataFrame(alfred_rows)
    if df_a.empty or "series_id" not in df_a.columns:
        return pd.Series([np.nan] * len(session_dates), dtype="float64")

    df_core = df_a[df_a["series_id"] == "CPILFENS"].copy()
    if df_core.empty:
        return pd.Series([np.nan] * len(session_dates), dtype="float64")

    df_core["observation_date"] = df_core["observation_date"].map(_to_date)
    df_core["release_date"] = df_core["release_date"].map(_to_date)
    df_core["value"] = df_core["value"].astype(float)
    df_core = df_core.sort_values("observation_date").reset_index(drop=True)

    yoy = (df_core["value"] / df_core["value"].shift(12) - 1.0) * 100.0
    accel = yoy - yoy.shift(1)
    mu12 = accel.shift(1).rolling(12, min_periods=6).mean()
    sd12 = accel.shift(1).rolling(12, min_periods=6).std()
    df_core["cpi_core_accel_z"] = (accel - mu12) / (sd12 + 1e-8)

    by_session: dict[date, float] = {}
    first_session = session_dates[0]
    for _, row in df_core.dropna(subset=["cpi_core_accel_z"]).iterrows():
        rel_d = row["release_date"]
        if rel_d < first_session:
            continue
        pos = bisect_left(session_dates, rel_d)
        if pos < len(session_dates) and (session_dates[pos] - rel_d).days <= 4:
            by_session[session_dates[pos]] = float(row["cpi_core_accel_z"])

    return pd.Series([by_session.get(d, np.nan) for d in session_dates], dtype="float64")


def construir_features_macro(
    macro_rows: list[dict[str, Any]],
    fomc_dates: list[date] | None = None,
    nfp_dates: list[date] | None = None,
    alfred_rows: list[dict[str, Any]] | None = None,
    cutoff_time: str = DEFAULT_CUTOFF_TIME,
) -> pd.DataFrame:
    """Construye las 16 variables macro puras (con `shift(1)` salvo calendario FOMC/NFP y datos BLS 08:30 ET).

    Devuelve también `_raw_spx_log_ret_1d` para el cálculo de `beta_spx_60d` al cruzar con stocks.
    """
    if not macro_rows:
        raise ValueError("El dataset Silver macro está vacío.")

    df = pd.DataFrame(macro_rows)
    missing = REQUIRED_SILVER_MACRO_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Silver Macro desactualizado: faltan columnas obligatorias {sorted(missing)}. "
            "Re-ejecuta `mercado.etl_bronze --dataset all` y `mercado.etl_silver`."
        )

    df["session_date"] = df["session_date"].map(_to_date)
    df = df.sort_values("session_date").reset_index(drop=True)

    vix = df["vix_close"].astype(float)
    spx_ret = df["spx_log_ret_1d"].astype(float)
    tnx_chg = df["tnx_chg_1d"].astype(float)
    hyg_ret = df["hyg_log_ret_1d"].astype(float)
    lqd_ret = df["lqd_log_ret_1d"].astype(float)
    kre_ret = df["kre_log_ret_1d"].astype(float)
    tlt_ret = df["tlt_log_ret_1d"].astype(float)

    vix_ratio = vix / vix.rolling(20, min_periods=20).mean()
    tlt_rv_20 = tlt_ret.rolling(20, min_periods=20).std()
    hyg_lqd_5d = hyg_ret.rolling(5, min_periods=5).sum() - lqd_ret.rolling(5, min_periods=5).sum()
    kre_vs_spx = kre_ret - spx_ret
    kre_rv_20 = kre_ret.rolling(20, min_periods=20).std()
    spx_ret_5d = spx_ret.rolling(5, min_periods=5).sum()

    session_dates_list = df["session_date"].tolist()
    df_fomc_cal = _construir_features_calendario_fomc(
        session_dates=session_dates_list,
        fomc_dates=fomc_dates,
    )
    df_nfp_cal = _construir_features_calendario_nfp(
        session_dates=session_dates_list,
        nfp_dates=nfp_dates,
    )
    cpi_core_z = _construir_cpi_core_accel_z(
        session_dates=session_dates_list,
        alfred_rows=alfred_rows,
    )
    unemp_sahm = _construir_unemp_sahm_proxy(
        session_dates=session_dates_list,
        alfred_rows=alfred_rows,
        cutoff_time=cutoff_time,
    )

    return pd.DataFrame(
        {
            "session_date": df["session_date"],
            "_raw_spx_log_ret_1d": spx_ret,
            "vix_close_t1": vix.shift(1),
            "vix_ratio_20d": vix_ratio.shift(1),
            "tlt_rv_20d_t1": tlt_rv_20.shift(1),
            "hyg_lqd_spread_5d_t1": hyg_lqd_5d.shift(1),
            "kre_vs_spx_1d_t1": kre_vs_spx.shift(1),
            "kre_rv_20d_t1": kre_rv_20.shift(1),
            "spx_log_ret_1d_t1": spx_ret.shift(1),
            "spx_ret_5d_t1": spx_ret_5d.shift(1),
            "tnx_chg_1d_t1": tnx_chg.shift(1),
            "cpi_core_accel_z_t0": cpi_core_z,
            "unemp_sahm_proxy": unemp_sahm,
            "days_to_next_nfp": df_nfp_cal["days_to_next_nfp"],
            "days_since_last_nfp": df_nfp_cal["days_since_last_nfp"],
            "days_to_next_fomc": df_fomc_cal["days_to_next_fomc"],
            "days_since_last_fomc": df_fomc_cal["days_since_last_fomc"],
            "is_fomc_sep_window": df_fomc_cal["is_fomc_sep_window"],
        }
    )


def construir_features_sec(
    sec_8k_rows: list[dict[str, Any]],
    sec_10k_10q_rows: list[dict[str, Any]],
    panel_keys: pd.DataFrame,
    nyse_dates: list[date],
    cutoff_time: str = DEFAULT_CUTOFF_TIME,
) -> pd.DataFrame:
    """Construye las 7 variables definitivas de SEC EDGAR alineadas al panel `(session_date, ticker)`."""
    base = panel_keys[["session_date", "ticker"]].sort_values(["ticker", "session_date"]).reset_index(drop=True)

    # --- Form 8-K ---
    df_8k = pd.DataFrame(sec_8k_rows)
    if not df_8k.empty:
        df_8k = mapear_eventos_a_sesion(df_8k, nyse_dates=nyse_dates, cutoff_time=cutoff_time)

        # Flag de resultados: usa `resolved_8k_items` contiene "2.02" (o linked_item == "Item 2.02")
        resolved_str = df_8k["resolved_8k_items"].fillna("").astype(str)
        linked_str = df_8k["linked_item"].fillna("").astype(str)
        is_202 = resolved_str.str.contains("2.02", regex=False) | (linked_str == "Item 2.02")
        earnings_keys = (
            df_8k.loc[is_202, ["effective_session", "ticker"]]
            .drop_duplicates()
            .rename(columns={"effective_session": "session_date"})
        )
        earnings_keys["sec_8k_is_earnings_today"] = 1

        # Todos los registros 8-K de processed/sec/ (evaluados por LLM, sin excluir neutros ni ítems)
        df_sub = df_8k.loc[df_8k["sentiment_score"].notna()].copy()
        if not df_sub.empty:
            df_sub["sentiment_score"] = df_sub["sentiment_score"].astype(float)
            # Agrupar primero por accession_number para no sobreponderar filings con múltiples anexos
            per_acc = (
                df_sub.groupby(["effective_session", "ticker", "accession_number"], as_index=False)
                .agg(
                    acc_sent=("sentiment_score", "mean"),
                    acc_overnight=("effective_channel", lambda s: int((s == "overnight").any())),
                )
            )
            agg_8k = (
                per_acc.groupby(["effective_session", "ticker"], as_index=False)
                .agg(
                    sec_8k_sent_t0=("acc_sent", "mean"),
                    sec_8k_has_overnight_t0=("acc_overnight", "max"),
                )
                .rename(columns={"effective_session": "session_date"})
            )
        else:
            agg_8k = pd.DataFrame(columns=["session_date", "ticker", "sec_8k_sent_t0", "sec_8k_has_overnight_t0"])
    else:
        earnings_keys = pd.DataFrame(columns=["session_date", "ticker", "sec_8k_is_earnings_today"])
        agg_8k = pd.DataFrame(columns=["session_date", "ticker", "sec_8k_sent_t0", "sec_8k_has_overnight_t0"])

    # --- Form 10-Q / 10-K ---
    df_per = pd.DataFrame(sec_10k_10q_rows)
    if not df_per.empty:
        df_per = mapear_eventos_a_sesion(df_per, nyse_dates=nyse_dates, cutoff_time=cutoff_time)
        keys_10q = (
            df_per.loc[df_per["form"] == "10-Q", ["effective_session", "ticker"]]
            .drop_duplicates()
            .rename(columns={"effective_session": "session_date"})
        )
        keys_10q["_has_10q"] = 1
        keys_10k = (
            df_per.loc[df_per["form"] == "10-K", ["effective_session", "ticker"]]
            .drop_duplicates()
            .rename(columns={"effective_session": "session_date"})
        )
        keys_10k["_has_10k"] = 1
    else:
        keys_10q = pd.DataFrame(columns=["session_date", "ticker", "_has_10q"])
        keys_10k = pd.DataFrame(columns=["session_date", "ticker", "_has_10k"])

    merged = (
        base.merge(agg_8k, on=["session_date", "ticker"], how="left")
        .merge(earnings_keys, on=["session_date", "ticker"], how="left")
        .merge(keys_10q, on=["session_date", "ticker"], how="left")
        .merge(keys_10k, on=["session_date", "ticker"], how="left")
    )

    merged["sec_8k_is_earnings_today"] = merged["sec_8k_is_earnings_today"].fillna(0).astype("int64")
    merged["sec_8k_has_overnight_t0"] = merged["sec_8k_has_overnight_t0"].fillna(0).astype("int64")
    merged["_has_10q"] = merged["_has_10q"].fillna(0).astype("int64")
    merged["_has_10k"] = merged["_has_10k"].fillna(0).astype("int64")

    bloques: list[pd.DataFrame] = []
    for _, g in merged.groupby("ticker", sort=True):
        g = g.sort_values("session_date").copy()
        g["sec_8k_sent_prev_1_3d"] = g["sec_8k_sent_t0"].shift(1).rolling(3, min_periods=1).mean()
        g["days_since_last_8k_llm"] = _calcular_dias_desde_evento(g["sec_8k_sent_t0"].notna(), CAP_DAYS_8K_LLM)
        g["days_since_last_10q"] = _calcular_dias_desde_evento(g["_has_10q"] == 1, CAP_DAYS_10Q)
        g["days_since_last_10k"] = _calcular_dias_desde_evento(g["_has_10k"] == 1, CAP_DAYS_10K)
        bloques.append(g)

    out = pd.concat(bloques, ignore_index=True)
    return out[["session_date", "ticker", *GOLD_SEC_COLUMNS]]


def construir_features_articulos(
    articulos_rows: list[dict[str, Any]],
    panel_keys: pd.DataFrame,
    nyse_dates: list[date],
    cutoff_time: str = DEFAULT_CUTOFF_TIME,
    ema_halflife: float = NEWS_EMA_HALFLIFE,
) -> pd.DataFrame:
    """Construye las 6 variables definitivas de prensa alineadas al panel `(session_date, ticker)`."""
    base = panel_keys[["session_date", "ticker"]].sort_values(["ticker", "session_date"]).reset_index(drop=True)

    df_art = pd.DataFrame(articulos_rows)
    if not df_art.empty:
        df_art = mapear_eventos_a_sesion(df_art, nyse_dates=nyse_dates, cutoff_time=cutoff_time)
        df_art["sentiment_score"] = df_art["sentiment_score"].astype(float)

        agg_all = (
            df_art.groupby(["effective_session", "ticker"], as_index=False)
            .agg(
                _daily_sent_mean=("sentiment_score", "mean"),
                news_sent_max_t0=("sentiment_score", "max"),
                news_sent_min_t0=("sentiment_score", "min"),
                _news_count=("sentiment_score", "size"),
            )
            .rename(columns={"effective_session": "session_date"})
        )

        agg_ov = (
            df_art.loc[df_art["effective_channel"] == "overnight"]
            .groupby(["effective_session", "ticker"], as_index=False)
            .agg(news_sent_overnight_t0=("sentiment_score", "mean"))
            .rename(columns={"effective_session": "session_date"})
        )

        agg_intra = (
            df_art.loc[df_art["effective_channel"] == "intraday"]
            .groupby(["effective_session", "ticker"], as_index=False)
            .agg(news_sent_intraday_prev_t0=("sentiment_score", "mean"))
            .rename(columns={"effective_session": "session_date"})
        )

        agg_date_only = (
            df_art.loc[df_art["effective_channel"] == "date_only"]
            .groupby(["effective_session", "ticker"], as_index=False)
            .agg(news_sent_date_only_t0=("sentiment_score", "mean"))
            .rename(columns={"effective_session": "session_date"})
        )
    else:
        agg_all = pd.DataFrame(
            columns=["session_date", "ticker", "_daily_sent_mean", "news_sent_max_t0", "news_sent_min_t0", "_news_count"]
        )
        agg_ov = pd.DataFrame(columns=["session_date", "ticker", "news_sent_overnight_t0"])
        agg_intra = pd.DataFrame(columns=["session_date", "ticker", "news_sent_intraday_prev_t0"])
        agg_date_only = pd.DataFrame(columns=["session_date", "ticker", "news_sent_date_only_t0"])

    merged = (
        base.merge(agg_all, on=["session_date", "ticker"], how="left")
        .merge(agg_ov, on=["session_date", "ticker"], how="left")
        .merge(agg_intra, on=["session_date", "ticker"], how="left")
        .merge(agg_date_only, on=["session_date", "ticker"], how="left")
    )
    merged["_news_count"] = merged["_news_count"].fillna(0.0).astype(float)

    bloques: list[pd.DataFrame] = []
    for _, g in merged.groupby("ticker", sort=True):
        g = g.sort_values("session_date").copy()
        # Regla 1 (Sección 3.5): rellenar días silenciosos con 0.0 para que la EMA decaiga hacia 0
        g["news_sent_decay_3d"] = (
            g["_daily_sent_mean"].fillna(0.0).ewm(halflife=ema_halflife, adjust=False).mean().shift(1).fillna(0.0)
        )
        ma20_prev = g["_news_count"].shift(1).rolling(20, min_periods=1).mean().fillna(0.0)
        g["news_rel_vol_20d"] = g["_news_count"] / (ma20_prev + 1.0)
        bloques.append(g)

    out = pd.concat(bloques, ignore_index=True)
    return out[["session_date", "ticker", *GOLD_NEWS_COLUMNS]]


def validar_contrato_gold(df_gold: pd.DataFrame) -> None:
    """Valida el contrato estricto de Capa Gold (columnas, unicidad, NaN y rangos)."""
    if list(df_gold.columns) != list(GOLD_COLUMNS):
        raise ValueError(f"Columnas Gold inválidas. Esperadas={list(GOLD_COLUMNS)}, reales={list(df_gold.columns)}")

    if df_gold.duplicated(subset=["session_date", "ticker"]).any():
        raise ValueError("Se detectaron duplicados en la clave primaria (session_date, ticker).")

    non_nullable = [c for c in GOLD_COLUMNS if c not in GOLD_NULLABLE_SENTIMENT_COLUMNS]
    null_counts = df_gold[non_nullable].isna().sum()
    bad_nulls = null_counts[null_counts > 0].to_dict()
    if bad_nulls:
        raise ValueError(f"Se detectaron NaN prohibidos en Capa Gold: {bad_nulls}")

    if not df_gold["days_since_last_8k_llm"].between(0, CAP_DAYS_8K_LLM).all():
        raise ValueError("days_since_last_8k_llm fuera de rango.")
    if not df_gold["days_since_last_10q"].between(0, CAP_DAYS_10Q).all():
        raise ValueError("days_since_last_10q fuera de rango.")
    if not df_gold["days_since_last_10k"].between(0, CAP_DAYS_10K).all():
        raise ValueError("days_since_last_10k fuera de rango.")
    if not df_gold["days_to_next_fomc"].between(0, CAP_DAYS_FOMC).all():
        raise ValueError("days_to_next_fomc fuera de rango.")
    if not df_gold["days_since_last_fomc"].between(1, CAP_DAYS_FOMC).all():
        raise ValueError("days_since_last_fomc fuera de rango.")
    if not df_gold["is_fomc_sep_window"].isin([0, 1]).all():
        raise ValueError("is_fomc_sep_window fuera de rango (debe ser 0 o 1).")
    if not df_gold["days_to_next_nfp"].between(0, CAP_DAYS_NFP).all():
        raise ValueError("days_to_next_nfp fuera de rango.")
    if not df_gold["days_since_last_nfp"].between(1, CAP_DAYS_NFP).all():
        raise ValueError("days_since_last_nfp fuera de rango.")
    sahm_non_null = df_gold["unemp_sahm_proxy"].dropna()
    if not sahm_non_null.empty and (sahm_non_null < 0.0).any():
        raise ValueError("unemp_sahm_proxy contiene valores negativos.")


def ensamblar_gold(
    stocks_rows: list[dict[str, Any]],
    macro_rows: list[dict[str, Any]],
    sec_8k_rows: list[dict[str, Any]],
    sec_10k_10q_rows: list[dict[str, Any]],
    articulos_rows: list[dict[str, Any]],
    alfred_rows: list[dict[str, Any]] | None = None,
    fomc_dates: list[date] | None = None,
    nfp_dates: list[date] | None = None,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    cutoff_time: str = DEFAULT_CUTOFF_TIME,
    ema_halflife: float = NEWS_EMA_HALFLIFE,
) -> list[dict[str, Any]]:
    """Unifica las fuentes Silver (+ ALFRED Silver) en la matriz Gold validada (`52` features + `1` target).

    Returns:
        Lista de diccionarios planos lista para compactar con `BaseDataCompactor.compact()`.
    """
    df_stocks = construir_features_stocks(stocks_rows)
    df_macro = construir_features_macro(
        macro_rows,
        fomc_dates=fomc_dates,
        nfp_dates=nfp_dates,
        alfred_rows=alfred_rows,
        cutoff_time=cutoff_time,
    )

    # Cruce Stocks + Macro sobre todo 2009-2023 para calcular `beta_spx_60d` y `rel_ret_vs_spx_1d_t1`
    df_mkt = df_stocks.merge(df_macro, on="session_date", how="inner")
    df_mkt = df_mkt.sort_values(["ticker", "session_date"]).reset_index(drop=True)

    mkt_bloques: list[pd.DataFrame] = []
    for _, g in df_mkt.groupby("ticker", sort=True):
        g = g.sort_values("session_date").copy()
        r_b = g["_raw_log_ret_1d"].astype(float)
        r_m = g["_raw_spx_log_ret_1d"].astype(float)
        cov_60 = r_b.rolling(60, min_periods=60).cov(r_m)
        var_60 = r_m.rolling(60, min_periods=60).var()
        g["beta_spx_60d"] = (cov_60 / (var_60 + 1e-12)).shift(1)
        g["rel_ret_vs_spx_1d_t1"] = g["log_ret_1d_t1"] - g["spx_log_ret_1d_t1"]
        mkt_bloques.append(g)

    df_mkt = pd.concat(mkt_bloques, ignore_index=True)

    # Calendario NYSE completo (2009-2023) para mapear eventos sin perder el primer día de 2010
    nyse_dates_all = sorted(df_mkt["session_date"].unique().tolist())

    # Recorte al periodo objetivo (2010-2023) tras el warm-up de 2009
    mask_period = df_mkt["session_date"].map(lambda d: start_year <= d.year <= end_year)
    df_panel = df_mkt.loc[mask_period].drop(columns=["_raw_log_ret_1d", "_raw_spx_log_ret_1d"]).reset_index(drop=True)
    df_panel["days_since_prev_session"] = df_panel["days_since_prev_session"].astype("int64")

    panel_keys = df_panel[["session_date", "ticker"]]
    df_sec = construir_features_sec(
        sec_8k_rows=sec_8k_rows,
        sec_10k_10q_rows=sec_10k_10q_rows,
        panel_keys=panel_keys,
        nyse_dates=nyse_dates_all,
        cutoff_time=cutoff_time,
    )
    df_news = construir_features_articulos(
        articulos_rows=articulos_rows,
        panel_keys=panel_keys,
        nyse_dates=nyse_dates_all,
        cutoff_time=cutoff_time,
        ema_halflife=ema_halflife,
    )

    df_gold = (
        df_panel.merge(df_sec, on=["session_date", "ticker"], how="left")
        .merge(df_news, on=["session_date", "ticker"], how="left")
        .sort_values(["session_date", "ticker"])
        .reset_index(drop=True)
    )
    df_gold = df_gold[list(GOLD_COLUMNS)]
    validar_contrato_gold(df_gold)

    int_cols = {
        "sec_8k_is_earnings_today",
        "sec_8k_has_overnight_t0",
        "days_since_last_8k_llm",
        "days_since_last_10q",
        "days_since_last_10k",
        "days_since_prev_session",
        "is_quarter_end",
        "is_ex_dividend",
        "days_to_next_nfp",
        "days_since_last_nfp",
        "days_to_next_fomc",
        "days_since_last_fomc",
        "is_fomc_sep_window",
    }

    records: list[dict[str, Any]] = []
    for row in df_gold.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for col in GOLD_COLUMNS:
            val = row[col]
            if col == "session_date":
                clean[col] = _to_date(val)
            elif col == "ticker":
                clean[col] = str(val)
            elif col in int_cols:
                clean[col] = int(val)
            else:
                clean[col] = _to_opt_float(val)
        records.append(clean)
    return records


class GoldETL:
    """Orquestador ETL de Capa Gold: lee los 5 Silver de R2, ensambla Gold y persiste en R2/local."""

    def __init__(
        self,
        storage: BaseStorageRepository | None = None,
        compactor: BaseDataCompactor | None = None,
    ) -> None:
        self.storage = storage or get_storage_repository()
        self.compactor = compactor or get_compactor()

    async def close(self) -> None:
        """Cierra limpiamente el pool de almacenamiento."""
        await self.storage.close()

    async def _cargar_calendario_silver(self, calendar_silver_key: str) -> tuple[list[date], list[date]]:
        """Lee `processed/calendar/macro_calendar_us.json` desde R2 con fallback al maestro local."""
        try:
            raw_cal = await self.storage.get(calendar_silver_key)
            payload = json.loads(raw_cal.decode("utf-8"))
            fomc = sorted(_to_date(d) for d in payload.get("fomc_scheduled_dates", []))
            nfp = sorted(_to_date(d) for d in payload.get("nfp_release_dates", []))
            if fomc and nfp:
                return fomc, nfp
        except Exception as exc:
            logger.warning(
                f"Calendario Silver [{calendar_silver_key}] no disponible en R2 ({exc}); "
                f"usando maestro local [{DEFAULT_MACRO_CALENDAR_PATH}]."
            )
        return _cargar_fechas_fomc_programadas(), _cargar_fechas_nfp_programadas()

    async def ejecutar(
        self,
        stocks_silver_key: str = DEFAULT_SILVER_STOCKS_S3_KEY,
        macro_silver_key: str = DEFAULT_SILVER_MACRO_S3_KEY,
        sec_8k_silver_key: str = DEFAULT_SILVER_SEC_8K_S3_KEY,
        sec_10k_10q_silver_key: str = DEFAULT_SILVER_SEC_10K_10Q_S3_KEY,
        articulos_silver_key: str = DEFAULT_SILVER_ARTICULOS_S3_KEY,
        alfred_silver_key: str = DEFAULT_SILVER_ALFRED_S3_KEY,
        calendar_silver_key: str = DEFAULT_SILVER_CALENDAR_S3_KEY,
        gold_s3_key: str = DEFAULT_GOLD_S3_KEY,
        gold_local_path: Path | None = DEFAULT_GOLD_LOCAL_PATH,
        start_year: int = DEFAULT_START_YEAR,
        end_year: int = DEFAULT_END_YEAR,
        cutoff_time: str = DEFAULT_CUTOFF_TIME,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Ejecuta el pipeline Gold completo leyendo estrictamente desde Capa Silver (`processed/`) en R2."""
        logger.info("Leyendo las 6 tablas Silver + calendario Silver desde R2 (`processed/`)...")
        raw_stocks = await self.storage.get(stocks_silver_key)
        raw_macro = await self.storage.get(macro_silver_key)
        raw_sec_8k = await self.storage.get(sec_8k_silver_key)
        raw_sec_10k = await self.storage.get(sec_10k_10q_silver_key)
        raw_articulos = await self.storage.get(articulos_silver_key)
        fomc_dates, nfp_dates = await self._cargar_calendario_silver(calendar_silver_key)
        try:
            raw_alfred = await self.storage.get(alfred_silver_key)
            alfred_rows = self.compactor.decompact(raw_alfred)
        except Exception:
            logger.warning(
                f"No se encontró [{alfred_silver_key}] en R2; `cpi_core_accel_z_t0` y `unemp_sahm_proxy` quedarán en NaN."
            )
            alfred_rows = []

        stocks_rows = self.compactor.decompact(raw_stocks)
        macro_rows = self.compactor.decompact(raw_macro)
        sec_8k_rows = self.compactor.decompact(raw_sec_8k)
        sec_10k_rows = self.compactor.decompact(raw_sec_10k)
        articulos_rows = self.compactor.decompact(raw_articulos)

        logger.info(
            f"Fuentes Silver cargadas | stocks={len(stocks_rows):,} | macro={len(macro_rows):,} | "
            f"sec_8k={len(sec_8k_rows):,} | sec_10k_10q={len(sec_10k_rows):,} | "
            f"articulos={len(articulos_rows):,} | alfred={len(alfred_rows):,}"
        )

        gold_rows = ensamblar_gold(
            stocks_rows=stocks_rows,
            macro_rows=macro_rows,
            sec_8k_rows=sec_8k_rows,
            sec_10k_10q_rows=sec_10k_rows,
            articulos_rows=articulos_rows,
            alfred_rows=alfred_rows,
            fomc_dates=fomc_dates,
            nfp_dates=nfp_dates,
            start_year=start_year,
            end_year=end_year,
            cutoff_time=cutoff_time,
        )

        summary: dict[str, Any] = {
            "dataset": "gold_market_sentiment",
            "rows": len(gold_rows),
            "columns": len(GOLD_COLUMNS),
            "features": len(GOLD_FEATURE_COLUMNS),
            "cutoff_time": cutoff_time,
            "s3_key": gold_s3_key,
            "local_path": str(gold_local_path) if gold_local_path else None,
            "dry_run": dry_run,
        }

        if dry_run:
            logger.info(f"[gold] DRY-RUN: {len(gold_rows):,} filas × {len(GOLD_COLUMNS)} columnas validadas.")
            return summary

        parquet_bytes = self.compactor.compact(gold_rows)
        summary["bytes"] = len(parquet_bytes)

        if gold_local_path is not None:
            gold_local_path.parent.mkdir(parents=True, exist_ok=True)
            gold_local_path.write_bytes(parquet_bytes)
            logger.info(f"[gold] Copia local guardada en [{gold_local_path}] ({len(parquet_bytes):,} bytes).")

        await self.storage.save(gold_s3_key, parquet_bytes)
        logger.info(f"[gold] Subido a R2 [{gold_s3_key}] ({len(gold_rows):,} filas, {len(parquet_bytes):,} bytes).")
        return summary


async def run_gold_pipeline(
    stocks_silver_key: str = DEFAULT_SILVER_STOCKS_S3_KEY,
    macro_silver_key: str = DEFAULT_SILVER_MACRO_S3_KEY,
    alfred_silver_key: str = DEFAULT_SILVER_ALFRED_S3_KEY,
    sec_8k_silver_key: str = DEFAULT_SILVER_SEC_8K_S3_KEY,
    sec_10k_10q_silver_key: str = DEFAULT_SILVER_SEC_10K_10Q_S3_KEY,
    articulos_silver_key: str = DEFAULT_SILVER_ARTICULOS_S3_KEY,
    gold_s3_key: str = DEFAULT_GOLD_S3_KEY,
    cutoff_time: str = DEFAULT_CUTOFF_TIME,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    save_local: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Punto de entrada asíncrono para ejecutar la ETL Gold."""
    etl = GoldETL()
    local_path = (
        (
            DEFAULT_GOLD_LOCAL_PATH
            if gold_s3_key == DEFAULT_GOLD_S3_KEY
            else Path("data") / Path(gold_s3_key).name
        )
        if save_local
        else None
    )
    try:
        return await etl.ejecutar(
            stocks_silver_key=stocks_silver_key,
            macro_silver_key=macro_silver_key,
            alfred_silver_key=alfred_silver_key,
            sec_8k_silver_key=sec_8k_silver_key,
            sec_10k_10q_silver_key=sec_10k_10q_silver_key,
            articulos_silver_key=articulos_silver_key,
            gold_s3_key=gold_s3_key,
            cutoff_time=cutoff_time,
            start_year=start_year,
            end_year=end_year,
            gold_local_path=local_path,
            dry_run=dry_run,
        )
    finally:
        await etl.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ETL Gold: unifica las 5 fuentes Silver en gold/market_sentiment_2010_2023.parquet."
    )
    parser.add_argument("--stocks-silver-key", default=DEFAULT_SILVER_STOCKS_S3_KEY, help="Clave R2 Silver de stocks.")
    parser.add_argument("--macro-silver-key", default=DEFAULT_SILVER_MACRO_S3_KEY, help="Clave R2 Silver de macro.")
    parser.add_argument("--alfred-silver-key", default=DEFAULT_SILVER_ALFRED_S3_KEY, help="Clave R2 Silver de ALFRED.")
    parser.add_argument("--sec-8k-silver-key", default=DEFAULT_SILVER_SEC_8K_S3_KEY, help="Clave R2 Silver de SEC 8-K.")
    parser.add_argument(
        "--sec-10k-10q-silver-key",
        default=DEFAULT_SILVER_SEC_10K_10Q_S3_KEY,
        help="Clave R2 Silver de SEC 10-K/10-Q.",
    )
    parser.add_argument(
        "--articulos-silver-key",
        default=DEFAULT_SILVER_ARTICULOS_S3_KEY,
        help="Clave R2 Silver de noticias/artículos.",
    )
    parser.add_argument("--gold-s3-key", default=DEFAULT_GOLD_S3_KEY, help="Clave R2 destino de Capa Gold.")
    parser.add_argument("--cutoff-time", default=DEFAULT_CUTOFF_TIME, help="Hora de corte pre-apertura ET (HH:MM).")
    parser.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR, help="Año inicio Gold (inclusive).")
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR, help="Año fin Gold (inclusive).")
    parser.add_argument("--dry-run", action="store_true", help="Valida el ensamblado sin persistir en disco ni R2.")
    parser.add_argument("--no-local", action="store_true", help="No guarda copia local en `data/`.")
    return parser.parse_args()


def main() -> None:
    """CLI principal de la ETL Gold."""
    args = _parse_args()
    res = asyncio.run(
        run_gold_pipeline(
            stocks_silver_key=args.stocks_silver_key,
            macro_silver_key=args.macro_silver_key,
            alfred_silver_key=args.alfred_silver_key,
            sec_8k_silver_key=args.sec_8k_silver_key,
            sec_10k_10q_silver_key=args.sec_10k_10q_silver_key,
            articulos_silver_key=args.articulos_silver_key,
            gold_s3_key=args.gold_s3_key,
            cutoff_time=args.cutoff_time,
            start_year=args.start_year,
            end_year=args.end_year,
            save_local=not args.no_local,
            dry_run=args.dry_run,
        )
    )
    logger.info(f"ETL Gold completada: {res}")


if __name__ == "__main__":
    main()
