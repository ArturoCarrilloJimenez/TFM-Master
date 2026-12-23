"""Tests unitarios para la ETL de Capa Gold (`src/gold/etl_gold.py`)."""

from datetime import date, timedelta
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from gold.etl_gold import (
    CAP_DAYS_8K_LLM,
    CAP_DAYS_10K,
    CAP_DAYS_10Q,
    CAP_DAYS_FOMC,
    CAP_DAYS_NFP,
    DEFAULT_GOLD_S3_KEY,
    DEFAULT_SILVER_ALFRED_S3_KEY,
    DEFAULT_SILVER_ARTICULOS_S3_KEY,
    DEFAULT_SILVER_MACRO_S3_KEY,
    DEFAULT_SILVER_SEC_8K_S3_KEY,
    DEFAULT_SILVER_SEC_10K_10Q_S3_KEY,
    DEFAULT_SILVER_STOCKS_S3_KEY,
    GOLD_COLUMNS,
    GOLD_FEATURE_COLUMNS,
    GOLD_NULLABLE_SENTIMENT_COLUMNS,
    GoldETL,
    _construir_cpi_core_accel_z,
    _construir_features_calendario_fomc,
    _construir_features_calendario_nfp,
    _construir_unemp_sahm_proxy,
    construir_features_macro,
    ensamblar_gold,
    mapear_eventos_a_sesion,
)
from infrastructure.compaction.parquet import ParquetCompactor
from infrastructure.storage.base import BaseStorageRepository


class _InMemoryStorage(BaseStorageRepository):
    """Repositorio S3/R2 en memoria para tests 100 % aislados."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.closed: bool = False

    async def save(self, key: str, data: bytes) -> None:
        self.objects[key] = data

    async def get(self, key: str) -> bytes:
        return self.objects[key]

    async def list_keys(self, prefix: str = "") -> list[str]:
        return [k for k in self.objects if k.startswith(prefix)]

    async def delete(self, key: str) -> None:
        self.objects.pop(key, None)

    async def close(self) -> None:
        self.closed = True


def _generar_calendario_sintetico(n_warmup_2009: int = 210, n_2010: int = 20) -> list[date]:
    """Genera fechas hábiles sintéticas (lunes-viernes) en 2009 (warm-up) y enero 2010."""
    fechas_2009: list[date] = []
    d = date(2009, 1, 2)
    while len(fechas_2009) < n_warmup_2009:
        if d.weekday() < 5:
            fechas_2009.append(d)
        d += timedelta(days=1)

    fechas_2010: list[date] = []
    d = date(2010, 1, 4)
    while len(fechas_2010) < n_2010:
        if d.weekday() < 5:
            fechas_2010.append(d)
        d += timedelta(days=1)

    return fechas_2009 + fechas_2010


def _construir_silver_sintetico(
    fechas: list[date],
    tickers: tuple[str, ...] = ("JPM", "BAC"),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construye datasets Silver sintéticos válidos de stocks y macro."""
    stocks: list[dict[str, Any]] = []
    macro: list[dict[str, Any]] = []

    for i, d in enumerate(fechas):
        prev_d = fechas[i - 1] if i > 0 else None
        gap_days = (d - prev_d).days if prev_d else None
        spx_ret = 0.002 * math.sin(i * 0.3) + 0.0005
        macro.append(
            {
                "session_date": d,
                "vix_close": 20.0 + 3.0 * math.sin(i * 0.2),
                "spx_close": 1100.0 + i * 0.5,
                "tnx_close": 3.5 + 0.01 * math.cos(i * 0.1),
                "irx_close": 0.2,
                "term_spread_10y_3m": 3.3,
                "spx_log_ret_1d": None if i == 0 else spx_ret,
                "vix_log_chg_1d": None if i == 0 else 0.01 * math.cos(i * 0.2),
                "tnx_chg_1d": None if i == 0 else 0.02 * math.sin(i * 0.1),
                "hyg_adj_close": 80.0 + i * 0.05,
                "lqd_adj_close": 100.0 + i * 0.04,
                "kre_adj_close": 25.0 + i * 0.03,
                "tlt_adj_close": 90.0 + i * 0.02,
                "hyg_log_ret_1d": None if i == 0 else 0.0015 * math.sin(i * 0.25),
                "lqd_log_ret_1d": None if i == 0 else 0.0008 * math.cos(i * 0.25),
                "kre_log_ret_1d": None if i == 0 else 0.003 * math.sin(i * 0.35),
                "tlt_log_ret_1d": None if i == 0 else -0.001 * math.sin(i * 0.15),
                "is_cpi_day": i % 15 == 0,
                "is_fomc_prev_day": i % 20 == 5,
            }
        )

        for t_idx, tk in enumerate(tickers):
            base_px = (50.0 if t_idx == 0 else 15.0) * (1.0 + 0.0008 * i + 0.02 * math.sin(i * 0.17 + t_idx))
            open_px = base_px * (1.0 + 0.001 * math.cos(i + t_idx))
            high_px = max(open_px, base_px) * 1.015
            low_px = min(open_px, base_px) * 0.985
            ret = 0.0025 * math.sin(i * 0.3 + t_idx) + 0.0003
            gap = 0.0015 * math.cos(i * 0.4 + t_idx)
            stocks.append(
                {
                    "session_date": d,
                    "ticker": tk,
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": base_px,
                    "adj_close": base_px,
                    "volume": 10_000_000 + (i % 7) * 500_000 + t_idx * 5_000_000,
                    "adj_factor": 1.0,
                    "adj_open": open_px,
                    "adj_high": high_px,
                    "adj_low": low_px,
                    "is_ex_dividend": i % 30 == 10,
                    "log_ret_1d": None if i == 0 else ret,
                    "overnight_gap": None if i == 0 else gap,
                    "intraday_ret": math.log(base_px / open_px),
                    "clv": ((base_px - low_px) - (high_px - base_px)) / (high_px - low_px + 1e-8),
                    "day_of_week": d.weekday(),
                    "days_since_prev_session": gap_days,
                    "is_month_end": False,
                    "is_quarter_end": i % 40 == 0,
                }
            )
    return stocks, macro


def test_mapear_eventos_a_sesion_reglas_temporales_y_finde():
    """Verifica mapeo causal: premarket, intraday, afterhours, fin de semana, festivo, date_only y cutoff."""
    # Viernes 2023-01-06, Lunes 2023-01-09, Martes 2023-01-10, Jueves 2023-01-12 (Miércoles festivo)
    nyse_dates = [date(2023, 1, 6), date(2023, 1, 9), date(2023, 1, 10), date(2023, 1, 12)]
    eventos = pd.DataFrame(
        [
            # 1. Premarket lunes 08:15 -> lunes overnight
            {"id": "pre", "datetime": pd.Timestamp("2023-01-09 08:15:00", tz="America/New_York"), "date": "2023-01-09", "has_exact_time": True},
            # 2. Intraday viernes 12:00 -> lunes general
            {"id": "intra_fri", "datetime": pd.Timestamp("2023-01-06 12:00:00", tz="America/New_York"), "date": "2023-01-06", "has_exact_time": True},
            # 3. Afterhours viernes 17:30 -> lunes overnight
            {"id": "ah_fri", "datetime": pd.Timestamp("2023-01-06 17:30:00", tz="America/New_York"), "date": "2023-01-06", "has_exact_time": True},
            # 4. Sábado 11:00 (aunque en Silver esté etiquetado intraday) -> lunes overnight
            {"id": "sat_noon", "datetime": pd.Timestamp("2023-01-07 11:00:00", tz="America/New_York"), "date": "2023-01-07", "has_exact_time": True},
            # 5. date_only lunes con hora ficticia 00:00 -> martes general (NUNCA lunes premarket)
            {"id": "date_only_mon", "datetime": pd.Timestamp("2023-01-09 00:00:00", tz="America/New_York"), "date": "2023-01-09", "has_exact_time": False},
            # 6. Miércoles festivo 13:00 -> jueves overnight
            {"id": "holiday", "datetime": pd.Timestamp("2023-01-11 13:00:00", tz="America/New_York"), "date": "2023-01-11", "has_exact_time": True},
            # 7. Lunes 09:15 (sirve para probar cutoff_time=09:00)
            {"id": "late_pre", "datetime": pd.Timestamp("2023-01-09 09:15:00", tz="America/New_York"), "date": "2023-01-09", "has_exact_time": True},
        ]
    )

    mapped_930 = mapear_eventos_a_sesion(eventos, nyse_dates=nyse_dates, cutoff_time="09:30").set_index("id")
    assert mapped_930.loc["pre", "effective_session"] == date(2023, 1, 9)
    assert mapped_930.loc["pre", "effective_channel"] == "overnight"

    assert mapped_930.loc["intra_fri", "effective_session"] == date(2023, 1, 9)
    assert mapped_930.loc["intra_fri", "effective_channel"] == "intraday"

    assert mapped_930.loc["ah_fri", "effective_session"] == date(2023, 1, 9)
    assert mapped_930.loc["ah_fri", "effective_channel"] == "overnight"

    assert mapped_930.loc["sat_noon", "effective_session"] == date(2023, 1, 9)
    assert mapped_930.loc["sat_noon", "effective_channel"] == "overnight"

    assert mapped_930.loc["date_only_mon", "effective_session"] == date(2023, 1, 10)
    assert mapped_930.loc["date_only_mon", "effective_channel"] == "date_only"

    assert mapped_930.loc["holiday", "effective_session"] == date(2023, 1, 12)
    assert mapped_930.loc["holiday", "effective_channel"] == "overnight"

    assert mapped_930.loc["late_pre", "effective_session"] == date(2023, 1, 9)
    assert mapped_930.loc["late_pre", "effective_channel"] == "overnight"

    # Con cutoff_time="09:00", las 09:15 pasan a la sesión siguiente (martes, canal intraday)
    mapped_900 = mapear_eventos_a_sesion(eventos, nyse_dates=nyse_dates, cutoff_time="09:00").set_index("id")
    assert mapped_900.loc["late_pre", "effective_session"] == date(2023, 1, 10)
    assert mapped_900.loc["late_pre", "effective_channel"] == "intraday"


def test_anti_leakage_mutacion_sesion_t_no_altera_features_t():
    """Mutar precios/macro en la sesión `t` solo puede alterar `target_overnight_gap`, jamás ninguna feature de `t`."""
    fechas = _generar_calendario_sintetico(n_warmup_2009=210, n_2010=15)
    stocks_base, macro_base = _construir_silver_sintetico(fechas)

    target_date = fechas[-1]
    stocks_mut = [dict(r) for r in stocks_base]
    macro_mut = [dict(r) for r in macro_base]

    for r in stocks_mut:
        if r["session_date"] == target_date and r["ticker"] == "JPM":
            r["close"] *= 2.5
            r["adj_close"] *= 2.5
            r["adj_high"] *= 2.8
            r["adj_low"] *= 0.5
            r["volume"] *= 10
            r["log_ret_1d"] = 0.25
            r["overnight_gap"] = 0.15
            r["clv"] = -1.0

    for r in macro_mut:
        if r["session_date"] == target_date:
            r["vix_close"] = 99.0
            r["spx_log_ret_1d"] = -0.10
            r["tnx_chg_1d"] = 0.90
            r["hyg_log_ret_1d"] = -0.08
            r["lqd_log_ret_1d"] = 0.05
            r["kre_log_ret_1d"] = -0.15
            r["tlt_log_ret_1d"] = 0.07

    gold_base = ensamblar_gold(stocks_base, macro_base, [], [], [])
    gold_mut = ensamblar_gold(stocks_mut, macro_mut, [], [], [])

    row_base = next(r for r in gold_base if r["session_date"] == target_date and r["ticker"] == "JPM")
    row_mut = next(r for r in gold_mut if r["session_date"] == target_date and r["ticker"] == "JPM")

    # El target sí debe haber cambiado
    assert not math.isclose(row_base["target_overnight_gap"], row_mut["target_overnight_gap"])

    # Ninguna de las 46 features de `t` puede haber cambiado
    for col in GOLD_FEATURE_COLUMNS:
        v1, v2 = row_base[col], row_mut[col]
        if v1 is None:
            assert v2 is None, f"Leakage detectado en {col}: {v1} vs {v2}"
        else:
            assert math.isclose(float(v1), float(v2), rel_tol=1e-12, abs_tol=1e-12), (
                f"Leakage detectado en {col}: {v1} vs {v2}"
            )


def test_sec_agrupacion_contadores_y_ema_articulos():
    """Verifica agrupación por accession_number, resolved_8k_items, contadores capados y decaimiento EMA."""
    fechas = _generar_calendario_sintetico(n_warmup_2009=210, n_2010=10)
    stocks, macro = _construir_silver_sintetico(fechas, tickers=("JPM",))
    fechas_2010 = [d for d in fechas if d.year == 2010]
    d0, d1, d2, d3, d4 = fechas_2010[:5]

    sec_8k = [
        # Filing A (2 anexos en d1 premarket): media del filing = (0.8 + 0.4)/2 = 0.6
        {
            "accession_number": "ACC-1",
            "ticker": "JPM",
            "funnel_stage": "llm_target",
            "linked_item": "Item 2.02",
            "resolved_8k_items": "Item 2.02, Item 9.01",
            "sentiment_score": 0.8,
            "datetime": pd.Timestamp(f"{d1} 07:30:00", tz="America/New_York"),
            "date": str(d1),
            "has_exact_time": True,
        },
        {
            "accession_number": "ACC-1",
            "ticker": "JPM",
            "funnel_stage": "llm_target_body",
            "linked_item": "Item 2.02",
            "resolved_8k_items": "Item 2.02, Item 9.01",
            "sentiment_score": 0.4,
            "datetime": pd.Timestamp(f"{d1} 07:30:00", tz="America/New_York"),
            "date": str(d1),
            "has_exact_time": True,
        },
        # Filing B (1 anexo en d1 premarket): -0.2 -> media de d1 entre 2 filings = (0.6 - 0.2)/2 = 0.2
        {
            "accession_number": "ACC-2",
            "ticker": "JPM",
            "funnel_stage": "llm_target",
            "linked_item": "Item 8.01",
            "resolved_8k_items": "Item 8.01",
            "sentiment_score": -0.2,
            "datetime": pd.Timestamp(f"{d1} 08:00:00", tz="America/New_York"),
            "date": str(d1),
            "has_exact_time": True,
        },
        # Item 5.02 en d2 -> ahora SÍ incluido en Gold (sin exclusión de ítems SEC)
        {
            "accession_number": "ACC-3",
            "ticker": "JPM",
            "funnel_stage": "llm_target",
            "linked_item": "Item 5.02",
            "resolved_8k_items": "Item 5.02",
            "sentiment_score": -0.3,
            "datetime": pd.Timestamp(f"{d2} 08:00:00", tz="America/New_York"),
            "date": str(d2),
            "has_exact_time": True,
        },
        # Filing en d3 con linked_item=Item 9.01 (neutro evaluado por LLM) y resolved_8k_items contiene 2.02
        {
            "accession_number": "ACC-4",
            "ticker": "JPM",
            "funnel_stage": "deterministic_neutral_legal_debt",
            "linked_item": "Item 9.01",
            "resolved_8k_items": "Item 2.02, Item 9.01",
            "sentiment_score": 0.0,
            "datetime": pd.Timestamp(f"{d3} 08:15:00", tz="America/New_York"),
            "date": str(d3),
            "has_exact_time": True,
        },
    ]

    sec_10k_10q = [
        {
            "ticker": "JPM",
            "form": "10-Q",
            "datetime": pd.Timestamp(f"{d2} 08:00:00", tz="America/New_York"),
            "date": str(d2),
            "has_exact_time": True,
        },
        {
            "ticker": "JPM",
            "form": "10-K",
            "datetime": pd.Timestamp(f"{d3} 08:00:00", tz="America/New_York"),
            "date": str(d3),
            "has_exact_time": True,
        },
    ]

    # 3 canales de noticias: overnight en d1, date_only en d1 (impacta d2), intraday en d1 (impacta d2)
    articulos = [
        {
            "ticker": "JPM",
            "sentiment_score": 0.8,
            "datetime": pd.Timestamp(f"{d1} 08:00:00", tz="America/New_York"),
            "date": str(d1),
            "has_exact_time": True,
        },
        {
            "ticker": "JPM",
            "sentiment_score": 0.5,
            "datetime": pd.Timestamp(f"{d1} 00:00:00", tz="America/New_York"),
            "date": str(d1),
            "has_exact_time": False,
        },
        {
            "ticker": "JPM",
            "sentiment_score": -0.4,
            "datetime": pd.Timestamp(f"{d1} 12:30:00", tz="America/New_York"),
            "date": str(d1),
            "has_exact_time": True,
        },
    ]

    gold = ensamblar_gold(stocks, macro, sec_8k, sec_10k_10q, articulos)
    by_date = {r["session_date"]: r for r in gold}

    # d0: antes del primer evento -> contadores inicializados al tope
    assert by_date[d0]["days_since_last_8k_llm"] == CAP_DAYS_8K_LLM
    assert by_date[d0]["days_since_last_10q"] == CAP_DAYS_10Q
    assert by_date[d0]["days_since_last_10k"] == CAP_DAYS_10K
    assert by_date[d0]["sec_8k_sent_t0"] is None
    assert by_date[d0]["news_rel_vol_20d"] == 0.0

    # d1: media por accession_number = 0.2, earnings=1, overnight=1, contador=0
    assert math.isclose(by_date[d1]["sec_8k_sent_t0"], 0.2, abs_tol=1e-9)
    assert by_date[d1]["sec_8k_is_earnings_today"] == 1
    assert by_date[d1]["sec_8k_has_overnight_t0"] == 1
    assert by_date[d1]["days_since_last_8k_llm"] == 0
    assert math.isclose(by_date[d1]["news_sent_overnight_t0"], 0.8, abs_tol=1e-9)
    assert by_date[d1]["news_sent_intraday_prev_t0"] is None
    assert by_date[d1]["news_sent_date_only_t0"] is None
    assert by_date[d1]["news_rel_vol_20d"] > 0.0

    # d2: Item 5.02 (-0.3) incluido en sec_8k_sent_t0; prev_1_3d hereda 0.2 de d1; 10-Q a 0
    # Y en prensa: intraday (-0.4) y date_only (+0.5) separados limpiamente
    assert math.isclose(by_date[d2]["sec_8k_sent_t0"], -0.3, abs_tol=1e-9)
    assert math.isclose(by_date[d2]["sec_8k_sent_prev_1_3d"], 0.2, abs_tol=1e-9)
    assert by_date[d2]["days_since_last_8k_llm"] == 0
    assert by_date[d2]["days_since_last_10q"] == 0
    assert by_date[d2]["news_sent_overnight_t0"] is None
    assert math.isclose(by_date[d2]["news_sent_intraday_prev_t0"], -0.4, abs_tol=1e-9)
    assert math.isclose(by_date[d2]["news_sent_date_only_t0"], 0.5, abs_tol=1e-9)

    # d3: filing neutro (0.0) incluido en sec_8k_sent_t0; earnings=1; 10-K a 0; EMA decae en d4 sin noticias
    assert math.isclose(by_date[d3]["sec_8k_sent_t0"], 0.0, abs_tol=1e-9)
    assert by_date[d3]["sec_8k_is_earnings_today"] == 1
    assert by_date[d3]["days_since_last_10k"] == 0
    assert by_date[d3]["days_since_last_10q"] == 1
    assert 0.0 < by_date[d4]["news_sent_decay_3d"] < by_date[d3]["news_sent_decay_3d"]


def test_features_calendario_fomc_cap_y_sep_window():
    """Verifica days_to_next_fomc (0..5), days_since_last_fomc (1..5), Zero Leakage en tau=0 e is_fomc_sep_window."""
    # 15 sesiones hábiles alrededor de una reunión ordinaria (enero) y una reunión SEP (marzo)
    fechas = [
        date(2023, 1, 25), date(2023, 1, 26), date(2023, 1, 27), date(2023, 1, 30), date(2023, 1, 31),
        date(2023, 2, 1),  # FOMC ordinario (mes 2 -> no SEP)
        date(2023, 2, 2), date(2023, 2, 3), date(2023, 2, 6), date(2023, 2, 7), date(2023, 2, 8),
        date(2023, 3, 20), date(2023, 3, 21),
        date(2023, 3, 22),  # FOMC SEP / Dot Plot (mes 3 -> SEP)
        date(2023, 3, 23), date(2023, 3, 24), date(2023, 3, 27), date(2023, 3, 28),
    ]
    fomc_dates = [date(2023, 2, 1), date(2023, 3, 22)]
    df_cal = _construir_features_calendario_fomc(fechas, fomc_dates=fomc_dates, cap_days=CAP_DAYS_FOMC)
    by_d = {d: df_cal.iloc[i].to_dict() for i, d in enumerate(fechas)}

    # Pre-FOMC ordinario: cap=5 en tau=-5, luego 4, 3, 2, 1, 0
    assert by_d[date(2023, 1, 25)]["days_to_next_fomc"] == 5
    assert by_d[date(2023, 1, 31)]["days_to_next_fomc"] == 1

    # Día FOMC ordinario (tau=0 a 09:30 ET): aún NO ha ocurrido el anuncio -> days_since_last_fomc=5
    assert by_d[date(2023, 2, 1)] == {"days_to_next_fomc": 0, "days_since_last_fomc": 5, "is_fomc_sep_window": 0}
    # Post-FOMC ordinario: tau=+1..+5, pero is_fomc_sep_window siempre 0
    assert by_d[date(2023, 2, 2)]["days_since_last_fomc"] == 1
    assert by_d[date(2023, 2, 2)]["is_fomc_sep_window"] == 0
    assert by_d[date(2023, 2, 6)]["days_since_last_fomc"] == 3
    assert by_d[date(2023, 2, 8)]["days_since_last_fomc"] == 5

    # FOMC con SEP / Dot Plot (marzo): is_fomc_sep_window=1 solo en tau in [0, +3]
    assert by_d[date(2023, 3, 21)]["is_fomc_sep_window"] == 0
    assert by_d[date(2023, 3, 22)] == {"days_to_next_fomc": 0, "days_since_last_fomc": 5, "is_fomc_sep_window": 1}
    assert by_d[date(2023, 3, 23)]["is_fomc_sep_window"] == 1  # tau=+1
    assert by_d[date(2023, 3, 24)]["is_fomc_sep_window"] == 1  # tau=+2
    assert by_d[date(2023, 3, 27)]["is_fomc_sep_window"] == 1  # tau=+3
    assert by_d[date(2023, 3, 28)]["is_fomc_sep_window"] == 0  # tau=+4 ya normalizado


def test_cpi_core_accel_z_t0_causal_y_nan_fuera_de_anuncio():
    """Verifica que `cpi_core_accel_z_t0` solo toma valor en el día del anuncio y es estrictamente causal."""
    # Construir 24 meses sintéticos de CPILFENS (2008-2009) + 2 meses de 2010
    alfred_rows: list[dict[str, Any]] = []
    val = 210.0
    for m_idx in range(26):
        yr = 2008 + (m_idx // 12)
        mo = (m_idx % 12) + 1
        obs_d = date(yr, mo, 1)
        rel_yr = yr + (1 if mo == 12 else 0)
        rel_mo = 1 if mo == 12 else mo + 1
        rel_d = date(rel_yr, rel_mo, 15)
        # Aceleración notable en el último mes (m_idx == 25 -> publicado 2010-03-15)
        step = 1.5 if m_idx == 25 else (0.2 + 0.05 * (m_idx % 3))
        val += step
        alfred_rows.append(
            {
                "series_id": "CPILFENS",
                "observation_date": obs_d,
                "release_date": rel_d,
                "value": val,
            }
        )

    session_dates = [date(2010, 3, 12), date(2010, 3, 15), date(2010, 3, 16)]
    serie = _construir_cpi_core_accel_z(session_dates, alfred_rows=alfred_rows)

    assert pd.isna(serie.iloc[0])  # Día previo sin IPC -> NaN
    assert not pd.isna(serie.iloc[1]) and serie.iloc[1] > 1.0  # Día de aceleración -> z-score positivo alto
    assert pd.isna(serie.iloc[2])  # Día posterior sin IPC -> NaN

    # Casos borde: alfred vacío o sin serie CPILFENS -> todo NaN
    assert _construir_cpi_core_accel_z(session_dates, alfred_rows=None).isna().all()
    assert _construir_cpi_core_accel_z(session_dates, alfred_rows=[{"series_id": "OTHER"}]).isna().all()

    # Caso borde FOMC: fechas sin FOMC posterior en la lista (fallback cap=5)
    df_no_future = _construir_features_calendario_fomc(
        [date(2025, 1, 2), date(2025, 1, 3)],
        fomc_dates=[date(2024, 12, 18), date(2025, 1, 29)],
        cap_days=CAP_DAYS_FOMC,
    )
    assert df_no_future["days_to_next_fomc"].tolist() == [5, 5]
    assert df_no_future["days_since_last_fomc"].tolist() == [5, 5]


def test_features_calendario_nfp_y_unemp_sahm_proxy_causal():
    """Verifica contadores acotados NFP (0..5 y 1..5) y Regla de Sahm causal respetando cutoff_time."""
    fechas = [
        date(2023, 2, 27), date(2023, 2, 28), date(2023, 3, 1), date(2023, 3, 2),
        date(2023, 3, 3),  # Día previo? No: NFP real fue 2023-03-10
        date(2023, 3, 6), date(2023, 3, 7), date(2023, 3, 8), date(2023, 3, 9),
        date(2023, 3, 10),  # NFP marzo 2023 (08:30 ET)
        date(2023, 3, 13), date(2023, 3, 14), date(2023, 3, 15),
    ]
    df_nfp = _construir_features_calendario_nfp(fechas, nfp_dates=[date(2023, 3, 10)], cap_days=CAP_DAYS_NFP)
    by_d = {d: df_nfp.iloc[i].to_dict() for i, d in enumerate(fechas)}

    assert by_d[date(2023, 3, 9)] == {"days_to_next_nfp": 1, "days_since_last_nfp": 5}
    assert by_d[date(2023, 3, 10)] == {"days_to_next_nfp": 0, "days_since_last_nfp": 5}
    assert by_d[date(2023, 3, 13)] == {"days_to_next_nfp": 5, "days_since_last_nfp": 1}
    assert by_d[date(2023, 3, 15)] == {"days_to_next_nfp": 5, "days_since_last_nfp": 3}

    # 15 meses de UNRATE: 14 meses estables en 3.5 %, último mes salta a 4.4 % (publicado 2023-03-10)
    # ma3 anterior = 3.5 -> sahm = 0.0; ma3 nuevo = (3.5+3.5+4.4)/3 = 3.8 -> sahm = 0.3
    alfred_unrate: list[dict[str, Any]] = []
    for m_idx in range(15):
        yr = 2021 + ((11 + m_idx) // 12)
        mo = ((11 + m_idx) % 12) + 1
        obs_d = date(yr, mo, 1)
        rel_yr = yr + (1 if mo == 12 else 0)
        rel_mo = 1 if mo == 12 else mo + 1
        rel_d = date(rel_yr, rel_mo, 10 if m_idx == 14 else 5)
        alfred_unrate.append(
            {
                "series_id": "UNRATE",
                "observation_date": obs_d,
                "release_date": rel_d,
                "value": 4.4 if m_idx == 14 else 3.5,
            }
        )

    s_dates = [date(2023, 3, 9), date(2023, 3, 10), date(2023, 3, 13)]
    # Con cutoff 09:30 (>= 08:30 ET), el salto publicado el 2023-03-10 ya es visible el 2023-03-10
    sahm_930 = _construir_unemp_sahm_proxy(s_dates, alfred_rows=alfred_unrate, cutoff_time="09:30")
    assert math.isclose(sahm_930.iloc[0], 0.0, abs_tol=1e-9)
    assert math.isclose(sahm_930.iloc[1], 0.3, abs_tol=1e-9)
    assert math.isclose(sahm_930.iloc[2], 0.3, abs_tol=1e-9)

    # Con cutoff 08:00 (< 08:30 ET), el 2023-03-10 aún rige el mes previo (0.0) y salta en 2023-03-13
    sahm_800 = _construir_unemp_sahm_proxy(s_dates, alfred_rows=alfred_unrate, cutoff_time="08:00")
    assert math.isclose(sahm_800.iloc[1], 0.0, abs_tol=1e-9)
    assert math.isclose(sahm_800.iloc[2], 0.3, abs_tol=1e-9)


def test_macro_desactualizado_lanza_error_claro():
    """Falla explícitamente si Silver Macro no incluye los ETFs y el calendario del PR #49."""
    macro_viejo = [{"session_date": date(2023, 1, 3), "vix_close": 20.0, "spx_log_ret_1d": 0.01, "tnx_chg_1d": 0.0}]
    with pytest.raises(ValueError, match="Silver Macro desactualizado"):
        construir_features_macro(macro_viejo)


@pytest.mark.asyncio
async def test_gold_etl_end_to_end_en_memoria(tmp_path: Path):
    """Verifica el flujo completo de GoldETL con almacenamiento en memoria y ParquetCompactor."""
    fechas = _generar_calendario_sintetico(n_warmup_2009=210, n_2010=10)
    stocks, macro = _construir_silver_sintetico(fechas, tickers=("JPM", "BAC"))
    d_ev = next(d for d in fechas if d.year == 2010)
    sec_8k = [
        {
            "accession_number": "ACC-E2E",
            "ticker": "JPM",
            "funnel_stage": "llm_target",
            "linked_item": "Item 2.02",
            "resolved_8k_items": "Item 2.02",
            "sentiment_score": 0.5,
            "datetime": pd.Timestamp(f"{d_ev} 08:00:00", tz="America/New_York"),
            "date": str(d_ev),
            "has_exact_time": True,
        }
    ]
    sec_10k_10q = [
        {
            "ticker": "JPM",
            "form": "10-Q",
            "datetime": pd.Timestamp(f"{d_ev} 08:00:00", tz="America/New_York"),
            "date": str(d_ev),
            "has_exact_time": True,
        }
    ]
    articulos = [
        {
            "ticker": "BAC",
            "sentiment_score": -0.4,
            "datetime": pd.Timestamp(f"{d_ev} 08:30:00", tz="America/New_York"),
            "date": str(d_ev),
            "has_exact_time": True,
        }
    ]

    storage = _InMemoryStorage()
    compactor = ParquetCompactor()
    await storage.save(DEFAULT_SILVER_STOCKS_S3_KEY, compactor.compact(stocks))
    await storage.save(DEFAULT_SILVER_MACRO_S3_KEY, compactor.compact(macro))
    await storage.save(DEFAULT_SILVER_SEC_8K_S3_KEY, compactor.compact(sec_8k))
    await storage.save(DEFAULT_SILVER_SEC_10K_10Q_S3_KEY, compactor.compact(sec_10k_10q))
    await storage.save(DEFAULT_SILVER_ARTICULOS_S3_KEY, compactor.compact(articulos))
    await storage.save(
        DEFAULT_SILVER_ALFRED_S3_KEY,
        compactor.compact(
            [
                {"series_id": "CPILFENS", "observation_date": date(2008, 1, 1), "release_date": date(2008, 2, 20), "value": 210.0},
                {"series_id": "UNRATE", "observation_date": date(2008, 1, 1), "release_date": date(2008, 2, 1), "value": 5.0},
            ]
        ),
    )

    local_out = tmp_path / "gold_test.parquet"
    etl = GoldETL(storage=storage, compactor=compactor)
    summary = await etl.ejecutar(gold_local_path=local_out)
    await etl.close()

    assert storage.closed is True
    assert summary["rows"] == 20  # 10 sesiones de 2010 × 2 bancos
    assert summary["columns"] == len(GOLD_COLUMNS) == 55
    assert summary["features"] == len(GOLD_FEATURE_COLUMNS) == 52
    assert DEFAULT_GOLD_S3_KEY in storage.objects
    assert local_out.exists()

    rows = compactor.decompact(storage.objects[DEFAULT_GOLD_S3_KEY])
    assert len(rows) == 20
    assert tuple(rows[0].keys()) == GOLD_COLUMNS

    non_nullable = [c for c in GOLD_COLUMNS if c not in GOLD_NULLABLE_SENTIMENT_COLUMNS]
    for r in rows:
        for c in non_nullable:
            assert r[c] is not None, f"Valor nulo inesperado en {c}"
