"""Tests unitarios para el ETL Silver atómico de mercado (stocks + macro)."""

from datetime import date
import math
from pathlib import Path
from typing import Any

import pytest

from infrastructure.compaction.parquet import ParquetCompactor
from infrastructure.storage.base import BaseStorageRepository
from mercado.alfred_extractor import DEFAULT_ALFRED_S3_KEY
from mercado.etl_bronze import DEFAULT_MACRO_S3_KEY, DEFAULT_STOCKS_S3_KEY
from mercado.etl_silver import (
    DEFAULT_SILVER_ALFRED_S3_KEY,
    DEFAULT_SILVER_CALENDAR_S3_KEY,
    DEFAULT_SILVER_MACRO_S3_KEY,
    DEFAULT_SILVER_STOCKS_S3_KEY,
    SILVER_ALFRED_COLUMNS,
    SILVER_MACRO_COLUMNS,
    SILVER_STOCKS_COLUMNS,
    MercadoSilverETL,
    transformar_alfred_silver,
    transformar_macro_silver,
    transformar_stocks_silver,
)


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


def _sample_stocks_bronze() -> list[dict[str, Any]]:
    """3 sesiones (incluido viernes fin de trimestre y día ex-dividendo en JPM) para 2 bancos."""
    return [
        # Sesión 1: jueves 2023-12-28
        {
            "session_date": date(2023, 12, 28),
            "ticker": "JPM",
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 100.0,
            "adj_close": 90.0,  # factor = 0.90
            "volume": 10_000_000,
        },
        {
            "session_date": date(2023, 12, 28),
            "ticker": "BAC",
            "open": 30.0,
            "high": 31.0,
            "low": 29.5,
            "close": 30.5,
            "adj_close": 30.5,  # factor = 1.0
            "volume": 40_000_000,
        },
        # Sesión 2: viernes 2023-12-29 (fin de mes y Q4; JPM reparte 1$ dividendo: abre a 99$, adj_close sigue en 90$)
        {
            "session_date": date(2023, 12, 29),
            "ticker": "JPM",
            "open": 99.0,
            "high": 100.0,
            "low": 98.0,
            "close": 99.0,
            "adj_close": 90.0,  # factor = 90/99 = 0.90909... (+1.01% -> is_ex_dividend=True!)
            "volume": 12_000_000,
        },
        {
            "session_date": date(2023, 12, 29),
            "ticker": "BAC",
            "open": 30.5,
            "high": 32.0,
            "low": 30.0,
            "close": 32.0,
            "adj_close": 32.0,
            "volume": 45_000_000,
        },
    ]


def _sample_macro_bronze() -> list[dict[str, Any]]:
    """Macro (4 índices + 4 ETFs) para 2 sesiones; ^TNX/^IRX omitidos el día 2 y HYG ex-dividendo."""
    return [
        {"session_date": date(2023, 12, 28), "ticker": "^VIX", "open": 12.0, "high": 13.0, "low": 11.5, "close": 12.5, "adj_close": 12.5, "volume": 0},
        {"session_date": date(2023, 12, 28), "ticker": "^GSPC", "open": 4700.0, "high": 4750.0, "low": 4690.0, "close": 4740.0, "adj_close": 4740.0, "volume": 1000},
        {"session_date": date(2023, 12, 28), "ticker": "^TNX", "open": 3.8, "high": 3.9, "low": 3.7, "close": 3.85, "adj_close": 3.85, "volume": 0},
        {"session_date": date(2023, 12, 28), "ticker": "^IRX", "open": 5.2, "high": 5.3, "low": 5.1, "close": 5.20, "adj_close": 5.20, "volume": 0},
        {"session_date": date(2023, 12, 28), "ticker": "HYG", "open": 75.0, "high": 75.5, "low": 74.8, "close": 75.0, "adj_close": 70.0, "volume": 5000},
        {"session_date": date(2023, 12, 28), "ticker": "LQD", "open": 110.0, "high": 110.5, "low": 109.5, "close": 110.0, "adj_close": 105.0, "volume": 4000},
        {"session_date": date(2023, 12, 28), "ticker": "KRE", "open": 50.0, "high": 51.0, "low": 49.5, "close": 50.5, "adj_close": 49.0, "volume": 3000},
        {"session_date": date(2023, 12, 28), "ticker": "TLT", "open": 98.0, "high": 99.0, "low": 97.5, "close": 98.5, "adj_close": 95.0, "volume": 6000},
        # 2023-12-29: ^TNX/^IRX omitidos (festivo bonos); HYG cae 1$ en close por dividendo pero adj_close intacto
        {"session_date": date(2023, 12, 29), "ticker": "^VIX", "open": 12.5, "high": 13.2, "low": 12.2, "close": 13.0, "adj_close": 13.0, "volume": 0},
        {"session_date": date(2023, 12, 29), "ticker": "^GSPC", "open": 4740.0, "high": 4780.0, "low": 4730.0, "close": 4770.0, "adj_close": 4770.0, "volume": 1100},
        {"session_date": date(2023, 12, 29), "ticker": "HYG", "open": 74.0, "high": 74.2, "low": 73.8, "close": 74.0, "adj_close": 70.0, "volume": 5200},
        {"session_date": date(2023, 12, 29), "ticker": "LQD", "open": 110.0, "high": 111.5, "low": 110.0, "close": 111.0, "adj_close": 106.0, "volume": 4100},
        {"session_date": date(2023, 12, 29), "ticker": "KRE", "open": 50.5, "high": 51.5, "low": 50.0, "close": 51.5, "adj_close": 50.0, "volume": 3100},
        {"session_date": date(2023, 12, 29), "ticker": "TLT", "open": 98.5, "high": 99.5, "low": 98.0, "close": 99.5, "adj_close": 96.0, "volume": 6100},
    ]


def test_transformar_stocks_silver_ajuste_dividendo_y_calendario():
    """Verifica que el ajuste por dividendo elimina la caída falsa ex-div y el calendario es exacto."""
    silver = transformar_stocks_silver(_sample_stocks_bronze())

    assert len(silver) == 4
    assert tuple(silver[0].keys()) == SILVER_STOCKS_COLUMNS

    # Orden estricto (session_date, ticker)
    claves = [(r["session_date"], r["ticker"]) for r in silver]
    assert claves == [
        (date(2023, 12, 28), "BAC"),
        (date(2023, 12, 28), "JPM"),
        (date(2023, 12, 29), "BAC"),
        (date(2023, 12, 29), "JPM"),
    ]

    # Día 1: retornos inter-día son None; CLV de BAC es exacto
    bac_d1 = silver[0]
    assert bac_d1["log_ret_1d"] is None
    assert bac_d1["overnight_gap"] is None
    assert bac_d1["days_since_prev_session"] is None
    assert bac_d1["is_month_end"] is False
    assert bac_d1["is_quarter_end"] is False
    assert bac_d1["day_of_week"] == 3  # jueves

    # Día 2 JPM (ex-dividendo de 1$): gap ajustado debe ser 0.0 (sin caída falsa!)
    jpm_d2 = silver[3]
    assert jpm_d2["is_ex_dividend"] is True
    assert math.isclose(jpm_d2["overnight_gap"], 0.0, abs_tol=1e-9)
    assert math.isclose(jpm_d2["log_ret_1d"], 0.0, abs_tol=1e-9)
    assert jpm_d2["days_since_prev_session"] == 1
    assert jpm_d2["day_of_week"] == 4  # viernes
    assert jpm_d2["is_month_end"] is True
    assert jpm_d2["is_quarter_end"] is True

    # Día 2 BAC: cerró en el máximo -> CLV == 1.0
    bac_d2 = silver[2]
    assert bac_d2["is_ex_dividend"] is False
    assert math.isclose(bac_d2["clv"], 1.0, abs_tol=1e-9)


def test_transformar_stocks_silver_rechaza_datos_corruptos():
    """Schema Enforcement debe rechazar high < low o volumen <= 0."""
    bad_ohlc = _sample_stocks_bronze()
    bad_ohlc[0]["high"] = 90.0  # menor que low=99.0
    with pytest.raises(ValueError, match="high < low"):
        transformar_stocks_silver(bad_ohlc)

    bad_vol = _sample_stocks_bronze()
    bad_vol[0]["volume"] = 0
    with pytest.raises(ValueError, match="Volumen <= 0"):
        transformar_stocks_silver(bad_vol)


def test_transformar_macro_silver_ffill_etfs_y_calendario():
    """Verifica alineación NYSE, ffill causal, adj_close en ETFs (sin caída ex-div) y flags CPI/FOMC."""
    nyse_dates = [date(2023, 12, 28), date(2023, 12, 29)]
    cal_mock = {
        "cpi_release_dates": ["2023-12-28"],
        "fomc_scheduled_dates": ["2023-12-28"],
    }
    macro_silver = transformar_macro_silver(
        _sample_macro_bronze(),
        nyse_dates=nyse_dates,
        macro_calendar=cal_mock,
    )

    assert len(macro_silver) == 2
    assert tuple(macro_silver[0].keys()) == SILVER_MACRO_COLUMNS

    d1, d2 = macro_silver
    assert d1["session_date"] == date(2023, 12, 28)
    assert math.isclose(d1["term_spread_10y_3m"], 3.85 - 5.20, abs_tol=1e-9)
    assert d1["spx_log_ret_1d"] is None
    assert d1["hyg_log_ret_1d"] is None
    assert d1["is_cpi_day"] is True
    assert d1["is_fomc_prev_day"] is False

    # Día 2: ^TNX y ^IRX propagados por ffill; HYG usa adj_close (0.0, sin caída falsa por dividendo)
    assert d2["session_date"] == date(2023, 12, 29)
    assert math.isclose(d2["tnx_close"], 3.85, abs_tol=1e-9)
    assert math.isclose(d2["irx_close"], 5.20, abs_tol=1e-9)
    assert math.isclose(d2["tnx_chg_1d"], 0.0, abs_tol=1e-9)
    assert math.isclose(d2["spx_log_ret_1d"], math.log(4770.0 / 4740.0), abs_tol=1e-9)
    assert math.isclose(d2["vix_log_chg_1d"], math.log(13.0 / 12.5), abs_tol=1e-9)
    assert math.isclose(d2["hyg_log_ret_1d"], 0.0, abs_tol=1e-9)
    assert math.isclose(d2["lqd_log_ret_1d"], math.log(106.0 / 105.0), abs_tol=1e-9)
    assert math.isclose(d2["kre_log_ret_1d"], math.log(50.0 / 49.0), abs_tol=1e-9)
    assert math.isclose(d2["tlt_log_ret_1d"], math.log(96.0 / 95.0), abs_tol=1e-9)
    assert d2["is_cpi_day"] is False
    assert d2["is_fomc_prev_day"] is True


def test_transformar_alfred_silver_deduplica_y_rechaza_leakage():
    """Verifica Schema Enforcement de Silver ALFRED: primera publicación y release_date >= observation_date."""
    bronze = [
        {"series_id": "UNRATE", "observation_date": date(2023, 1, 1), "release_date": date(2023, 3, 10), "value": 3.5},
        {"series_id": "UNRATE", "observation_date": date(2023, 1, 1), "release_date": date(2023, 2, 3), "value": 3.4},
        {"series_id": "CPILFENS", "observation_date": date(2023, 1, 1), "release_date": date(2023, 2, 14), "value": 302.1},
    ]
    silver = transformar_alfred_silver(bronze)
    assert len(silver) == 2
    assert tuple(silver[0].keys()) == SILVER_ALFRED_COLUMNS
    unrate = next(r for r in silver if r["series_id"] == "UNRATE")
    assert unrate["release_date"] == date(2023, 2, 3)
    assert unrate["value"] == 3.4

    with pytest.raises(ValueError, match="Incoherencia temporal"):
        transformar_alfred_silver(
            [{"series_id": "UNRATE", "observation_date": date(2023, 2, 1), "release_date": date(2023, 1, 15), "value": 3.4}]
        )


@pytest.mark.asyncio
async def test_etl_silver_end_to_end_y_dry_run(tmp_path: Path):
    """Valida el flujo completo Bronze -> Silver (stocks, macro, calendario y ALFRED)."""
    storage = _InMemoryStorage()
    compactor = ParquetCompactor()

    await storage.save(DEFAULT_STOCKS_S3_KEY, compactor.compact(_sample_stocks_bronze()))
    await storage.save(DEFAULT_MACRO_S3_KEY, compactor.compact(_sample_macro_bronze()))
    await storage.save(
        DEFAULT_ALFRED_S3_KEY,
        compactor.compact(
            [{"series_id": "UNRATE", "observation_date": date(2023, 11, 1), "release_date": date(2023, 12, 8), "value": 3.7}]
        ),
    )

    etl = MercadoSilverETL(compactor=compactor, storage=storage)
    local_stocks = tmp_path / "silver_stocks.parquet"
    local_macro = tmp_path / "silver_macro.parquet"
    local_alfred = tmp_path / "silver_alfred.parquet"

    # 1. dry_run no persiste
    res_dry = await etl.ejecutar(
        stocks_local_path=local_stocks,
        macro_local_path=local_macro,
        alfred_local_path=local_alfred,
        dry_run=True,
    )
    assert res_dry["stocks"]["dry_run"] is True
    assert not local_stocks.exists()
    assert not local_alfred.exists()
    assert DEFAULT_SILVER_STOCKS_S3_KEY not in storage.objects
    assert DEFAULT_SILVER_ALFRED_S3_KEY not in storage.objects
    assert DEFAULT_SILVER_CALENDAR_S3_KEY not in storage.objects

    # 2. Ejecución real persiste local y R2 con tipos intactos
    res = await etl.ejecutar(
        stocks_local_path=local_stocks,
        macro_local_path=local_macro,
        alfred_local_path=local_alfred,
        dry_run=False,
    )
    await etl.close()

    assert res["stocks"]["rows"] == 4
    assert res["stocks"]["columns"] == len(SILVER_STOCKS_COLUMNS)
    assert res["macro"]["rows"] == 2
    assert res["macro"]["columns"] == len(SILVER_MACRO_COLUMNS)
    assert res["alfred"]["rows"] == 1
    assert res["calendar"]["nfp_count"] >= 168
    assert local_stocks.exists() and local_macro.exists() and local_alfred.exists()
    assert DEFAULT_SILVER_STOCKS_S3_KEY in storage.objects
    assert DEFAULT_SILVER_MACRO_S3_KEY in storage.objects
    assert DEFAULT_SILVER_ALFRED_S3_KEY in storage.objects
    assert DEFAULT_SILVER_CALENDAR_S3_KEY in storage.objects
    assert storage.closed is True

    recovered_stocks = compactor.decompact(storage.objects[DEFAULT_SILVER_STOCKS_S3_KEY])
    assert type(recovered_stocks[0]["session_date"]) is date
    assert recovered_stocks[3]["is_ex_dividend"] is True
