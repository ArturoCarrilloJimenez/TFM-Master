"""Tests unitarios para el ETL Silver atómico de mercado (stocks + macro)."""

from datetime import date
import math
from pathlib import Path
from typing import Any

import pytest

from infrastructure.compaction.parquet import ParquetCompactor
from infrastructure.storage.base import BaseStorageRepository
from mercado.etl_bronze import DEFAULT_MACRO_S3_KEY, DEFAULT_STOCKS_S3_KEY
from mercado.etl_silver import (
    DEFAULT_SILVER_MACRO_S3_KEY,
    DEFAULT_SILVER_STOCKS_S3_KEY,
    SILVER_MACRO_COLUMNS,
    SILVER_STOCKS_COLUMNS,
    MercadoSilverETL,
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
    """Macro para las 2 sesiones, omitiendo ^TNX y ^IRX el 2023-12-29 para probar ffill causal."""
    return [
        {"session_date": date(2023, 12, 28), "ticker": "^VIX", "open": 12.0, "high": 13.0, "low": 11.5, "close": 12.5, "adj_close": 12.5, "volume": 0},
        {"session_date": date(2023, 12, 28), "ticker": "^GSPC", "open": 4700.0, "high": 4750.0, "low": 4690.0, "close": 4740.0, "adj_close": 4740.0, "volume": 1000},
        {"session_date": date(2023, 12, 28), "ticker": "^TNX", "open": 3.8, "high": 3.9, "low": 3.7, "close": 3.85, "adj_close": 3.85, "volume": 0},
        {"session_date": date(2023, 12, 28), "ticker": "^IRX", "open": 5.2, "high": 5.3, "low": 5.1, "close": 5.20, "adj_close": 5.20, "volume": 0},
        # 2023-12-29: solo cotizan ^VIX y ^GSPC (simulando festivo de bonos en ^TNX/^IRX)
        {"session_date": date(2023, 12, 29), "ticker": "^VIX", "open": 12.5, "high": 13.2, "low": 12.2, "close": 13.0, "adj_close": 13.0, "volume": 0},
        {"session_date": date(2023, 12, 29), "ticker": "^GSPC", "open": 4740.0, "high": 4780.0, "low": 4730.0, "close": 4770.0, "adj_close": 4770.0, "volume": 1100},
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


def test_transformar_macro_silver_ffill_y_curva():
    """Verifica alineación al calendario NYSE, ffill causal en bonos y cálculo de term_spread_10y_3m."""
    nyse_dates = [date(2023, 12, 28), date(2023, 12, 29)]
    macro_silver = transformar_macro_silver(_sample_macro_bronze(), nyse_dates=nyse_dates)

    assert len(macro_silver) == 2
    assert tuple(macro_silver[0].keys()) == SILVER_MACRO_COLUMNS

    d1, d2 = macro_silver
    assert d1["session_date"] == date(2023, 12, 28)
    assert math.isclose(d1["term_spread_10y_3m"], 3.85 - 5.20, abs_tol=1e-9)
    assert d1["spx_log_ret_1d"] is None

    # Día 2: ^TNX y ^IRX propagados por ffill desde el día 1 (tnx_chg_1d == 0.0)
    assert d2["session_date"] == date(2023, 12, 29)
    assert math.isclose(d2["tnx_close"], 3.85, abs_tol=1e-9)
    assert math.isclose(d2["irx_close"], 5.20, abs_tol=1e-9)
    assert math.isclose(d2["tnx_chg_1d"], 0.0, abs_tol=1e-9)
    assert math.isclose(d2["spx_log_ret_1d"], math.log(4770.0 / 4740.0), abs_tol=1e-9)
    assert math.isclose(d2["vix_log_chg_1d"], math.log(13.0 / 12.5), abs_tol=1e-9)


@pytest.mark.asyncio
async def test_etl_silver_end_to_end_y_dry_run(tmp_path: Path):
    """Valida el flujo completo Bronze -> Silver (compactación ZSTD, R2 y dry_run)."""
    storage = _InMemoryStorage()
    compactor = ParquetCompactor()

    await storage.save(DEFAULT_STOCKS_S3_KEY, compactor.compact(_sample_stocks_bronze()))
    await storage.save(DEFAULT_MACRO_S3_KEY, compactor.compact(_sample_macro_bronze()))

    etl = MercadoSilverETL(compactor=compactor, storage=storage)
    local_stocks = tmp_path / "silver_stocks.parquet"
    local_macro = tmp_path / "silver_macro.parquet"

    # 1. dry_run no persiste
    res_dry = await etl.ejecutar(stocks_local_path=local_stocks, macro_local_path=local_macro, dry_run=True)
    assert res_dry["stocks"]["dry_run"] is True
    assert not local_stocks.exists()
    assert DEFAULT_SILVER_STOCKS_S3_KEY not in storage.objects

    # 2. Ejecución real persiste local y R2 con tipos intactos
    res = await etl.ejecutar(stocks_local_path=local_stocks, macro_local_path=local_macro, dry_run=False)
    await etl.close()

    assert res["stocks"]["rows"] == 4
    assert res["stocks"]["columns"] == len(SILVER_STOCKS_COLUMNS)
    assert res["macro"]["rows"] == 2
    assert res["macro"]["columns"] == len(SILVER_MACRO_COLUMNS)
    assert local_stocks.exists() and local_macro.exists()
    assert DEFAULT_SILVER_STOCKS_S3_KEY in storage.objects
    assert DEFAULT_SILVER_MACRO_S3_KEY in storage.objects
    assert storage.closed is True

    recovered_stocks = compactor.decompact(storage.objects[DEFAULT_SILVER_STOCKS_S3_KEY])
    assert type(recovered_stocks[0]["session_date"]) is date
    assert recovered_stocks[3]["is_ex_dividend"] is True
