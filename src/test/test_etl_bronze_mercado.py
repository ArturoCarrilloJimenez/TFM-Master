"""Tests unitarios para el orquestador ETL Bronze de mercado (bancos y macro)."""

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from infrastructure.compaction.parquet import ParquetCompactor
from infrastructure.storage.base import BaseStorageRepository
from mercado.etl_bronze import (
    DEFAULT_CALENDAR_S3_KEY,
    DEFAULT_MACRO_S3_KEY,
    DEFAULT_STOCKS_S3_KEY,
    MercadoBronzeETL,
)


class _InMemoryStorage(BaseStorageRepository):
    """Repositorio en memoria para tests unitarios aislados sin red ni S3/R2 real."""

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


def _fake_records(tickers: list[str], start_date: str, end_date: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for d in (date(2009, 1, 2), date(2009, 1, 5)):
        for tk in sorted(tickers):
            rows.append(
                {
                    "session_date": d,
                    "ticker": tk,
                    "open": 10.0,
                    "high": 11.0,
                    "low": 9.5,
                    "close": 10.5,
                    "adj_close": 8.0,
                    "volume": 100_000,
                }
            )
    return rows


@pytest.mark.asyncio
async def test_etl_bronze_bancos_persiste_local_y_r2(tmp_path: Path):
    """Verifica compactación ZSTD, persistencia local y subida a R2 con esquema date32 intacto."""
    storage = _InMemoryStorage()
    compactor = ParquetCompactor()
    etl = MercadoBronzeETL(compactor=compactor, storage=storage, downloader=_fake_records)
    local_file = tmp_path / "stocks_2009_2023.parquet"

    res = await etl.ejecutar_bancos(
        tickers=["JPM", "BAC"],
        local_path=local_file,
    )
    await etl.close()

    assert res["rows"] == 4
    assert res["tickers"] == ["BAC", "JPM"]
    assert res["min_date"] == "2009-01-02"
    assert res["max_date"] == "2009-01-05"
    assert res["s3_key"] == DEFAULT_STOCKS_S3_KEY
    assert res["bytes"] > 0
    assert local_file.exists()
    assert DEFAULT_STOCKS_S3_KEY in storage.objects
    assert storage.closed is True

    # Descompactar y verificar preservación de tipos (date puro y orden)
    recovered = compactor.decompact(storage.objects[DEFAULT_STOCKS_S3_KEY])
    assert len(recovered) == 4
    assert type(recovered[0]["session_date"]) is date
    assert recovered[0]["session_date"] == date(2009, 1, 2)
    assert recovered[0]["ticker"] == "BAC"


@pytest.mark.asyncio
async def test_etl_bronze_macro_sin_copia_local():
    """Verifica modo producción (ej. Lambda) con local_path=None y clave macro independiente."""
    storage = _InMemoryStorage()
    compactor = ParquetCompactor()
    etl = MercadoBronzeETL(compactor=compactor, storage=storage, downloader=_fake_records)

    res = await etl.ejecutar_macro(local_path=None)

    assert res["dataset"] == "macro"
    assert res["s3_key"] == DEFAULT_MACRO_S3_KEY
    assert res["rows"] == 16  # 2 fechas x 8 tickers macro (4 índices + 4 ETFs)
    assert DEFAULT_MACRO_S3_KEY in storage.objects


@pytest.mark.asyncio
async def test_etl_bronze_calendario_sube_json_a_r2():
    """Verifica validación y subida del maestro oficial CPI/FOMC a R2."""
    storage = _InMemoryStorage()
    etl = MercadoBronzeETL(compactor=ParquetCompactor(), storage=storage)

    res_dry = await etl.ejecutar_calendario(dry_run=True)
    assert res_dry["dry_run"] is True
    assert res_dry["cpi_count"] >= 180
    assert res_dry["nfp_count"] >= 168
    assert res_dry["fomc_count"] >= 119
    assert DEFAULT_CALENDAR_S3_KEY not in storage.objects

    res = await etl.ejecutar_calendario(dry_run=False)
    assert res["s3_key"] == DEFAULT_CALENDAR_S3_KEY
    assert DEFAULT_CALENDAR_S3_KEY in storage.objects


@pytest.mark.asyncio
async def test_etl_bronze_dry_run_no_escribe(tmp_path: Path):
    """En modo dry_run no debe escribir archivo local ni subir a R2."""
    storage = _InMemoryStorage()
    etl = MercadoBronzeETL(compactor=ParquetCompactor(), storage=storage, downloader=_fake_records)
    local_file = tmp_path / "no_debe_existir.parquet"

    res = await etl.ejecutar_bancos(tickers=["JPM"], local_path=local_file, dry_run=True)

    assert res["dry_run"] is True
    assert res["rows"] == 2
    assert res["bytes"] == 0
    assert not local_file.exists()
    assert storage.objects == {}


@pytest.mark.asyncio
async def test_etl_bronze_vacio_no_falla():
    """Si yfinance no devuelve registros, retorna resumen con 0 filas sin subir nada."""
    storage = _InMemoryStorage()
    etl = MercadoBronzeETL(
        compactor=ParquetCompactor(),
        storage=storage,
        downloader=lambda **_: [],
    )

    res = await etl.ejecutar_bancos(tickers=["JPM"], local_path=None)

    assert res["rows"] == 0
    assert res["min_date"] is None
    assert storage.objects == {}
