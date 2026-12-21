"""Tests unitarios para el extractor Bronze FRED/ALFRED (`src/mercado/alfred_extractor.py`)."""

from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from infrastructure.compaction.parquet import ParquetCompactor
from infrastructure.storage.base import BaseStorageRepository
from mercado.alfred_extractor import (
    DEFAULT_ALFRED_S3_KEY,
    AlfredBronzeETL,
    normalizar_observaciones_alfred,
)


class _InMemoryStorage(BaseStorageRepository):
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


def test_normalizar_observaciones_alfred_filtra_faltantes_y_conserva_primera_publicacion():
    """Descarta valores '.' y conserva estrictamente el vintage más temprano (Zero Look-Ahead)."""
    obs: list[dict[str, Any]] = [
        {"date": "2023-01-01", "realtime_start": "2023-05-25", "value": "1.3"},  # Revisión posterior
        {"date": "2023-01-01", "realtime_start": "2023-04-27", "value": "1.1"},  # Primera estimación (avance)
        {"date": "2023-04-01", "realtime_start": "2023-07-27", "value": "."},  # Dato faltante
        {"date": "2023-07-01", "realtime_start": "2023-10-26", "value": "4.9"},
    ]
    rows = normalizar_observaciones_alfred("A191RL1Q225SBEA", obs)
    assert len(rows) == 2
    assert rows[0] == {
        "series_id": "A191RL1Q225SBEA",
        "observation_date": date(2023, 1, 1),
        "release_date": date(2023, 4, 27),
        "value": 1.1,
    }
    assert rows[1]["observation_date"] == date(2023, 7, 1)
    assert rows[1]["value"] == 4.9


@pytest.mark.asyncio
async def test_alfred_bronze_etl_end_to_end_mocked_http(tmp_path: Path):
    """Verifica descarga mockeada, compactación ZSTD en RAM y subida a almacenamiento en memoria."""

    def handler(request: httpx.Request) -> httpx.Response:
        sid = request.url.params.get("series_id")
        assert request.url.params.get("output_type") == "4"
        if sid == "CPIAUCNS":
            data = {"observations": [{"date": "2023-01-01", "realtime_start": "2023-02-14", "value": "299.17"}]}
        else:
            data = {"observations": [{"date": "2023-01-01", "realtime_start": "2023-04-27", "value": "1.1"}]}
        return httpx.Response(200, json=data)

    transport = httpx.MockTransport(handler)
    storage = _InMemoryStorage()
    compactor = ParquetCompactor()
    local_out = tmp_path / "alfred_test.parquet"

    etl = AlfredBronzeETL(storage=storage, compactor=compactor, api_key="test_key_32chars_000000000000000")
    async with httpx.AsyncClient(transport=transport) as client:
        summary = await etl.ejecutar(
            series_ids=("CPIAUCNS", "A191RL1Q225SBEA"),
            local_path=local_out,
            client=client,
        )
    await etl.close()

    assert storage.closed is True
    assert summary["rows"] == 2
    assert DEFAULT_ALFRED_S3_KEY in storage.objects
    assert local_out.exists()

    rows = compactor.decompact(storage.objects[DEFAULT_ALFRED_S3_KEY])
    assert len(rows) == 2
    assert {r["series_id"] for r in rows} == {"CPIAUCNS", "A191RL1Q225SBEA"}


@pytest.mark.asyncio
async def test_alfred_bronze_etl_sin_api_key_falla():
    """Falla explícitamente si FRED_API_KEY está vacía."""
    etl = AlfredBronzeETL(storage=_InMemoryStorage(), compactor=ParquetCompactor(), api_key="")
    with pytest.raises(ValueError, match="FRED_API_KEY"):
        await etl.ejecutar(dry_run=True)
