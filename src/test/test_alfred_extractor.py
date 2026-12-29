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
    calcular_pib_avance_point_in_time,
    descargar_serie_alfred,
    ejecutar_alfred_bronze,
    main,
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
    """Descarta valores '.', no numéricos, infinitos o sin fecha y conserva el vintage más temprano."""
    obs: list[dict[str, Any]] = [
        {"date": "2023-01-01", "realtime_start": "2023-05-25", "value": "1.3"},  # Revisión posterior
        {"date": "2023-01-01", "realtime_start": "2023-04-27", "value": "1.1"},  # Primera estimación (avance)
        {"date": "2023-04-01", "realtime_start": "2023-07-27", "value": "."},  # Dato faltante
        {"date": "2023-04-01", "realtime_start": "2023-07-27", "value": "abc"},  # No numérico
        {"date": "2023-04-01", "realtime_start": "2023-07-27", "value": "inf"},  # No finito
        {"date": None, "realtime_start": "2023-07-27", "value": "2.0"},  # Sin fecha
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


def test_calcular_pib_avance_point_in_time_inmune_a_cambio_anio_base():
    """Verifica el cálculo QoQ anualizado en el mismo vintage (inmune a cambios de año base BEA)."""
    observations: list[dict[str, Any]] = [
        # Valores inválidos que deben descartarse
        {"date": "2018-01-01", "realtime_start": "2018-04-27", "realtime_end": "2018-07-26", "value": "."},
        {"date": "2018-01-01", "realtime_start": "2018-04-27", "realtime_end": "2018-07-26", "value": "bad"},
        {"date": "2018-01-01", "realtime_start": "2018-04-27", "realtime_end": "2018-07-26", "value": "-10"},
        # Trimestre previo fuera de min_obs_date (sirve de base para 2018-01-01)
        {"date": "2017-10-01", "realtime_start": "2018-01-26", "realtime_end": "2018-07-26", "value": "100.0"},
        {"date": "2018-01-01", "realtime_start": "2018-04-27", "realtime_end": "2018-07-26", "value": "101.0"},
        # Cambio de año base en 2018-07-27: ambos trimestres se reescalan a ~200 en el mismo vintage
        {"date": "2018-01-01", "realtime_start": "2018-07-27", "realtime_end": "9999-12-31", "value": "200.0"},
        {"date": "2018-04-01", "realtime_start": "2018-07-27", "realtime_end": "9999-12-31", "value": "202.0"},
    ]
    rows = calcular_pib_avance_point_in_time(observations, min_obs_date="2018-01-01")
    assert len(rows) == 2
    # Ambos trimestres crecen +1 % QoQ -> ((1.01)^4 - 1) * 100 = 4.0604 % (sin salto falso de +100 %)
    assert rows[0]["observation_date"] == date(2018, 1, 1)
    assert rows[0]["release_date"] == date(2018, 4, 27)
    assert rows[0]["value"] == pytest.approx(4.0604, abs=1e-3)
    assert rows[1]["observation_date"] == date(2018, 4, 1)
    assert rows[1]["release_date"] == date(2018, 7, 27)
    assert rows[1]["value"] == pytest.approx(4.0604, abs=1e-3)


@pytest.mark.asyncio
async def test_descargar_serie_alfred_gdpc1_y_error_sin_clave():
    """Verifica la rama GDPC1_QOQ_ANN (`output_type=1`) y el error por API key vacía."""
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("series_id") == "GDPC1"
        assert request.url.params.get("output_type") == "1"
        return httpx.Response(
            200,
            json={
                "observations": [
                    {"date": "2007-10-01", "realtime_start": "2008-01-30", "realtime_end": "9999-12-31", "value": "100.0"},
                    {"date": "2008-01-01", "realtime_start": "2008-04-30", "realtime_end": "9999-12-31", "value": "100.5"},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="FRED_API_KEY"):
            await descargar_serie_alfred(client, "CPIAUCNS", api_key="")

        rows = await descargar_serie_alfred(client, "GDPC1_QOQ_ANN", api_key="test_key_32chars_000000000000000")
        assert len(rows) == 1
        assert rows[0]["series_id"] == "GDPC1_QOQ_ANN"
        assert rows[0]["release_date"] == date(2008, 4, 30)


@pytest.mark.asyncio
async def test_alfred_bronze_etl_dry_run_y_vacio(tmp_path: Path):
    """Verifica dry_run sin escritura y error cuando ALFRED no devuelve observaciones."""
    def handler_ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"observations": [{"date": "2023-01-01", "realtime_start": "2023-02-14", "value": "300.0"}]},
        )

    storage = _InMemoryStorage()
    etl = AlfredBronzeETL(storage=storage, compactor=ParquetCompactor(), api_key="test_key_32chars_000000000000000")
    local_out = tmp_path / "no_write.parquet"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_ok)) as client:
        summary = await etl.ejecutar(series_ids=("CPIAUCNS",), local_path=local_out, dry_run=True, client=client)
    assert summary["dry_run"] is True
    assert summary["rows"] == 1
    assert not local_out.exists()
    assert DEFAULT_ALFRED_S3_KEY not in storage.objects

    def handler_empty(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"observations": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_empty)) as client:
        with pytest.raises(ValueError, match="ninguna observación válida"):
            await etl.ejecutar(series_ids=("CPIAUCNS",), dry_run=True, client=client)


@pytest.mark.asyncio
async def test_ejecutar_alfred_bronze(monkeypatch: pytest.MonkeyPatch):
    """Verifica el punto de entrada asíncrono ejecutar_alfred_bronze con mocks."""
    called: dict[str, Any] = {}

    class _FakeETL:
        async def ejecutar(
            self,
            s3_key: str = DEFAULT_ALFRED_S3_KEY,
            local_path: Path | None = None,
            observation_start: str | None = None,
            observation_end: str | None = None,
            realtime_start: str | None = None,
            realtime_end: str | None = None,
            dry_run: bool = False,
        ) -> dict[str, Any]:
            called["s3_key"] = s3_key
            called["local_path"] = local_path
            called["observation_start"] = observation_start
            called["observation_end"] = observation_end
            called["realtime_start"] = realtime_start
            called["realtime_end"] = realtime_end
            called["dry_run"] = dry_run
            return {"rows": 1, "dry_run": dry_run}

        async def close(self) -> None:
            called["closed"] = True

    monkeypatch.setattr("mercado.alfred_extractor.AlfredBronzeETL", _FakeETL)
    res = await ejecutar_alfred_bronze(dry_run=True, save_local=False)
    assert res["dry_run"] is True
    assert called["s3_key"] == DEFAULT_ALFRED_S3_KEY
    assert called["local_path"] is None
    assert called["closed"] is True


def test_main_cli(monkeypatch: pytest.MonkeyPatch):
    """Verifica el punto de entrada síncrono main CLI con mocks."""
    called: dict[str, Any] = {}

    class _FakeETL:
        async def ejecutar(
            self,
            s3_key: str = DEFAULT_ALFRED_S3_KEY,
            local_path: Path | None = None,
            observation_start: str | None = None,
            observation_end: str | None = None,
            realtime_start: str | None = None,
            realtime_end: str | None = None,
            dry_run: bool = False,
        ) -> dict[str, Any]:
            called["s3_key"] = s3_key
            called["local_path"] = local_path
            called["observation_start"] = observation_start
            called["observation_end"] = observation_end
            called["realtime_start"] = realtime_start
            called["realtime_end"] = realtime_end
            called["dry_run"] = dry_run
            return {"rows": 1, "dry_run": dry_run}

        async def close(self) -> None:
            called["closed"] = True

    monkeypatch.setattr("mercado.alfred_extractor.AlfredBronzeETL", _FakeETL)
    monkeypatch.setattr(
        "sys.argv",
        [
            "alfred_extractor",
            "--start-date",
            "2026-01-01",
            "--end-date",
            "2026-03-31",
            "--s3-key",
            "bronze/mercado/alfred_2026.parquet",
            "--dry-run",
            "--no-local-backup",
        ],
    )
    main()
    assert called["dry_run"] is True
    assert called["local_path"] is None
    assert called["s3_key"] == "bronze/mercado/alfred_2026.parquet"
    assert called["observation_start"] == "2026-01-01"
    assert called["observation_end"] == "2026-03-31"
    assert called["realtime_start"] == "2026-01-01"
    assert called["realtime_end"] == "2026-03-31"
    assert called["closed"] is True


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
