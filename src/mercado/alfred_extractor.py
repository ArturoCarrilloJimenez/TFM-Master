"""Extractor y ETL Bronze para series macroeconómicas Point-in-Time vía FRED / ALFRED.

Descarga estrictamente primeras publicaciones (`output_type=4`, *Initial Release Only*)
desde la API oficial de la Reserva Federal de St. Louis (FRED/ALFRED) para evitar
*look-ahead bias* por revisiones posteriores:
- `CPIAUCNS`: Índice de Precios al Consumo EE.UU. General sin desestacionalizar (NSA).
- `CPILFENS`: Índice de Precios al Consumo EE.UU. Subyacente (Core, sin energía ni alimentos, NSA).
- `GDPC1_QOQ_ANN`: Crecimiento real anualizado QoQ del PIB EE.UU. calculado exactamente en el
  *vintage* del anuncio avance (`GDPC1`, inmune a cambios de año base BEA, 100 % cobertura 2008–2023).
- `UNRATE`: Tasa de Desempleo U-3 EE.UU. (BLS, *Initial Release Only*, `output_type=4`), base
  Point-in-Time para el indicador de deterioro laboral (`unemp_sahm_proxy`).
"""

import argparse
import asyncio
from datetime import date
import math
from pathlib import Path
from typing import Any

import httpx

from config.settings import settings
from dependencies.dependencies import get_compactor, get_storage_repository
from infrastructure.compaction.base import BaseDataCompactor
from infrastructure.storage.base import BaseStorageRepository
from shared.logging import Logger

logger = Logger("AlfredBronzeETL")

FRED_OBSERVATIONS_URL: str = "https://api.stlouisfed.org/fred/series/observations"
ALFRED_SERIES_DEFAULT: tuple[str, ...] = ("CPIAUCNS", "CPILFENS", "GDPC1_QOQ_ANN", "UNRATE")
DEFAULT_OBS_START: str = "2008-01-01"
DEFAULT_OBS_END: str = "2023-12-31"
DEFAULT_REALTIME_START: str = "2008-01-01"
DEFAULT_REALTIME_END: str = "2024-03-31"

DEFAULT_ALFRED_S3_KEY: str = "raw/alfred/macro_releases_2008_2023.parquet"
DEFAULT_ALFRED_LOCAL_PATH: Path = Path("data/raw_alfred_macro_2008_2023.parquet")


def normalizar_observaciones_alfred(
    series_id: str,
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normaliza observaciones JSON de FRED/ALFRED (`output_type=4`) a registros planos tipados.

    Conserva estrictamente la primera publicación (`realtime_start`) por cada `observation_date`,
    descarta valores faltantes (`.` o no numéricos) y ordena de forma ascendente por
    `(series_id, release_date, observation_date)`.

    Args:
        series_id: Identificador oficial de la serie en FRED/ALFRED.
        observations: Lista de diccionarios devuelta en el campo `observations` de la API.

    Returns:
        list[dict[str, Any]]: Registros planos listos para compactación Parquet ZSTD.
    """
    por_obs_date: dict[date, dict[str, Any]] = {}

    for obs in observations:
        raw_val = obs.get("value")
        if raw_val is None or str(raw_val).strip() in {"", "."}:
            continue
        try:
            fval = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval):
            continue

        obs_date_raw = obs.get("date")
        rel_date_raw = obs.get("realtime_start")
        if not obs_date_raw or not rel_date_raw:
            continue

        obs_date = date.fromisoformat(str(obs_date_raw)[:10])
        rel_date = date.fromisoformat(str(rel_date_raw)[:10])

        # Si hubiese más de un vintage para la misma fecha de observación, conservar el más temprano
        prev = por_obs_date.get(obs_date)
        if prev is None or rel_date < prev["release_date"]:
            por_obs_date[obs_date] = {
                "series_id": series_id,
                "observation_date": obs_date,
                "release_date": rel_date,
                "value": fval,
            }

    return sorted(por_obs_date.values(), key=lambda r: (r["series_id"], r["release_date"], r["observation_date"]))


def calcular_pib_avance_point_in_time(
    observations: list[dict[str, Any]],
    series_id: str = "GDPC1_QOQ_ANN",
    min_obs_date: str = DEFAULT_OBS_START,
) -> list[dict[str, Any]]:
    """Calcula el crecimiento real anualizado QoQ del PIB en el *vintage* exacto del anuncio avance.

    Al comparar `GDPC1(Q_t)` y `GDPC1(Q_{t-1})` dentro del mismo snapshot (`realtime_start <= d_rel <= realtime_end`),
    elimina por completo los saltos artificiales por cambios de año base de la BEA (2009, 2013, 2018, 2023).
    """
    valid: list[tuple[date, date, date, float]] = []
    for obs in observations:
        raw_val = obs.get("value")
        if raw_val is None or str(raw_val).strip() in {"", "."}:
            continue
        try:
            fval = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval) or fval <= 0:
            continue
        obs_d = date.fromisoformat(str(obs["date"])[:10])
        rt_start = date.fromisoformat(str(obs["realtime_start"])[:10])
        rt_end = date.fromisoformat(str(obs["realtime_end"])[:10])
        valid.append((obs_d, rt_start, rt_end, fval))

    # Primera fecha de publicación por cada trimestre observado
    first_release: dict[date, date] = {}
    for obs_d, rt_start, _, _ in valid:
        prev = first_release.get(obs_d)
        if prev is None or rt_start < prev:
            first_release[obs_d] = rt_start

    min_d = date.fromisoformat(min_obs_date)
    rows: list[dict[str, Any]] = []
    for obs_d in sorted(first_release):
        if obs_d < min_d:
            continue
        rel_d = first_release[obs_d]
        # Snapshot exacto vigente el día del anuncio avance (mismo año base BEA)
        snap: dict[date, float] = {}
        for o_d, rt_s, rt_e, val in valid:
            if o_d <= obs_d and rt_s <= rel_d <= rt_e:
                snap[o_d] = val
        ordered_dates = sorted(snap)
        if len(ordered_dates) < 2 or ordered_dates[-1] != obs_d:
            continue
        v_curr = snap[ordered_dates[-1]]
        v_prev = snap[ordered_dates[-2]]
        qoq_ann = ((v_curr / v_prev) ** 4 - 1.0) * 100.0
        rows.append(
            {
                "series_id": series_id,
                "observation_date": obs_d,
                "release_date": rel_d,
                "value": round(qoq_ann, 4),
            }
        )

    return sorted(rows, key=lambda r: (r["series_id"], r["release_date"], r["observation_date"]))


async def descargar_serie_alfred(
    client: httpx.AsyncClient,
    series_id: str,
    api_key: str,
    observation_start: str = DEFAULT_OBS_START,
    observation_end: str = DEFAULT_OBS_END,
    realtime_start: str = DEFAULT_REALTIME_START,
    realtime_end: str = DEFAULT_REALTIME_END,
) -> list[dict[str, Any]]:
    """Descarga una serie Point-in-Time desde FRED/ALFRED (Initial Release Only).

    Para `GDPC1_QOQ_ANN`, descarga los *vintages* de `GDPC1` (`output_type=1`) desde un trimestre
    previo (`2007-10-01`) y calcula la tasa anualizada QoQ dentro del mismo año base BEA.
    """
    if not api_key or not api_key.strip():
        raise ValueError("FRED_API_KEY no configurada. Añádela al archivo `.env` antes de ejecutar la ingesta ALFRED.")

    if series_id == "GDPC1_QOQ_ANN":
        params = {
            "series_id": "GDPC1",
            "api_key": api_key.strip(),
            "file_type": "json",
            "observation_start": "2007-10-01",
            "observation_end": observation_end,
            "realtime_start": realtime_start,
            "realtime_end": realtime_end,
            "output_type": "1",
        }
        resp = await client.get(FRED_OBSERVATIONS_URL, params=params, timeout=30.0)
        resp.raise_for_status()
        observations = resp.json().get("observations", [])
        rows = calcular_pib_avance_point_in_time(
            observations=observations,
            series_id=series_id,
            min_obs_date=observation_start,
        )
        logger.info(f"[ALFRED] Serie {series_id}: {len(rows)} tasas avance Point-in-Time calculadas.")
        return rows

    params = {
        "series_id": series_id,
        "api_key": api_key.strip(),
        "file_type": "json",
        "observation_start": observation_start,
        "observation_end": observation_end,
        "realtime_start": realtime_start,
        "realtime_end": realtime_end,
        "output_type": "4",
    }
    resp = await client.get(FRED_OBSERVATIONS_URL, params=params, timeout=30.0)
    resp.raise_for_status()
    payload = resp.json()
    observations = payload.get("observations", [])
    rows = normalizar_observaciones_alfred(series_id=series_id, observations=observations)
    logger.info(f"[ALFRED] Serie {series_id}: {len(rows)} primeras publicaciones extraídas.")
    return rows


class AlfredBronzeETL:
    """Orquestador ETL Bronze para ingesta Point-in-Time de series FRED/ALFRED hacia R2."""

    def __init__(
        self,
        storage: BaseStorageRepository | None = None,
        compactor: BaseDataCompactor | None = None,
        api_key: str | None = None,
    ) -> None:
        self._storage = storage or get_storage_repository()
        self._compactor = compactor or get_compactor()
        self._api_key = api_key if api_key is not None else settings.fred_api_key

    async def close(self) -> None:
        """Cierra de forma limpia el repositorio de almacenamiento."""
        await self._storage.close()

    async def ejecutar(
        self,
        series_ids: tuple[str, ...] = ALFRED_SERIES_DEFAULT,
        s3_key: str = DEFAULT_ALFRED_S3_KEY,
        local_path: Path | None = DEFAULT_ALFRED_LOCAL_PATH,
        observation_start: str = DEFAULT_OBS_START,
        observation_end: str = DEFAULT_OBS_END,
        realtime_start: str = DEFAULT_REALTIME_START,
        realtime_end: str = DEFAULT_REALTIME_END,
        dry_run: bool = False,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Descarga las series ALFRED configuradas, las compacta a Parquet ZSTD y las sube a R2."""
        if not self._api_key or not self._api_key.strip():
            raise ValueError("FRED_API_KEY no configurada en settings/.env.")

        own_client = client is None
        http_client = client or httpx.AsyncClient()
        try:
            all_rows: list[dict[str, Any]] = []
            counts: dict[str, int] = {}
            for sid in series_ids:
                rows = await descargar_serie_alfred(
                    client=http_client,
                    series_id=sid,
                    api_key=self._api_key,
                    observation_start=observation_start,
                    observation_end=observation_end,
                    realtime_start=realtime_start,
                    realtime_end=realtime_end,
                )
                all_rows.extend(rows)
                counts[sid] = len(rows)
        finally:
            if own_client:
                await http_client.aclose()

        if not all_rows:
            raise ValueError("La descarga de ALFRED no devolvió ninguna observación válida.")

        all_rows.sort(key=lambda r: (r["series_id"], r["release_date"], r["observation_date"]))
        parquet_bytes = self._compactor.compact(all_rows)

        summary: dict[str, Any] = {
            "rows": len(all_rows),
            "bytes": len(parquet_bytes),
            "counts_by_series": counts,
            "s3_key": s3_key,
            "dry_run": dry_run,
        }

        if dry_run:
            logger.info(f"[ALFRED] DRY-RUN completado: {len(all_rows)} filas ({len(parquet_bytes):,} bytes).")
            return summary

        if local_path is not None:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(parquet_bytes)
            logger.info(f"[ALFRED] Copia local guardada en [{local_path}].")

        await self._storage.save(s3_key, parquet_bytes)
        logger.info(f"[ALFRED] Subido a R2 [{s3_key}] ({len(all_rows)} filas, {len(parquet_bytes):,} bytes).")
        return summary


async def ejecutar_alfred_bronze(
    start_date: str | None = None,
    end_date: str | None = None,
    s3_key: str = DEFAULT_ALFRED_S3_KEY,
    dry_run: bool = False,
    save_local: bool = True,
) -> dict[str, Any]:
    """Punto de entrada asíncrono para ejecutar la ingesta Bronze de FRED/ALFRED."""
    etl = AlfredBronzeETL()
    local_path = (
        (
            DEFAULT_ALFRED_LOCAL_PATH
            if s3_key == DEFAULT_ALFRED_S3_KEY
            else Path("data") / Path(s3_key).name
        )
        if save_local
        else None
    )
    try:
        return await etl.ejecutar(
            s3_key=s3_key,
            local_path=local_path,
            observation_start=start_date or DEFAULT_OBS_START,
            observation_end=end_date or DEFAULT_OBS_END,
            realtime_start=start_date or DEFAULT_REALTIME_START,
            realtime_end=end_date or DEFAULT_REALTIME_END,
            dry_run=dry_run,
        )
    finally:
        await etl.close()


def main() -> None:
    """CLI para ejecutar la ingesta Bronze de IPC NSA y PIB avance desde FRED/ALFRED."""
    parser = argparse.ArgumentParser(description="ETL Bronze FRED/ALFRED (IPC NSA + PIB Initial Release)")
    parser.add_argument("--start-date", default=None, help="Fecha inicio YYYY-MM-DD (obs y realtime).")
    parser.add_argument("--end-date", default=None, help="Fecha fin YYYY-MM-DD (obs y realtime).")
    parser.add_argument("--s3-key", default=DEFAULT_ALFRED_S3_KEY, help="Clave R2 destino.")
    parser.add_argument("--dry-run", action="store_true", help="Valida y compacta sin escribir en disco ni R2.")
    parser.add_argument("--no-local-backup", action="store_true", help="No guarda copia local en data/.")
    args = parser.parse_args()
    asyncio.run(
        ejecutar_alfred_bronze(
            start_date=args.start_date,
            end_date=args.end_date,
            s3_key=args.s3_key,
            dry_run=args.dry_run,
            save_local=not args.no_local_backup,
        )
    )


if __name__ == "__main__":
    main()
