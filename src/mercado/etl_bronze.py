"""ETL Bronze de mercado (`yfinance`): ingesta reutilizable de bancos y benchmarks macro a R2."""

import argparse
import asyncio
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

from dependencies.dependencies import get_compactor, get_storage_repository
from infrastructure.compaction.base import BaseDataCompactor
from infrastructure.storage.base import BaseStorageRepository
from mercado.yfinance_extractor import (
    BANCOS_TICKERS_DEFAULT,
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    MACRO_TICKERS_DEFAULT,
    descargar_cotizaciones_raw,
)
from shared.logging import Logger

logger = Logger("MercadoBronzeETL")

DEFAULT_STOCKS_S3_KEY: str = "raw/yfinance/stocks_2009_2023.parquet"
DEFAULT_MACRO_S3_KEY: str = "raw/yfinance/macro_2009_2023.parquet"
DEFAULT_CALENDAR_S3_KEY: str = "raw/calendar/macro_calendar_us.json"
DEFAULT_STOCKS_LOCAL_PATH: Path = Path("data/raw_stocks_2009_2023.parquet")
DEFAULT_MACRO_LOCAL_PATH: Path = Path("data/raw_macro_2009_2023.parquet")
DEFAULT_CALENDAR_LOCAL_PATH: Path = Path(__file__).resolve().parents[1] / "shared" / "macro_calendar_us.json"


class MercadoBronzeETL:
    """Orquestador ETL Bronze para cotizaciones bursátiles y series macro vía yfinance.

    Diseñado con Inyección de Dependencias para reutilizarse tanto en backfill histórico
    (2009-2023) como en ejecuciones incrementales diarias en producción (AWS Lambda / Airflow).
    """

    def __init__(
        self,
        compactor: BaseDataCompactor | None = None,
        storage: BaseStorageRepository | None = None,
        downloader: Callable[..., list[dict[str, Any]]] = descargar_cotizaciones_raw,
    ) -> None:
        """Inicializa el orquestador con adaptadores inyectables."""
        self.compactor = compactor or get_compactor()
        self.storage = storage or get_storage_repository()
        self.downloader = downloader

    async def close(self) -> None:
        """Cierra limpiamente el pool de conexiones del repositorio de almacenamiento."""
        await self.storage.close()

    async def ejecutar_ingesta(
        self,
        tickers: list[str],
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        s3_key: str = DEFAULT_STOCKS_S3_KEY,
        local_path: Path | None = None,
        dry_run: bool = False,
        nombre: str = "mercado",
    ) -> dict[str, Any]:
        """Descarga, compacta en Parquet ZSTD y persiste en local (opcional) y Cloudflare R2.

        Args:
            tickers: Lista de símbolos de Yahoo Finance a descargar.
            start_date: Fecha de inicio (`YYYY-MM-DD`, inclusive).
            end_date: Fecha de fin (`YYYY-MM-DD`, exclusiva).
            s3_key: Clave destino dentro del bucket S3/R2.
            local_path: Ruta opcional para guardar copia local del Parquet.
            dry_run: Si es True, ejecuta descarga y validación sin escribir en disco ni R2.
            nombre: Etiqueta descriptiva para trazas de log.

        Returns:
            dict[str, Any]: Resumen operativo de la ingesta (filas, rango de fechas, tamaño).
        """
        records = self.downloader(tickers=tickers, start_date=start_date, end_date=end_date)
        if not records:
            logger.warning(f"[{nombre}] Sin registros devueltos para {tickers} en [{start_date}, {end_date}).")
            return {
                "dataset": nombre,
                "rows": 0,
                "tickers": sorted(set(tickers)),
                "min_date": None,
                "max_date": None,
                "bytes": 0,
                "s3_key": s3_key,
                "dry_run": dry_run,
            }

        fechas = [r["session_date"] for r in records]
        tickers_presentes = sorted({r["ticker"] for r in records})
        summary: dict[str, Any] = {
            "dataset": nombre,
            "rows": len(records),
            "tickers": tickers_presentes,
            "min_date": str(min(fechas)),
            "max_date": str(max(fechas)),
            "bytes": 0,
            "s3_key": s3_key,
            "dry_run": dry_run,
        }

        if dry_run:
            logger.info(
                f"[{nombre}] DRY-RUN: {len(records):,} filas ({summary['min_date']} -> {summary['max_date']})."
            )
            return summary

        parquet_bytes = self.compactor.compact(records)
        summary["bytes"] = len(parquet_bytes)

        if local_path is not None:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(parquet_bytes)
            logger.info(f"[{nombre}] Copia local guardada en [{local_path}] ({len(parquet_bytes):,} bytes).")

        await self.storage.save(s3_key, parquet_bytes)
        logger.info(
            f"[{nombre}] Subido a R2 [{s3_key}] | {len(records):,} filas | "
            f"{summary['min_date']} -> {summary['max_date']} | {len(parquet_bytes):,} bytes."
        )
        return summary

    async def ejecutar_bancos(
        self,
        tickers: list[str] | None = None,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        s3_key: str = DEFAULT_STOCKS_S3_KEY,
        local_path: Path | None = DEFAULT_STOCKS_LOCAL_PATH,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Ejecuta la ingesta Bronze de cotizaciones de los 6 bancos US Big 6."""
        return await self.ejecutar_ingesta(
            tickers=tickers or list(BANCOS_TICKERS_DEFAULT),
            start_date=start_date,
            end_date=end_date,
            s3_key=s3_key,
            local_path=local_path,
            dry_run=dry_run,
            nombre="stocks",
        )

    async def ejecutar_macro(
        self,
        tickers: list[str] | None = None,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        s3_key: str = DEFAULT_MACRO_S3_KEY,
        local_path: Path | None = DEFAULT_MACRO_LOCAL_PATH,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Ejecuta la ingesta Bronze de benchmarks macro y ETFs (^VIX, ^GSPC, ^TNX, ^IRX, HYG, LQD, KRE, TLT)."""
        return await self.ejecutar_ingesta(
            tickers=tickers or list(MACRO_TICKERS_DEFAULT),
            start_date=start_date,
            end_date=end_date,
            s3_key=s3_key,
            local_path=local_path,
            dry_run=dry_run,
            nombre="macro",
        )

    async def ejecutar_calendario(
        self,
        source_path: Path = DEFAULT_CALENDAR_LOCAL_PATH,
        s3_key: str = DEFAULT_CALENDAR_S3_KEY,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Valida y publica el calendario macroeconómico oficial (CPI + NFP + FOMC) en R2."""
        raw_bytes = source_path.read_bytes()
        payload = json.loads(raw_bytes.decode("utf-8"))
        cpi_dates = payload.get("cpi_release_dates", [])
        fomc_dates = payload.get("fomc_scheduled_dates", [])
        nfp_dates = payload.get("nfp_release_dates", [])
        if not cpi_dates or not fomc_dates or not nfp_dates:
            raise ValueError(f"Calendario macro inválido en [{source_path}]: faltan fechas CPI, NFP o FOMC.")

        summary: dict[str, Any] = {
            "dataset": "calendar",
            "cpi_count": len(cpi_dates),
            "nfp_count": len(nfp_dates),
            "fomc_count": len(fomc_dates),
            "bytes": len(raw_bytes),
            "s3_key": s3_key,
            "dry_run": dry_run,
        }
        if dry_run:
            logger.info(
                f"[calendar] DRY-RUN: {len(cpi_dates)} CPI, {len(nfp_dates)} NFP y {len(fomc_dates)} FOMC ({len(raw_bytes):,} bytes)."
            )
            return summary

        await self.storage.save(s3_key, raw_bytes)
        logger.info(
            f"[calendar] Subido a R2 [{s3_key}] | {len(cpi_dates)} CPI | {len(nfp_dates)} NFP | "
            f"{len(fomc_dates)} FOMC | {len(raw_bytes):,} bytes."
        )
        return summary


async def run_bronze_pipeline(
    dataset: str = "all",
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    stocks_s3_key: str = DEFAULT_STOCKS_S3_KEY,
    macro_s3_key: str = DEFAULT_MACRO_S3_KEY,
    dry_run: bool = False,
    save_local: bool = True,
) -> dict[str, dict[str, Any]]:
    """Punto de entrada asíncrono reutilizable para ejecutar ingesta de bancos, macro o ambos."""
    etl = MercadoBronzeETL()
    resultados: dict[str, dict[str, Any]] = {}
    try:
        if dataset in {"stocks", "all"}:
            resultados["stocks"] = await etl.ejecutar_bancos(
                start_date=start_date,
                end_date=end_date,
                s3_key=stocks_s3_key,
                local_path=DEFAULT_STOCKS_LOCAL_PATH if save_local else None,
                dry_run=dry_run,
            )
        if dataset in {"macro", "all"}:
            resultados["macro"] = await etl.ejecutar_macro(
                start_date=start_date,
                end_date=end_date,
                s3_key=macro_s3_key,
                local_path=DEFAULT_MACRO_LOCAL_PATH if save_local else None,
                dry_run=dry_run,
            )
        if dataset in {"calendar", "all"}:
            resultados["calendar"] = await etl.ejecutar_calendario(dry_run=dry_run)
    finally:
        await etl.close()
    return resultados


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ETL Bronze de mercado (yfinance): bancos US Big 6, macro+ETFs y calendario oficial CPI/FOMC."
    )
    parser.add_argument("--dataset", choices=["stocks", "macro", "calendar", "all"], default="all")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="Fecha inicio YYYY-MM-DD (inclusive).")
    parser.add_argument("--end-date", default=DEFAULT_END_DATE, help="Fecha fin YYYY-MM-DD (exclusiva).")
    parser.add_argument("--stocks-s3-key", default=DEFAULT_STOCKS_S3_KEY, help="Clave S3/R2 destino para stocks.")
    parser.add_argument("--macro-s3-key", default=DEFAULT_MACRO_S3_KEY, help="Clave S3/R2 destino para macro.")
    parser.add_argument("--dry-run", action="store_true", help="Valida descarga sin persistir en disco ni R2.")
    parser.add_argument("--no-local-backup", action="store_true", help="No guarda copia local en data/ (útil en Lambda).")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(
        run_bronze_pipeline(
            dataset=args.dataset,
            start_date=args.start_date,
            end_date=args.end_date,
            stocks_s3_key=args.stocks_s3_key,
            macro_s3_key=args.macro_s3_key,
            dry_run=args.dry_run,
            save_local=not args.no_local_backup,
        )
    )
