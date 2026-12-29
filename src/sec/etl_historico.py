import argparse
import asyncio
from typing import Any

from shared.logging import Logger
from shared.tickets import TICKETS
from sec.adaptador import SECEdgarAdapter, SECFiling
from infrastructure.compaction.base import BaseDataCompactor
from infrastructure.storage.base import BaseStorageRepository
from infrastructure.scraper.base import BaseScraperClient, ScraperTask
from dependencies.dependencies import (
    get_compactor,
    get_storage_repository,
    get_scraper_client,
)

logger = Logger("SECHistoricalETL")

# Universo de los 6 gigantes bancarios derivado de la fuente única de verdad (shared.tickets)
TARGET_BANKS: dict[str, str] = {ticker: data["name"] for ticker, data in TICKETS.items()}

SEC_EXCLUDE_SELECTORS: list[str] = ["ix:header", "script", "style"]
SEC_EXHIBIT_FILTER_REGEX: str = r"(?i)^EX-(?!101\b)"


class SECHistoricalETL:
    """Orquestador ETL para extraer, clasificar, compactar y persistir filings de la SEC en el Data Lake."""

    def __init__(
        self,
        adapter: SECEdgarAdapter | None = None,
        compactor: BaseDataCompactor | None = None,
        storage: BaseStorageRepository | None = None,
        scraper_client: BaseScraperClient | None = None,
    ):
        """Inicializa la ETL con inyección de dependencias para extracción, compactación, almacenamiento y scraper."""
        self.adapter = adapter or SECEdgarAdapter()
        self.compactor = compactor or get_compactor()
        self.storage = storage or get_storage_repository()
        self.scraper_client = scraper_client or get_scraper_client()

    def _build_sec_scraper_task(self, filing: SECFiling) -> ScraperTask:
        """Construye la tarea ScraperTask para un Form 8-K incluyendo extracción de anexos vía follow_links."""
        raw_ua = getattr(self.adapter, "user_agent", None)
        user_agent = raw_ua if isinstance(raw_ua, str) and raw_ua.strip() else SECEdgarAdapter.DEFAULT_USER_AGENT

        fallback_urls = (
            [f"{filing.index_url[:-4]}.html"]
            if filing.index_url.endswith("-index.htm")
            else []
        )

        follow_rule: dict[str, Any] = {
            "name": "exhibits",
            "source_url": filing.index_url,
            "row_selector": "table.tableFile tr",
            "link_selector": "td:nth-of-type(3) a",
            "filter_selector": "td:nth-of-type(4)",
            "filter_regex": SEC_EXHIBIT_FILTER_REGEX,
            "url_strip_regex": r"^/ix\?doc=",
            "max_links": 50,
            "metadata_selectors": {
                "description": "td:nth-of-type(2)",
                "size": "td:nth-of-type(5)",
            },
            "exclude_selectors": SEC_EXCLUDE_SELECTORS,
            "selectors": {"body_text": "body"},
        }
        if fallback_urls:
            follow_rule["fallback_source_urls"] = fallback_urls

        return ScraperTask(
            url=filing.document_url,
            parser_type="static_css",
            selectors={"body_text": "body"},
            exclude_selectors=SEC_EXCLUDE_SELECTORS,
            follow_links=[follow_rule],
            priority=1,
            max_retries=3,
            headers={"User-Agent": user_agent},
            context={
                "ticker": filing.ticker,
                "cik": filing.cik,
                "company_name": filing.company_name,
                "form": filing.form,
                "filing_date": filing.filing_date,
                "report_date": filing.report_date,
                "acceptance_date_time": filing.acceptance_date_time,
                "accession_number": filing.accession_number,
                "items": filing.items,
                "primary_document": filing.primary_document,
                "primary_doc_description": filing.primary_doc_description,
                "document_url": filing.document_url,
                "index_url": filing.index_url,
            },
        )

    async def run(
        self,
        start_date: str = "2010-01-01",
        end_date: str = "2023-12-31",
        target_s3_key: str = "raw/sec/10k-10q-2010-2023.parquet",
        dispatch_to_scraper: bool = True,
        scraper_batch_size: int = 100,
        execution_mode: str = "batch",
        deadline_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Ejecuta la extracción, compacta 10-Q/10-K a Parquet ZSTD y despacha 8-K al cluster de scraping.

        Acepta una ventana temporal por días exactos (YYYY-MM-DD), permitiendo su
        reutilización tanto para cargas históricas completas (2010-2023) como para
        ingestas diarias operativas en producción (día t y t-1).

        Args:
            start_date: Fecha inicial en formato YYYY-MM-DD ("2010-01-01" por defecto).
            end_date: Fecha final en formato YYYY-MM-DD ("2023-12-31" por defecto).
            target_s3_key: Coordenada en S3/Cloudflare R2 donde persistir el archivo Parquet consolidado.
            dispatch_to_scraper: Si es True, despacha las tareas 8-K hacia la API Producer de WebScrapingDistributed.
            scraper_batch_size: Tamaño de lote para el envío de tareas al scraper (100 por defecto).

        Returns:
            dict[str, Any]: Resumen de la operación con estado, métricas y filings 8-K listos para el scraper.
        """
        logger.info(
            f"Iniciando pipeline ETL SEC [{start_date} -> {end_date}] para el Universo US Big 6..."
        )

        all_filings: list[SECFiling] = []

        # 1. Extracción de filings desde la API oficial de la SEC
        for ticker, company_name in TARGET_BANKS.items():
            logger.info(f"Extrayendo filings para {ticker} ({company_name})...")
            filings = self.adapter.get_filings(
                ticker=ticker,
                forms=["8-K", "10-Q", "10-K"],
                start_date=start_date,
                end_date=end_date,
            )
            all_filings.extend(filings)

        # 2. Segmentación de datos según su destino en la arquitectura del TFM
        filings_10k_10q = [f for f in all_filings if f.form in {"10-Q", "10-K"}]
        filings_8k = [f for f in all_filings if f.form == "8-K"]

        logger.info(
            f"Segmentación completada: {len(filings_10k_10q):,} reportes 10-Q/10-K (Parquet S3) "
            f"y {len(filings_8k):,} reportes 8-K (Scraper & FinBERT)."
        )

        # 3. Compactación columnar en memoria RAM de los 10-Q y 10-K (si existen)
        parquet_bytes_size = 0
        if filings_10k_10q:
            logger.info(
                f"Compactando {len(filings_10k_10q):,} registros a formato Apache Parquet (ZSTD)..."
            )
            parquet_bytes = self.compactor.compact(filings_10k_10q, compression="ZSTD")
            parquet_bytes_size = len(parquet_bytes)

            # 4. Persistencia directa en el Data Lake (S3 / Cloudflare R2)
            logger.info(
                f"Subiendo binario Parquet ({parquet_bytes_size:,} bytes) a S3 -> [{target_s3_key}]..."
            )
            await self.storage.save(key=target_s3_key, body=parquet_bytes)
            logger.info(
                f"Archivo persistido en [{target_s3_key}] con {len(filings_10k_10q):,} informes 10-Q/10-K."
            )
        else:
            logger.info("No se encontraron filings 10-Q o 10-K en la ventana temporal especificada.")

        # 5. Despacho masivo o diario de las tareas 8-K al cluster de WebScrapingDistributed
        scraper_result: dict[str, Any] | None = None
        if dispatch_to_scraper and filings_8k:
            logger.info(
                f"Transformando {len(filings_8k):,} filings 8-K en tareas ScraperTask para envío al Producer..."
            )
            scraper_tasks = [self._build_sec_scraper_task(f) for f in filings_8k]

            job_id = f"sec-8k-{start_date}-to-{end_date}"
            dispatch_kwargs: dict[str, Any] = {
                "job_id": job_id,
                "tasks": scraper_tasks,
                "batch_size": scraper_batch_size,
                "global_context": {
                    "start_date": start_date,
                    "end_date": end_date,
                    "source": "TFM-Master",
                },
            }
            if execution_mode != "batch":
                dispatch_kwargs["execution_mode"] = execution_mode
            if deadline_seconds is not None:
                dispatch_kwargs["deadline_seconds"] = deadline_seconds
            scraper_result = await self.scraper_client.dispatch_tasks(**dispatch_kwargs)

        logger.info("Pipeline ETL finalizado con éxito.")

        return {
            "status": "SUCCESS",
            "s3_key": target_s3_key if filings_10k_10q else None,
            "total_universe_discovered": len(all_filings),
            "total_10k_10q_compacted": len(filings_10k_10q),
            "total_8k_for_scraper": len(filings_8k),
            "parquet_bytes_size": parquet_bytes_size,
            "scraper_result": scraper_result,
            "filings_8k": filings_8k,
        }


def run_sec_historical_etl(
    start_date: str = "2010-01-01",
    end_date: str = "2023-12-31",
    target_s3_key: str = "raw/sec/10k-10q-2010-2023.parquet",
    dispatch_to_scraper: bool = True,
    scraper_batch_size: int = 100,
    execution_mode: str = "batch",
    deadline_seconds: int | None = None,
) -> dict[str, Any]:
    """Punto de entrada síncrono para scripts de ejecución directa o tareas cron."""
    etl = SECHistoricalETL()
    return asyncio.run(
        etl.run(
            start_date=start_date,
            end_date=end_date,
            target_s3_key=target_s3_key,
            dispatch_to_scraper=dispatch_to_scraper,
            scraper_batch_size=scraper_batch_size,
            execution_mode=execution_mode,
            deadline_seconds=deadline_seconds,
        )
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ETL SEC EDGAR: 10-K/10-Q a R2 y despacho de 8-K al scraper.")
    parser.add_argument("--start-date", default="2010-01-01", help="Fecha inicio YYYY-MM-DD.")
    parser.add_argument("--end-date", default="2023-12-31", help="Fecha fin YYYY-MM-DD.")
    parser.add_argument(
        "--target-s3-key",
        default="raw/sec/10k-10q-2010-2023.parquet",
        help="Clave S3/R2 destino para el Parquet de 10-K/10-Q.",
    )
    parser.add_argument("--no-dispatch", action="store_true", help="No despachar tareas 8-K al scraper.")
    parser.add_argument("--batch-size", type=int, default=100, help="Tamaño de lote al despachar al scraper.")
    parser.add_argument(
        "--execution-mode",
        choices=["batch", "fast_batch"],
        default="batch",
        help="Modo de ejecución en WebScrapingDistributed ('batch' o 'fast_batch').",
    )
    parser.add_argument(
        "--deadline-seconds",
        type=int,
        default=None,
        help="Límite SLA en segundos para fast_batch (ej. 180).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_sec_historical_etl(
        start_date=args.start_date,
        end_date=args.end_date,
        target_s3_key=args.target_s3_key,
        dispatch_to_scraper=not args.no_dispatch,
        scraper_batch_size=args.batch_size,
        execution_mode=args.execution_mode,
        deadline_seconds=args.deadline_seconds,
    )
