"""Backfill histórico anual de noticias financieras (Finnhub + Google News RSS + Scraper batch).

Ejecución reanudable en 3 pasos para construir un único Parquet anual sin small files
(`raw/news/news_{YYYY}.parquet`) 100 % compatible con el contrato Bronze de `etl_multisource.py`:
  1. `--step discover`: recorre `start_date..end_date` en ventanas semanales (Finnhub + Google News RSS)
     y persiste el checkpoint `raw/news/_backfill/discovered_{YYYY}.parquet` en R2.
  2. `--step dispatch`: deduplica URLs scrapeables y las despacha en modo `batch` a WebScrapingDistributed
     (`job_id="tfm-news-backfill-{YYYY}"`, preservando `original_url` en `context` ante redirects 302).
  3. `--step consolidate`: descarga todos los Parquets compactados del job desde `scraping-data-lake`,
     cruza por `original_url`/`url`, aplica filtro anti-WAF + fallback a `summary` y guarda
     `raw/news/news_{YYYY}.parquet` en R2.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
import json
from typing import Any
from urllib.parse import quote_plus

import aiohttp

from articulos.daily.discovery import (
    DEFAULT_BROWSER_HEADERS,
    FINNHUB_NEWS_URL,
    GOOGLE_NEWS_RSS_URL,
    DiscoveredArticle,
    NewsDiscoveryAdapter,
)
from articulos.daily.etl_news_daily import (
    BRONZE_NEWS_PREFIX,
    DailyNewsETL,
    build_article_scraper_task,
    build_bronze_dataframe,
)
from config.settings import settings
from dependencies.dependencies import (
    get_compactor,
    get_scraper_client,
    get_scraper_storage_repository,
    get_storage_repository,
)
from infrastructure.compaction.base import BaseDataCompactor
from infrastructure.scraper.base import BaseScraperClient, ScraperTask
from infrastructure.storage.base import BaseStorageRepository
from shared.logging import Logger
from shared.tickets import TICKETS

logger = Logger("NewsBackfillETL")

BACKFILL_CHECKPOINT_PREFIX = f"{BRONZE_NEWS_PREFIX}/_backfill"

# Publishers de Finnhub con paywall duro + bloqueo PerimeterX incluso en dynamic_playwright (conservan summary)
EXCLUDED_PUBLISHERS: frozenset[str] = frozenset({"seekingalpha"})

# Publishers que requieren renderizado Chromium stealth (Cloudflare WAF)
DYNAMIC_PUBLISHERS: frozenset[str] = frozenset({"benzinga"})


def build_date_windows(start_date: str, end_date: str, step_days: int = 7) -> list[tuple[str, str]]:
    """Divide `[start_date, end_date]` en ventanas contiguas de `step_days` días (`YYYY-MM-DD`)."""
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if start > end:
        raise ValueError(f"start_date ({start_date}) no puede ser posterior a end_date ({end_date}).")

    windows: list[tuple[str, str]] = []
    cursor = start
    while cursor <= end:
        win_end = min(cursor + timedelta(days=step_days - 1), end)
        windows.append((cursor.isoformat(), win_end.isoformat()))
        cursor = win_end + timedelta(days=1)
    return windows


def _google_news_window_query(ticker: str, start_str: str, end_str: str) -> str:
    """Construye una consulta Google News acotada por fechas `after:`/`before:`."""
    short_name = TICKETS.get(ticker, {}).get("short_name", ticker)
    before_exclusive = (date.fromisoformat(end_str) + timedelta(days=1)).isoformat()
    if len(ticker) <= 2:
        raw = f'"{short_name}" after:{start_str} before:{before_exclusive}'
    else:
        raw = f'("{short_name}" OR "{ticker} stock") after:{start_str} before:{before_exclusive}'
    return quote_plus(raw)


class NewsBackfillETL:
    """Orquestador de backfill histórico anual de noticias (Finnhub + Google News RSS + Scraper batch)."""

    def __init__(
        self,
        finnhub_api_key: str | None = None,
        scraper_client: BaseScraperClient | None = None,
        storage: BaseStorageRepository | None = None,
        scraper_storage: BaseStorageRepository | None = None,
        compactor: BaseDataCompactor | None = None,
        finnhub_delay_s: float = 1.15,
        google_delay_s: float = 1.2,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.finnhub_api_key = (
            finnhub_api_key if finnhub_api_key is not None else settings.finnhub_api_key
        )
        self.scraper_client = scraper_client or get_scraper_client()
        self.storage = storage or get_storage_repository()
        self.scraper_storage = scraper_storage or get_scraper_storage_repository()
        self.compactor = compactor or get_compactor()
        self.finnhub_delay_s = finnhub_delay_s
        self.google_delay_s = google_delay_s
        self.timeout = aiohttp.ClientTimeout(total=timeout_seconds)

    @staticmethod
    def checkpoint_key(year: int) -> str:
        """Clave R2 del checkpoint de discovery del año."""
        return f"{BACKFILL_CHECKPOINT_PREFIX}/discovered_{year:04d}.parquet"

    @staticmethod
    def default_job_id(year: int) -> str:
        """Identificador del job batch en WebScrapingDistributed para ese año."""
        return f"tfm-news-backfill-{year:04d}"

    async def _fetch_finnhub_window(
        self,
        session: aiohttp.ClientSession,
        ticker: str,
        start_str: str,
        end_str: str,
    ) -> list[DiscoveredArticle]:
        """Consulta una ventana semanal en Finnhub respetando rate limits con reintento ante HTTP 429."""
        params = {
            "symbol": ticker,
            "from": start_str,
            "to": end_str,
            "token": self.finnhub_api_key,
        }
        for attempt in range(1, 4):
            try:
                async with session.get(FINNHUB_NEWS_URL, params=params) as resp:
                    if resp.status == 200:
                        data = await resp.json(content_type=None)
                        return NewsDiscoveryAdapter.parse_finnhub_json(
                            data if isinstance(data, list) else [],
                            ticker=ticker,
                        )
                    if resp.status == 429:
                        wait_s = 15.0 * attempt
                        logger.warning(
                            f"Finnhub 429 en {ticker} [{start_str}..{end_str}], esperando {wait_s:.0f}s..."
                        )
                        await asyncio.sleep(wait_s)
                        continue
                    logger.warning(f"Finnhub HTTP {resp.status} en {ticker} [{start_str}..{end_str}]")
                    return []
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                logger.warning(f"Error Finnhub {ticker} [{start_str}..{end_str}]: {exc}")
                await asyncio.sleep(2.0 * attempt)
        return []

    async def _fetch_google_window(
        self,
        session: aiohttp.ClientSession,
        ticker: str,
        start_str: str,
        end_str: str,
    ) -> list[DiscoveredArticle]:
        """Consulta una ventana semanal en Google News RSS con reintentos y backoff ante HTTP 429."""
        url = GOOGLE_NEWS_RSS_URL.format(query=_google_news_window_query(ticker, start_str, end_str))
        for attempt in range(1, 4):
            try:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        xml_text = await resp.text(errors="replace")
                        return NewsDiscoveryAdapter.parse_rss_xml(
                            xml_text,
                            ticker=ticker,
                            source_dataset="google_news_rss",
                            default_publisher="Google News",
                            should_scrape=False,
                        )
                    if resp.status == 429:
                        wait_s = 10.0 * attempt
                        logger.warning(
                            f"Google News 429 en {ticker} [{start_str}..{end_str}] "
                            f"(intento {attempt}/3), esperando {wait_s:.0f}s..."
                        )
                        await asyncio.sleep(wait_s)
                        continue
                    logger.warning(f"Google News HTTP {resp.status} en {ticker} [{start_str}..{end_str}]")
                    return []
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                logger.warning(
                    f"Error Google News {ticker} [{start_str}..{end_str}] (intento {attempt}/3): {exc}"
                )
                await asyncio.sleep(2.0 * attempt)
        return []

    async def discover(
        self,
        start_date: str,
        end_date: str,
        tickers: list[str] | None = None,
        step_days: int = 7,
        include_google_news: bool = True,
        year: int | None = None,
    ) -> dict[str, Any]:
        """Paso 1: descubre noticias históricas en Finnhub (+ Google News RSS) y guarda checkpoint en R2."""
        if not self.finnhub_api_key:
            raise ValueError("FINNHUB_API_KEY es obligatoria para el backfill histórico con cuerpos.")

        target_tickers = tickers or list(TICKETS.keys())
        resolved_year = year or date.fromisoformat(start_date).year
        windows = build_date_windows(start_date, end_date, step_days=step_days)
        since_utc = datetime.fromisoformat(f"{start_date}T00:00:00+00:00")
        until_utc = datetime.fromisoformat(f"{end_date}T23:59:59+00:00")

        logger.info(
            f"Iniciando backfill discovery {start_date}..{end_date} para {len(target_tickers)} tickers "
            f"en {len(windows)} ventanas de {step_days} días..."
        )

        raw_all: list[DiscoveredArticle] = []
        async with aiohttp.ClientSession(timeout=self.timeout, headers=DEFAULT_BROWSER_HEADERS) as session:
            for ticker in target_tickers:
                ticker_count = 0
                for idx, (w_start, w_end) in enumerate(windows, start=1):
                    fh_arts = await self._fetch_finnhub_window(session, ticker, w_start, w_end)
                    raw_all.extend(fh_arts)
                    ticker_count += len(fh_arts)
                    if self.finnhub_delay_s > 0:
                        await asyncio.sleep(self.finnhub_delay_s)

                    if include_google_news:
                        g_arts = await self._fetch_google_window(session, ticker, w_start, w_end)
                        raw_all.extend(g_arts)
                        ticker_count += len(g_arts)
                        if self.google_delay_s > 0:
                            await asyncio.sleep(self.google_delay_s)

                    if idx % 10 == 0 or idx == len(windows):
                        logger.info(
                            f"[{ticker}] Ventana {idx}/{len(windows)} ({w_start}..{w_end}) -> "
                            f"acumulado ticker={ticker_count:,}"
                        )

        deduped = NewsDiscoveryAdapter.filter_and_deduplicate(raw_all, since_utc=since_utc)
        # Acotar límite superior <= end_date
        filtered = []
        for art in deduped:
            if art.published_utc:
                try:
                    dt = datetime.strptime(art.published_utc, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                    if dt > until_utc:
                        continue
                except ValueError:
                    pass
            filtered.append(art)

        ckpt_key = self.checkpoint_key(resolved_year)
        if filtered:
            parquet_bytes = self.compactor.compact([asdict(a) for a in filtered], compression="ZSTD")
            await self.storage.save(key=ckpt_key, body=parquet_bytes)

        to_scrape = sum(1 for a in filtered if a.should_scrape)
        logger.info(
            f"Backfill discovery completado: {len(raw_all):,} brutos -> {len(filtered):,} únicos "
            f"({to_scrape:,} scrapeables, {len(filtered) - to_scrape:,} directos) -> '{ckpt_key}'."
        )
        return {
            "status": "SUCCESS",
            "year": resolved_year,
            "checkpoint_key": ckpt_key,
            "discovered_count": len(filtered),
            "scrapeable_rows": to_scrape,
        }

    async def _load_already_scraped_urls(self, job_id: str) -> set[str]:
        """Devuelve el conjunto de URLs (finales y `original_url`) ya compactadas en R2 para un `job_id`."""
        compacted_prefix = f"compacted-data/job_id={job_id}/"
        all_keys = await self.scraper_storage.list_keys(prefix=compacted_prefix)
        parquet_keys = [k for k in all_keys if k.endswith(".parquet")]
        if not parquet_keys:
            return set()
        daily_helper = DailyNewsETL(
            scraper_client=self.scraper_client,
            storage=self.storage,
            scraper_storage=self.scraper_storage,
            compactor=self.compactor,
        )
        bodies, _ = await daily_helper._load_scraped_articles(parquet_keys)
        return set(bodies.keys())

    async def dispatch(
        self,
        year: int,
        job_id: str | None = None,
        batch_size: int = 100,
        max_urls: int | None = None,
        resume: bool = False,
        exclude_blocked_publishers: bool = True,
    ) -> dict[str, Any]:
        """Paso 2: lee el checkpoint y despacha URLs únicas en modo `batch` a WebScrapingDistributed.

        Args:
            year: Año del checkpoint a despachar.
            job_id: Identificador de job en el scraper.
            batch_size: Tamaño de cada lote HTTP al Producer.
            max_urls: Límite opcional de URLs para pruebas.
            resume: Si es True, omite URLs ya presentes en los Parquets compactados del `job_id`.
            exclude_blocked_publishers: Si es True, omite publishers que fallan en `static_css`
                (SeekingAlpha, Benzinga), preservando su `summary` de Finnhub como fallback.
        """
        ckpt_key = self.checkpoint_key(year)
        rows = self.compactor.decompact(await self.storage.get(ckpt_key))
        articles = [DiscoveredArticle(**r) for r in rows]
        resolved_job_id = job_id or self.default_job_id(year)

        already_scraped: set[str] = set()
        if resume:
            already_scraped = await self._load_already_scraped_urls(resolved_job_id)
            logger.info(f"Modo --resume activo: {len(already_scraped):,} URLs ya compactadas serán omitidas.")

        unique_tasks: dict[str, ScraperTask] = {}
        skipped_publishers = 0
        skipped_existing = 0

        for art in articles:
            if not art.should_scrape or art.url in unique_tasks:
                continue
            pub_lower = art.publisher.strip().lower()
            if exclude_blocked_publishers and pub_lower in EXCLUDED_PUBLISHERS:
                skipped_publishers += 1
                continue
            if art.url in already_scraped:
                skipped_existing += 1
                continue
            if pub_lower in DYNAMIC_PUBLISHERS:
                art = DiscoveredArticle(
                    ticker=art.ticker,
                    title=art.title,
                    url=art.url,
                    published_utc=art.published_utc,
                    publisher=art.publisher,
                    source_dataset=art.source_dataset,
                    summary=art.summary,
                    should_scrape=art.should_scrape,
                    parser_type="dynamic_playwright",
                )
            unique_tasks[art.url] = build_article_scraper_task(art)
            if max_urls is not None and len(unique_tasks) >= max_urls:
                break

        tasks = list(unique_tasks.values())
        logger.info(
            f"Backfill dispatch listo: {len(tasks):,} URLs únicas a enviar "
            f"(omitidas por publisher bloqueado={skipped_publishers:,}, ya compactadas={skipped_existing:,})."
        )
        dispatch_res = await self.scraper_client.dispatch_tasks(
            job_id=resolved_job_id,
            tasks=tasks,
            batch_size=batch_size,
            global_context={"pipeline": "tfm_news_backfill", "year": year},
            execution_mode="batch",
        )
        return {
            "status": dispatch_res.get("status", "SUCCESS"),
            "year": year,
            "job_id": resolved_job_id,
            "unique_urls_dispatched": len(tasks),
            "skipped_blocked_publishers": skipped_publishers,
            "skipped_already_scraped": skipped_existing,
            "dispatch_result": dispatch_res,
        }

    async def consolidate(
        self,
        year: int,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """Paso 3: lee Parquets compactados del job batch y genera `raw/news/news_{YYYY}.parquet`."""
        ckpt_key = self.checkpoint_key(year)
        rows = self.compactor.decompact(await self.storage.get(ckpt_key))
        articles = [DiscoveredArticle(**r) for r in rows]

        resolved_job_id = job_id or self.default_job_id(year)
        compacted_prefix = f"compacted-data/job_id={resolved_job_id}/"
        all_keys = await self.scraper_storage.list_keys(prefix=compacted_prefix)
        parquet_keys = [k for k in all_keys if k.endswith(".parquet")]
        logger.info(f"Encontrados {len(parquet_keys)} Parquets compactados bajo '{compacted_prefix}'.")

        daily_helper = DailyNewsETL(
            scraper_client=self.scraper_client,
            storage=self.storage,
            scraper_storage=self.scraper_storage,
            compactor=self.compactor,
        )
        scraped_bodies, scraped_titles = await daily_helper._load_scraped_articles(parquet_keys)

        df_new = build_bronze_dataframe(articles, scraped_bodies, scraped_titles)
        bronze_key = DailyNewsETL.bronze_key_for_year(year)
        existing_rows = await daily_helper._load_existing_yearly_rows(bronze_key)
        df_merged = DailyNewsETL.merge_yearly_bronze(existing_rows, df_new)

        if not df_merged.empty:
            parquet_bytes = self.compactor.compact(df_merged.to_dict(orient="records"), compression="ZSTD")
            await self.storage.save(key=bronze_key, body=parquet_bytes)

        return {
            "status": "SUCCESS",
            "year": year,
            "job_id": resolved_job_id,
            "compacted_files_read": len(parquet_keys),
            "scraped_urls_loaded": len(scraped_bodies),
            "rows_saved": len(df_merged),
            "bronze_key": bronze_key,
        }

    async def close(self) -> None:
        """Cierra limpiamente los pools S3/R2."""
        await self.storage.close()
        if self.scraper_storage is not self.storage:
            await self.scraper_storage.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill histórico anual de noticias (Finnhub + Google News + Batch).")
    parser.add_argument("--step", choices=["discover", "dispatch", "consolidate"], required=True)
    parser.add_argument("--year", type=int, default=2026, help="Año objetivo del Parquet anual (default 2026).")
    parser.add_argument("--start-date", default="2026-01-01", help="Fecha inicio YYYY-MM-DD (para discover).")
    parser.add_argument("--end-date", default="2026-12-29", help="Fecha fin YYYY-MM-DD (para discover).")
    parser.add_argument("--step-days", type=int, default=7, help="Tamaño de ventana en días (default 7).")
    parser.add_argument("--no-google-news", action="store_true", help="Omitir Google News RSS en discover.")
    parser.add_argument("--job-id", default=None, help="Sobreescribir job_id en el scraper.")
    parser.add_argument("--batch-size", type=int, default=100, help="Tamaño de lote al despachar (default 100).")
    parser.add_argument("--max-urls", type=int, default=None, help="Límite opcional de URLs para pruebas.")
    parser.add_argument("--resume", action="store_true", help="Omitir URLs ya compactadas en R2 para este job_id.")
    parser.add_argument(
        "--include-blocked-publishers",
        action="store_true",
        help="Incluir SeekingAlpha y Benzinga en static_css (excluidos por defecto).",
    )
    return parser.parse_args()


async def _async_main(args: argparse.Namespace) -> None:
    etl = NewsBackfillETL()
    try:
        if args.step == "discover":
            res = await etl.discover(
                start_date=args.start_date,
                end_date=args.end_date,
                step_days=args.step_days,
                include_google_news=not args.no_google_news,
                year=args.year,
            )
        elif args.step == "dispatch":
            res = await etl.dispatch(
                year=args.year,
                job_id=args.job_id,
                batch_size=args.batch_size,
                max_urls=args.max_urls,
                resume=args.resume,
                exclude_blocked_publishers=not args.include_blocked_publishers,
            )
        else:
            res = await etl.consolidate(year=args.year, job_id=args.job_id)
        logger.info(f"Resultado NewsBackfillETL ({args.step}): {json.dumps(res, default=str)}")
    finally:
        await etl.close()


if __name__ == "__main__":
    asyncio.run(_async_main(_parse_args()))
