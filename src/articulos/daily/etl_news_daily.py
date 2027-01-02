"""ETL diario de noticias financieras en un único paso (Discovery -> Scraper fast_batch -> Bronze R2).

Flujo lineal sin estado intermedio en R2 (sin manifiestos ni sensores externos):
  1. Descubre noticias recientes por ticker vía RSS (+ Finnhub opcional).
  2. Despacha URLs únicas a WebScrapingDistributed en modo `fast_batch` y espera estado terminal.
  3. Descarga el Parquet compactado, aplica fallback a titular/resumen ante bloques WAF,
     normaliza al contrato exacto Bronze (`etl_multisource.py`) y guarda la partición diaria en R2.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import re
from typing import Any

import pandas as pd

from articulos.daily.discovery import (
    DiscoveredArticle,
    NewsDiscoveryAdapter,
    canonicalize_url,
    extract_domain,
)
from articulos.etl_multisource import normalizar_fechas_ny
from dependencies.dependencies import (
    get_compactor,
    get_scraper_client,
    get_scraper_storage_repository,
    get_storage_repository,
)
from infrastructure.compaction.base import BaseDataCompactor
from infrastructure.scraper.base import BaseScraperClient, ScraperTask
from infrastructure.storage.base import BaseStorageRepository
from shared.ids import generar_record_id
from shared.logging import Logger
from shared.tickets import TICKETS

logger = Logger("DailyNewsETL")

DEFAULT_JOB_ID = "tfm-news-daily"
DEFAULT_DEADLINE_SECONDS = 210
DEFAULT_LOOKBACK_HOURS = 28.0
BRONZE_NEWS_PREFIX = "raw/news"

NEWS_EXCLUDE_SELECTORS: list[str] = [
    "script",
    "style",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "iframe",
    "noscript",
]

BLOCK_PAGE_PATTERNS: tuple[str, ...] = (
    "incapsula incident id",
    "request unsuccessful",
    "access to this page has been denied",
    "verify you are human",
    "just a moment...",
    "enable javascript and cookies to continue",
    "pardon our interruption",
)

DOMAIN_SELECTORS: dict[str, dict[str, Any]] = {
    "finance.yahoo.com": {"title": "h1", "body_text": "article, main"},
    "www.nasdaq.com": {"title": "h1", "body_text": "article, .body__content, main"},
    "www.benzinga.com": {
        "title": "h1",
        "body_text": ".article-content-body-only, #article-body, [class*='article-content'], article, main",
    },
    "talkmarkets.com": {"title": "h1", "body_text": "article, main"},
}

BENZINGA_INDEX_URL = "https://www.benzinga.com/quote/{ticker}/news"
BENZINGA_ARTICLE_PATTERN = re.compile(
    r"^https?://(?:www\.)?benzinga\.com/(?:news|markets|trading-ideas|analyst-ratings|earnings|pressreleases)/.*/\d{2}/\d{2}/\d+/",
    re.IGNORECASE,
)
DEFAULT_ARTICLE_SELECTORS: dict[str, Any] = {
    "title": "h1",
    "body_text": "article, [itemprop='articleBody'], main",
}

BRONZE_COLUMNS: list[str] = [
    "record_id",
    "ticker",
    "company_name",
    "cik",
    "date",
    "datetime",
    "has_exact_time",
    "market_session",
    "title",
    "article",
    "text",
    "publisher",
    "url",
    "source_dataset",
    "ticker_count",
    "is_multisubject",
]


def _flatten_field(value: Any) -> str:
    """Convierte valores de UniversalDOMExtractor (`str` o `list[str]`) a texto limpio."""
    if value is None:
        return ""
    text = "\n".join(str(v).strip() for v in value if v and str(v).strip()) if isinstance(value, list) else str(value)
    return re.sub(r"\s+", " ", text).strip()


def is_blocked_or_empty_body(body_text: str, min_chars: int = 100) -> bool:
    """Detecta si el cuerpo raspado está vacío o es una página de bloqueo WAF."""
    cleaned = (body_text or "").strip()
    if len(cleaned) < min_chars:
        return True
    lowered = cleaned.lower()
    return any(pat in lowered for pat in BLOCK_PAGE_PATTERNS)


def build_article_scraper_task(article: DiscoveredArticle) -> ScraperTask:
    """Construye una `ScraperTask` semántica para un artículo descubierto."""
    selectors = DOMAIN_SELECTORS.get(extract_domain(article.url), DEFAULT_ARTICLE_SELECTORS)
    is_dynamic = article.parser_type == "dynamic_playwright"
    return ScraperTask(
        url=article.url,
        parser_type=article.parser_type,
        selectors=selectors,
        exclude_selectors=None if is_dynamic else NEWS_EXCLUDE_SELECTORS,
        wait_until="domcontentloaded" if is_dynamic else None,
        fixed_sleep_s=3.0 if is_dynamic else None,
        timeout_ms=25000 if is_dynamic else None,
        priority=10,
        max_retries=2,
        context={
            "ticker": article.ticker,
            "original_url": canonicalize_url(article.url),
            "source_dataset": article.source_dataset,
            "publisher": article.publisher,
            "published_utc": article.published_utc,
            "title": article.title,
        },
    )


def build_benzinga_index_tasks(tickers: list[str]) -> list[ScraperTask]:
    """Construye tareas `dynamic_playwright` para descubrir enlaces recientes en `benzinga.com/quote/{T}/news`."""
    return [
        ScraperTask(
            url=BENZINGA_INDEX_URL.format(ticker=t),
            parser_type="dynamic_playwright",
            selectors={
                "links": {
                    "selector": "a[href*='/news/'], a[href*='/markets/'], a[href*='/trading-ideas/']",
                    "attribute": "href",
                    "multiple": True,
                }
            },
            wait_until="domcontentloaded",
            fixed_sleep_s=3.0,
            timeout_ms=25000,
            priority=10,
            max_retries=2,
            context={"ticker": t, "source_dataset": "benzinga_index"},
        )
        for t in tickers
    ]


def extract_benzinga_articles_from_index_rows(
    rows: list[dict[str, Any]],
    max_per_ticker: int = 6,
) -> list[DiscoveredArticle]:
    """Convierte las filas compactadas de índices Benzinga en `DiscoveredArticle` listos para raspar cuerpo."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    discovered: list[DiscoveredArticle] = []

    for row in rows:
        ctx = row.get("context")
        if isinstance(ctx, str):
            try:
                ctx = json.loads(ctx)
            except json.JSONDecodeError:
                ctx = {}
        ticker = str((ctx or {}).get("ticker") or "").upper()
        if not ticker:
            continue

        data = row.get("data")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                data = {}
        raw_links = (data or {}).get("links") if isinstance(data, dict) else []
        if isinstance(raw_links, str):
            raw_links = [raw_links]

        seen_ticker: set[str] = set()
        for href in raw_links or []:
            url = canonicalize_url(str(href))
            if not BENZINGA_ARTICLE_PATTERN.match(url) or url in seen_ticker:
                continue
            seen_ticker.add(url)
            slug = url.rstrip("/").split("/")[-1].replace("-", " ").strip().capitalize()
            discovered.append(
                DiscoveredArticle(
                    ticker=ticker,
                    title=slug,
                    url=url,
                    published_utc=now_utc,
                    publisher="Benzinga",
                    source_dataset="benzinga_dynamic",
                    summary="",
                    should_scrape=True,
                    parser_type="dynamic_playwright",
                )
            )
            if len(seen_ticker) >= max_per_ticker:
                break
    return discovered


def build_bronze_dataframe(
    discovered: list[DiscoveredArticle],
    scraped_bodies_by_url: dict[str, str],
    scraped_titles_by_url: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Consolida artículos descubiertos + cuerpos raspados al contrato exacto Bronze (`etl_multisource.py`)."""
    if not discovered:
        return pd.DataFrame(columns=BRONZE_COLUMNS)

    now_utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    titles_map = scraped_titles_by_url or {}
    rows: list[dict[str, Any]] = []
    scraped_hits = 0
    fallback_hits = 0

    for art in discovered:
        canon_url = canonicalize_url(art.url)
        raw_scraped = scraped_bodies_by_url.get(canon_url, "")
        if raw_scraped and not is_blocked_or_empty_body(raw_scraped):
            body = raw_scraped.strip()
            scraped_hits += 1
        else:
            body = (art.summary or "").strip()
            if art.should_scrape:
                fallback_hits += 1

        scraped_title = titles_map.get(canon_url, "").strip()
        title = scraped_title if (art.source_dataset == "benzinga_dynamic" and scraped_title) else art.title.strip()
        rows.append(
            {
                "ticker": art.ticker,
                "company_name": TICKETS.get(art.ticker, {}).get("name", ""),
                "cik": TICKETS.get(art.ticker, {}).get("cik", ""),
                "date": art.published_utc or now_utc_str,
                "title": title,
                "article": body,
                "text": f"{title}\n{body}" if body else title,
                "publisher": art.publisher,
                "url": canon_url,
                "source_dataset": art.source_dataset,
            }
        )

    df = pd.DataFrame(rows)
    df = normalizar_fechas_ny(df, source_col="date", preserve_utc_str_col="_date_utc_id")
    df = df.drop_duplicates(subset=["ticker", "date", "title"]).reset_index(drop=True)

    # Filtro anti falsos positivos de Citigroup ('C'), idéntico a etl_multisource.py
    es_basura_citi = (
        (df["ticker"] == "C")
        & (~df["title"].str.contains("citi", case=False, na=False))
        & (~df["text"].str.contains("citi", case=False, na=False))
    )
    df = df[~es_basura_citi].reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=BRONZE_COLUMNS)

    df["ticker_count"] = df.groupby(["title", "datetime"])["ticker"].transform("nunique")
    df["is_multisubject"] = df["ticker_count"] > 1
    df["record_id"] = [
        generar_record_id(str(t), str(d), str(tit))
        for t, d, tit in zip(df["ticker"], df["_date_utc_id"], df["title"])
    ]

    logger.info(
        f"Consolidación Bronze lista: {len(df)} filas "
        f"(cuerpos OK={scraped_hits}, fallback titular/resumen={fallback_hits})."
    )
    return df[BRONZE_COLUMNS]


class DailyNewsETL:
    """Orquestador único de ingesta diaria de noticias (Discovery -> Scraper -> Bronze R2)."""

    def __init__(
        self,
        discovery: NewsDiscoveryAdapter | None = None,
        scraper_client: BaseScraperClient | None = None,
        storage: BaseStorageRepository | None = None,
        scraper_storage: BaseStorageRepository | None = None,
        compactor: BaseDataCompactor | None = None,
    ) -> None:
        self.discovery = discovery or NewsDiscoveryAdapter()
        self.scraper_client = scraper_client or get_scraper_client()
        self.storage = storage or get_storage_repository()
        self.scraper_storage = scraper_storage or get_scraper_storage_repository()
        self.compactor = compactor or get_compactor()

    @staticmethod
    def bronze_key_for_year(year: int) -> str:
        """Devuelve la clave anual consolidada (`raw/news/news_{YYYY}.parquet`) evitando small files."""
        return f"{BRONZE_NEWS_PREFIX}/news_{year:04d}.parquet"

    @staticmethod
    def bronze_key_for_date(target_date: str) -> str:
        """Resuelve la clave anual `raw/news/news_{YYYY}.parquet` correspondiente a `target_date`."""
        dt = datetime.strptime(target_date, "%Y-%m-%d")
        return DailyNewsETL.bronze_key_for_year(dt.year)

    @staticmethod
    def merge_yearly_bronze(
        existing_rows: list[dict[str, Any]],
        new_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Fusiona las filas nuevas con el Parquet anual existente deduplicando por `record_id`."""
        if not existing_rows:
            return new_df[BRONZE_COLUMNS].sort_values("datetime").reset_index(drop=True) if not new_df.empty else pd.DataFrame(columns=BRONZE_COLUMNS)

        existing_df = pd.DataFrame(existing_rows)
        if new_df.empty:
            return existing_df[BRONZE_COLUMNS].sort_values("datetime").reset_index(drop=True)

        combined = pd.concat([existing_df[BRONZE_COLUMNS], new_df[BRONZE_COLUMNS]], ignore_index=True)
        # Preferir la fila con cuerpo más largo si un record_id entra primero como fallback y luego raspado
        combined["_body_len"] = combined["article"].fillna("").astype(str).str.len()
        combined = combined.sort_values(["_body_len", "datetime"], ascending=[False, True])
        combined = combined.drop_duplicates(subset=["record_id"], keep="first")
        combined = combined.drop(columns=["_body_len"]).sort_values("datetime").reset_index(drop=True)
        return combined[BRONZE_COLUMNS]

    async def _load_existing_yearly_rows(self, bronze_key: str) -> list[dict[str, Any]]:
        """Carga el Parquet anual existente desde R2 si existe; devuelve `[]` si es el primer día del año."""
        try:
            raw_bytes = await self.storage.get(bronze_key)
            return self.compactor.decompact(raw_bytes)
        except Exception as exc:
            logger.info(f"No existe aún '{bronze_key}' en R2 (se creará nuevo): {type(exc).__name__}")
            return []

    async def _load_scraped_articles(
        self,
        parquet_files: list[str],
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Descarga los Parquets compactados del scraper devolviendo `(bodies_by_url, titles_by_url)`.

        Indexa tanto por `url` final como por `context.original_url` para tolerar redirecciones 302
        (ej. `finnhub.io/api/news?id=...`).
        """
        bodies_by_url: dict[str, str] = {}
        titles_by_url: dict[str, str] = {}
        for key in parquet_files:
            records = self.compactor.decompact(await self.scraper_storage.get(key))
            for rec in records:
                final_url = canonicalize_url(str(rec.get("url") or ""))
                ctx = rec.get("context")
                if isinstance(ctx, str):
                    try:
                        ctx = json.loads(ctx)
                    except json.JSONDecodeError:
                        ctx = {}
                orig_url = canonicalize_url(str((ctx or {}).get("original_url") or ""))
                candidate_urls = [u for u in (orig_url, final_url) if u]
                if not candidate_urls:
                    continue

                data = rec.get("data")
                if isinstance(data, str):
                    try:
                        data = json.loads(data)
                    except json.JSONDecodeError:
                        data = {}
                if not isinstance(data, dict):
                    continue
                body = _flatten_field(data.get("body_text"))
                title = _flatten_field(data.get("title"))
                for u in candidate_urls:
                    if body and len(body) > len(bodies_by_url.get(u, "")):
                        bodies_by_url[u] = body
                    if title and u not in titles_by_url:
                        titles_by_url[u] = title
        return bodies_by_url, titles_by_url

    async def _discover_benzinga_articles(
        self,
        tickers: list[str],
        job_id: str,
        parent_run_id: str,
        poll_interval_s: float = 5.0,
        index_deadline_seconds: int = 90,
        max_per_ticker: int = 6,
    ) -> list[DiscoveredArticle]:
        """Descubre enlaces recientes de Benzinga despachando sus páginas de ticker vía `dynamic_playwright`."""
        idx_run_id = f"{parent_run_id}-bz-idx"
        idx_tasks = build_benzinga_index_tasks(tickers)
        await self.scraper_client.dispatch_tasks(
            job_id=f"{job_id}-benzinga-idx",
            tasks=idx_tasks,
            batch_size=len(idx_tasks),
            global_context={"pipeline": "tfm_news_daily_benzinga_idx", "run_id": idx_run_id},
            run_id=idx_run_id,
            execution_mode="fast_batch",
            deadline_seconds=index_deadline_seconds,
        )
        idx_state = await self.scraper_client.wait_for_run(
            run_id=idx_run_id,
            poll_interval_s=poll_interval_s,
            max_wait_s=float(index_deadline_seconds + 60),
        )
        parquet_files = (idx_state.get("storage") or {}).get("parquet_files") or []
        all_rows: list[dict[str, Any]] = []
        for key in parquet_files:
            all_rows.extend(self.compactor.decompact(await self.scraper_storage.get(key)))
        bz_articles = extract_benzinga_articles_from_index_rows(all_rows, max_per_ticker=max_per_ticker)
        logger.info(f"Benzinga dynamic discovery: {len(bz_articles)} artículos encontrados.")
        return bz_articles

    async def run(
        self,
        tickers: list[str] | None = None,
        lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
        job_id: str = DEFAULT_JOB_ID,
        run_id: str | None = None,
        deadline_seconds: int = DEFAULT_DEADLINE_SECONDS,
        target_date: str | None = None,
        enable_benzinga: bool = True,
        dry_run: bool = False,
        poll_interval_s: float = 5.0,
    ) -> dict[str, Any]:
        """Ejecuta el pipeline completo en un solo paso sin estado intermedio en R2."""
        target_tickers = tickers or list(TICKETS.keys())
        resolved_run_id = run_id or f"news-daily-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        articles = await self.discovery.discover_all(tickers=target_tickers, lookback_hours=lookback_hours)

        if enable_benzinga and not dry_run:
            bz_articles = await self._discover_benzinga_articles(
                tickers=target_tickers,
                job_id=job_id,
                parent_run_id=resolved_run_id,
                poll_interval_s=poll_interval_s,
            )
            articles.extend(bz_articles)

        unique_tasks: dict[str, ScraperTask] = {}
        for art in articles:
            if art.should_scrape and art.url not in unique_tasks:
                unique_tasks[art.url] = build_article_scraper_task(art)
        tasks = list(unique_tasks.values())

        if dry_run:
            return {
                "status": "DRY_RUN",
                "run_id": resolved_run_id,
                "discovered_count": len(articles),
                "scrape_tasks_count": len(tasks),
                "direct_only_count": sum(1 for a in articles if not a.should_scrape),
            }

        scraper_status = "NO_SCRAPE_TASKS"
        scraped_bodies: dict[str, str] = {}
        scraped_titles: dict[str, str] = {}

        if tasks:
            await self.scraper_client.dispatch_tasks(
                job_id=job_id,
                tasks=tasks,
                batch_size=max(100, len(tasks)),
                global_context={"pipeline": "tfm_news_daily", "run_id": resolved_run_id},
                run_id=resolved_run_id,
                execution_mode="fast_batch",
                deadline_seconds=deadline_seconds,
            )
            run_state = await self.scraper_client.wait_for_run(
                run_id=resolved_run_id,
                poll_interval_s=poll_interval_s,
                max_wait_s=float(deadline_seconds + 90),
            )
            scraper_status = str(run_state.get("status", "UNKNOWN"))
            parquet_files = (run_state.get("storage") or {}).get("parquet_files") or []
            if parquet_files:
                scraped_bodies, scraped_titles = await self._load_scraped_articles(parquet_files)

        df_new = build_bronze_dataframe(articles, scraped_bodies, scraped_titles)
        resolved_date = target_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        bronze_key = self.bronze_key_for_date(resolved_date)

        existing_rows = await self._load_existing_yearly_rows(bronze_key)
        df_merged = self.merge_yearly_bronze(existing_rows, df_new)

        if not df_merged.empty:
            parquet_bytes = self.compactor.compact(df_merged.to_dict(orient="records"), compression="ZSTD")
            await self.storage.save(key=bronze_key, body=parquet_bytes)

        return {
            "status": "SUCCESS",
            "run_id": resolved_run_id,
            "scraper_status": scraper_status,
            "discovered_count": len(articles),
            "scrape_tasks_count": len(tasks),
            "scraped_urls_loaded": len(scraped_bodies),
            "rows_new": len(df_new),
            "rows_saved": len(df_merged),
            "bronze_key": bronze_key,
        }

    async def close(self) -> None:
        """Cierra de forma limpia los canales S3/R2 abiertos."""
        await self.storage.close()
        if self.scraper_storage is not self.storage:
            await self.scraper_storage.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ETL diario de noticias financieras (Bronze R2).")
    parser.add_argument("--run-id", default=None, help="Identificador único del run.")
    parser.add_argument("--job-id", default=DEFAULT_JOB_ID, help="Identificador del job en el scraper.")
    parser.add_argument("--lookback-hours", type=float, default=DEFAULT_LOOKBACK_HOURS, help="Ventana en horas (default 28h).")
    parser.add_argument("--deadline-seconds", type=int, default=DEFAULT_DEADLINE_SECONDS, help="SLA fast_batch en segundos.")
    parser.add_argument("--target-date", default=None, help="Fecha partición YYYY-MM-DD (default hoy UTC).")
    parser.add_argument("--scrape-nasdaq-body", action="store_true", help="Raspar cuerpo HTML de Nasdaq (requiere proxy).")
    parser.add_argument("--no-benzinga", action="store_true", help="Desactivar discovery dinámico de Benzinga.")
    parser.add_argument("--dry-run", action="store_true", help="Solo discovery sin tocar scraper ni R2.")
    return parser.parse_args()


async def _async_main(args: argparse.Namespace) -> None:
    etl = DailyNewsETL(discovery=NewsDiscoveryAdapter(scrape_nasdaq_body=args.scrape_nasdaq_body))
    try:
        res = await etl.run(
            lookback_hours=args.lookback_hours,
            job_id=args.job_id,
            run_id=args.run_id,
            deadline_seconds=args.deadline_seconds,
            target_date=args.target_date,
            enable_benzinga=not args.no_benzinga,
            dry_run=args.dry_run,
        )
        logger.info(f"Resultado DailyNewsETL: {json.dumps(res, default=str)}")
    finally:
        await etl.close()


if __name__ == "__main__":
    asyncio.run(_async_main(_parse_args()))
