"""Adaptador ligero de descubrimiento diario de noticias financieras (RSS + Finnhub opcional).

Consulta feeds RSS 2.0 estándar por ticker (Yahoo Finance, Nasdaq y Seeking Alpha)
con un único parser XML, normaliza fechas a UTC, filtra vídeos/paywalls y deduplica.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import re
from typing import Any
from urllib.parse import quote_plus, urljoin, urlparse, urlunparse
import xml.etree.ElementTree as ET

import aiohttp

from config.settings import settings
from shared.logging import Logger
from shared.tickets import TICKETS

logger = Logger("NewsDiscoveryAdapter")

DEFAULT_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, application/json;q=0.9, */*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

FINNHUB_NEWS_URL = "https://finnhub.io/api/v1/company-news"
GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
TALKMARKETS_TICKER_URL = "https://talkmarkets.com/symbol/{ticker}"

# Dominios con paywall duro donde no compensa raspar el cuerpo completo
PAYWALL_DOMAINS: frozenset[str] = frozenset(
    {
        "seekingalpha.com",
        "www.wsj.com",
        "wsj.com",
        "www.ft.com",
        "ft.com",
        "www.bloomberg.com",
        "bloomberg.com",
        "www.barrons.com",
        "barrons.com",
        "www.gurufocus.com",
        "gurufocus.com",
    }
)


@dataclass
class DiscoveredArticle:
    """Artículo descubierto listo para despacho al scraper o ingesta directa."""

    ticker: str
    title: str
    url: str
    published_utc: str
    publisher: str
    source_dataset: str
    summary: str = ""
    should_scrape: bool = False
    parser_type: str = "static_css"


def canonicalize_url(raw_url: str) -> str:
    """Elimina parámetros de tracking (utm_*, .tsrc) preservando la ruta canónica."""
    if not raw_url:
        return ""
    parsed = urlparse(raw_url.strip())
    if not parsed.scheme or not parsed.netloc:
        return raw_url.strip()
    clean_query = "&".join(
        p
        for p in parsed.query.split("&")
        if p and not p.startswith(("utm_", ".tsrc", "guccounter", "source=feed_"))
    )
    return urlunparse(
        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/") or "/", "", clean_query, "")
    )


def extract_domain(url: str) -> str:
    """Devuelve el dominio en minúsculas de una URL."""
    return urlparse(url).netloc.lower()


def parse_rss_datetime_to_utc(raw_date: str | None) -> datetime | None:
    """Convierte fechas RFC-2822 o ISO-8601 de feeds RSS a `datetime` UTC."""
    if not raw_date or not raw_date.strip():
        return None
    text = raw_date.strip()
    try:
        dt = parsedate_to_datetime(text)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _is_video_or_noise_url(url: str) -> bool:
    """Filtra rutas de vídeo/podcast sin texto útil para NLP."""
    lowered = url.lower()
    return any(tok in lowered for tok in ("/video/", "/videos/", "/podcast/", "/podcasts/"))


class NewsDiscoveryAdapter:
    """Descubridor asíncrono RSS (+ Finnhub opcional) para los Big 6 bancos de EE. UU."""

    def __init__(
        self,
        finnhub_api_key: str | None = None,
        scrape_nasdaq_body: bool = False,
        enable_seekingalpha_rss: bool = True,
        enable_google_news_rss: bool = True,
        enable_talkmarkets: bool = True,
        timeout_seconds: float = 12.0,
        max_concurrency: int = 6,
    ) -> None:
        self.finnhub_api_key = (
            finnhub_api_key if finnhub_api_key is not None else settings.finnhub_api_key
        )
        self.scrape_nasdaq_body = scrape_nasdaq_body
        self.enable_seekingalpha_rss = enable_seekingalpha_rss
        self.enable_google_news_rss = enable_google_news_rss
        self.enable_talkmarkets = enable_talkmarkets
        self.timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self.max_concurrency = max_concurrency

    @staticmethod
    def _google_news_query(ticker: str) -> str:
        """Construye una consulta Google News precisa por banco evitando falsos positivos (ej. ticker 'C')."""
        short_name = TICKETS.get(ticker, {}).get("short_name", ticker)
        if len(ticker) <= 2:
            raw = f'"{short_name}" when:2d'
        else:
            raw = f'"{short_name}" OR "{ticker} stock" when:2d'
        return quote_plus(raw)

    def _rss_feeds(self, ticker: str) -> list[tuple[str, str, str, bool, str]]:
        """Devuelve la lista declarativa de feeds RSS: `(source, url, publisher, should_scrape, parser_type)`."""
        feeds: list[tuple[str, str, str, bool, str]] = [
            (
                "yahoo_rss",
                f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
                "finance.yahoo.com",
                True,
                "static_css",
            ),
            (
                "nasdaq_rss",
                f"https://www.nasdaq.com/feed/rssoutbound?symbol={ticker}",
                "Nasdaq",
                self.scrape_nasdaq_body,
                "dynamic_playwright" if self.scrape_nasdaq_body else "static_css",
            ),
        ]
        if self.enable_seekingalpha_rss:
            feeds.append(
                (
                    "seekingalpha_rss",
                    f"https://seekingalpha.com/api/sa/combined/{ticker}.xml",
                    "Seeking Alpha",
                    False,
                    "static_css",
                )
            )
        if self.enable_google_news_rss:
            feeds.append(
                (
                    "google_news_rss",
                    GOOGLE_NEWS_RSS_URL.format(query=self._google_news_query(ticker)),
                    "Google News",
                    False,
                    "static_css",
                )
            )
        return feeds

    @staticmethod
    def parse_rss_xml(
        xml_text: str,
        ticker: str,
        source_dataset: str,
        default_publisher: str,
        should_scrape: bool,
        parser_type: str = "static_css",
    ) -> list[DiscoveredArticle]:
        """Parsea un feed RSS 2.0 estándar y devuelve `DiscoveredArticle` filtrados."""
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            logger.warning(f"XML inválido en {source_dataset} para {ticker}: {exc}")
            return []

        articles: list[DiscoveredArticle] = []
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not title or not link or _is_video_or_noise_url(link):
                continue

            dt_utc = parse_rss_datetime_to_utc(item.findtext("pubDate") or item.findtext("dc:date"))
            summary = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", item.findtext("description") or "")).strip()
            domain = extract_domain(link)
            item_source = (item.findtext("source") or "").strip()

            articles.append(
                DiscoveredArticle(
                    ticker=ticker,
                    title=title,
                    url=canonicalize_url(link),
                    published_utc=dt_utc.strftime("%Y-%m-%d %H:%M:%S") if dt_utc else "",
                    publisher=item_source or default_publisher or domain,
                    source_dataset=source_dataset,
                    summary=summary,
                    should_scrape=should_scrape and (domain not in PAYWALL_DOMAINS),
                    parser_type=parser_type,
                )
            )
        return articles

    @staticmethod
    def parse_talkmarkets_html(html: str, ticker: str, max_links: int = 8) -> list[DiscoveredArticle]:
        """Extrae enlaces de artículos recientes desde `talkmarkets.com/symbol/{ticker}`."""
        pattern = re.compile(
            r'<a[^>]+href=["\']([^"\']*(?:/article/|/content/)[^"\']*)["\'][^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        articles: list[DiscoveredArticle] = []
        seen: set[str] = set()
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        for href, raw_label in pattern.findall(html):
            full_url = canonicalize_url(urljoin("https://talkmarkets.com/symbol/", href))
            title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw_label)).strip()
            if not title or len(title) < 15 or full_url in seen:
                continue
            seen.add(full_url)
            articles.append(
                DiscoveredArticle(
                    ticker=ticker,
                    title=title,
                    url=full_url,
                    published_utc=now_utc,
                    publisher="TalkMarkets",
                    source_dataset="talkmarkets_html",
                    summary="",
                    should_scrape=True,
                    parser_type="static_css",
                )
            )
            if len(articles) >= max_links:
                break
        return articles

    @staticmethod
    def parse_finnhub_json(items: list[dict[str, Any]], ticker: str) -> list[DiscoveredArticle]:
        """Parsea la respuesta JSON de `GET /api/v1/company-news` de Finnhub."""
        articles: list[DiscoveredArticle] = []
        for item in items or []:
            title = (item.get("headline") or "").strip()
            url = (item.get("url") or "").strip()
            if not title or not url or _is_video_or_noise_url(url):
                continue
            ts = item.get("datetime")
            pub_str = (
                datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                if isinstance(ts, (int, float)) and ts > 0
                else ""
            )
            domain = extract_domain(url)
            articles.append(
                DiscoveredArticle(
                    ticker=ticker,
                    title=title,
                    url=canonicalize_url(url),
                    published_utc=pub_str,
                    publisher=(item.get("source") or domain or "Finnhub").strip(),
                    source_dataset="finnhub_api",
                    summary=(item.get("summary") or "").strip(),
                    should_scrape=(domain not in PAYWALL_DOMAINS),
                    parser_type="static_css",
                )
            )
        return articles

    async def _fetch(
        self,
        session: aiohttp.ClientSession,
        sem: asyncio.Semaphore,
        url: str,
        params: dict[str, Any] | None = None,
        as_json: bool = False,
    ) -> Any | None:
        """Descarga texto o JSON de forma tolerante a fallos puntuales."""
        async with sem:
            try:
                async with session.get(url, params=params) as resp:
                    if resp.status != 200:
                        logger.warning(f"Discovery HTTP {resp.status} en {url}")
                        return None
                    return await resp.json(content_type=None) if as_json else await resp.text(errors="replace")
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                logger.warning(f"Error en discovery ({url}): {exc}")
                return None

    async def _discover_ticker(
        self,
        session: aiohttp.ClientSession,
        sem: asyncio.Semaphore,
        ticker: str,
        since_utc: datetime,
    ) -> list[DiscoveredArticle]:
        """Consulta los feeds RSS, TalkMarkets y Finnhub (si hay clave) para un ticker."""
        results: list[DiscoveredArticle] = []
        for source, url, publisher, should_scrape, parser_type in self._rss_feeds(ticker):
            xml_text = await self._fetch(session, sem, url)
            if xml_text:
                results.extend(
                    self.parse_rss_xml(
                        xml_text,
                        ticker=ticker,
                        source_dataset=source,
                        default_publisher=publisher,
                        should_scrape=should_scrape,
                        parser_type=parser_type,
                    )
                )

        if self.enable_talkmarkets:
            tm_html = await self._fetch(session, sem, TALKMARKETS_TICKER_URL.format(ticker=ticker))
            if tm_html:
                results.extend(self.parse_talkmarkets_html(tm_html, ticker=ticker))

        if self.finnhub_api_key:
            fh_json = await self._fetch(
                session,
                sem,
                FINNHUB_NEWS_URL,
                params={
                    "symbol": ticker,
                    "from": since_utc.strftime("%Y-%m-%d"),
                    "to": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    "token": self.finnhub_api_key,
                },
                as_json=True,
            )
            if isinstance(fh_json, list):
                results.extend(self.parse_finnhub_json(fh_json, ticker=ticker))

        return results

    @staticmethod
    def filter_and_deduplicate(
        articles: list[DiscoveredArticle],
        since_utc: datetime,
    ) -> list[DiscoveredArticle]:
        """Filtra artículos anteriores a `since_utc` y deduplica por `(ticker, url)`."""
        dedup: dict[tuple[str, str], DiscoveredArticle] = {}
        for art in articles:
            if art.published_utc:
                try:
                    dt = datetime.strptime(art.published_utc, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                    if dt < since_utc:
                        continue
                except ValueError:
                    pass

            key = (art.ticker, art.url)
            existing = dedup.get(key)
            if existing is None or (art.should_scrape and not existing.should_scrape):
                dedup[key] = art
        return list(dedup.values())

    async def discover_all(
        self,
        tickers: list[str] | None = None,
        lookback_hours: float = 28.0,
        since_utc: datetime | None = None,
    ) -> list[DiscoveredArticle]:
        """Descubre y deduplica noticias recientes para todos los tickers objetivo."""
        target_tickers = tickers or list(TICKETS.keys())
        cutoff_utc = since_utc or (datetime.now(timezone.utc) - timedelta(hours=lookback_hours))
        if cutoff_utc.tzinfo is None:
            cutoff_utc = cutoff_utc.replace(tzinfo=timezone.utc)

        logger.info(
            f"Iniciando discovery diario para {len(target_tickers)} tickers "
            f"(desde {cutoff_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC)..."
        )
        sem = asyncio.Semaphore(self.max_concurrency)
        async with aiohttp.ClientSession(timeout=self.timeout, headers=DEFAULT_BROWSER_HEADERS) as session:
            per_ticker = await asyncio.gather(
                *(self._discover_ticker(session, sem, t, cutoff_utc) for t in target_tickers)
            )

        raw_all = [art for batch in per_ticker for art in batch]
        cleaned = self.filter_and_deduplicate(raw_all, since_utc=cutoff_utc)
        to_scrape = sum(1 for a in cleaned if a.should_scrape)
        logger.info(
            f"Discovery finalizado: {len(raw_all)} brutos -> {len(cleaned)} únicos "
            f"({to_scrape} para scraper, {len(cleaned) - to_scrape} directos)."
        )
        return cleaned
