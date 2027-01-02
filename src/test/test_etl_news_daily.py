"""Tests unitarios aislados para el módulo simplificado de noticias diarias (RSS + fast_batch)."""

from datetime import datetime, timezone
import json
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pandas as pd
import pytest

from articulos.daily.discovery import (
    DiscoveredArticle,
    NewsDiscoveryAdapter,
    canonicalize_url,
    parse_rss_datetime_to_utc,
)
from articulos.daily.etl_news_daily import (
    BRONZE_COLUMNS,
    DailyNewsETL,
    _async_main,
    _parse_args,
    build_article_scraper_task,
    build_benzinga_index_tasks,
    build_bronze_dataframe,
    extract_benzinga_articles_from_index_rows,
    is_blocked_or_empty_body,
)
from infrastructure.compaction.parquet import ParquetCompactor


def test_canonicalize_url_strips_tracking_params():
    url = "https://finance.yahoo.com/news/jpm-earnings.html/?utm_source=yahoo&.tsrc=rss&id=42"
    assert canonicalize_url(url) == "https://finance.yahoo.com/news/jpm-earnings.html?id=42"


def test_parse_rss_datetime_to_utc():
    dt = parse_rss_datetime_to_utc("Wed, 09 Dec 2026 08:30:00 -0500")
    assert dt == datetime(2026, 12, 9, 13, 30, 0, tzinfo=timezone.utc)
    assert parse_rss_datetime_to_utc("invalid") is None


def test_parse_rss_xml_filters_videos_and_paywalls():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>JPMorgan beats Q4 estimates</title>
        <link>https://finance.yahoo.com/news/jpm-beats-q4.html?.tsrc=rss</link>
        <pubDate>Mon, 14 Dec 2026 13:15:00 +0000</pubDate>
        <description>&lt;p&gt;Strong investment banking fees.&lt;/p&gt;</description>
      </item>
      <item>
        <title>JPM video clip</title>
        <link>https://finance.yahoo.com/video/jpm-clip-123.html</link>
        <pubDate>Mon, 14 Dec 2026 13:20:00 +0000</pubDate>
      </item>
      <item>
        <title>WSJ paywalled note</title>
        <link>https://www.wsj.com/articles/jpm-paywall</link>
        <pubDate>Mon, 14 Dec 2026 13:25:00 +0000</pubDate>
      </item>
    </channel></rss>"""

    arts = NewsDiscoveryAdapter.parse_rss_xml(
        xml,
        ticker="JPM",
        source_dataset="yahoo_rss",
        default_publisher="finance.yahoo.com",
        should_scrape=True,
    )
    assert len(arts) == 2
    assert arts[0].url == "https://finance.yahoo.com/news/jpm-beats-q4.html"
    assert arts[0].should_scrape is True
    assert arts[0].published_utc == "2026-12-14 13:15:00"
    assert arts[0].summary == "Strong investment banking fees."
    assert arts[1].should_scrape is False


def test_parse_finnhub_json():
    fh_items = [
        {
            "headline": "Bank of America raises dividend",
            "url": "https://www.reuters.com/business/bac-dividend",
            "datetime": 1797254400,
            "source": "Reuters",
            "summary": "BofA lifts quarterly payout.",
        }
    ]
    arts = NewsDiscoveryAdapter.parse_finnhub_json(fh_items, ticker="BAC")
    assert len(arts) == 1
    assert arts[0].should_scrape is True
    assert arts[0].publisher == "Reuters"


def test_filter_and_deduplicate_window_and_scrape_priority():
    since = datetime(2026, 12, 13, 14, 0, 0, tzinfo=timezone.utc)
    a_direct = DiscoveredArticle(
        ticker="JPM",
        title="JPMorgan updates guidance",
        url="https://finance.yahoo.com/news/jpm-guidance",
        published_utc="2026-12-14 13:05:00",
        publisher="Yahoo",
        source_dataset="yahoo_rss",
        should_scrape=False,
    )
    a_scrape = DiscoveredArticle(
        ticker="JPM",
        title="JPMorgan updates guidance",
        url="https://finance.yahoo.com/news/jpm-guidance",
        published_utc="2026-12-14 13:05:00",
        publisher="Yahoo",
        source_dataset="yahoo_rss",
        should_scrape=True,
    )
    a_old = DiscoveredArticle(
        ticker="JPM",
        title="Old news",
        url="https://finance.yahoo.com/news/old",
        published_utc="2026-12-10 10:00:00",
        publisher="Yahoo",
        source_dataset="yahoo_rss",
        should_scrape=True,
    )

    deduped = NewsDiscoveryAdapter.filter_and_deduplicate([a_direct, a_scrape, a_old], since_utc=since)
    assert len(deduped) == 1
    assert deduped[0].should_scrape is True


def test_is_blocked_or_empty_body():
    assert is_blocked_or_empty_body("") is True
    assert is_blocked_or_empty_body("Too short text") is True
    assert is_blocked_or_empty_body("Request unsuccessful. Incapsula incident ID: 12345 " + "x" * 120) is True
    assert is_blocked_or_empty_body("JPMorgan Chase reported record quarterly revenue driven by trading. " * 3) is False


def test_build_bronze_dataframe_schema_fallback_and_citi_filter():
    valid_body = "JPMorgan Chase reported strong fourth-quarter earnings led by advisory fees and net interest income. " * 2
    discovered = [
        DiscoveredArticle(
            ticker="JPM",
            title="JPMorgan beats Q4 profit expectations",
            url="https://finance.yahoo.com/news/jpm-q4.html",
            published_utc="2026-12-14 13:30:00",
            publisher="Yahoo Finance",
            source_dataset="yahoo_rss",
            summary="Fallback summary",
            should_scrape=True,
        ),
        DiscoveredArticle(
            ticker="GS",
            title="Goldman Sachs blocked article uses summary",
            url="https://finance.yahoo.com/news/gs-blocked.html",
            published_utc="2026-12-14 13:45:00",
            publisher="Yahoo Finance",
            source_dataset="yahoo_rss",
            summary="Goldman Sachs summary fallback preserved.",
            should_scrape=True,
        ),
        DiscoveredArticle(
            ticker="C",
            title="Unrelated C programming language tutorial",
            url="https://finance.yahoo.com/news/c-lang.html",
            published_utc="2026-12-14 13:50:00",
            publisher="Yahoo Finance",
            source_dataset="yahoo_rss",
            summary="No mention of the bank.",
            should_scrape=False,
        ),
    ]
    scraped = {
        "https://finance.yahoo.com/news/jpm-q4.html": valid_body,
        "https://finance.yahoo.com/news/gs-blocked.html": "Access to this page has been denied " + "x" * 120,
    }

    df = build_bronze_dataframe(discovered, scraped)
    assert list(df.columns) == BRONZE_COLUMNS
    assert len(df) == 2
    jpm_row = df[df["ticker"] == "JPM"].iloc[0]
    gs_row = df[df["ticker"] == "GS"].iloc[0]
    assert jpm_row["market_session"] == "premarket"
    assert bool(jpm_row["has_exact_time"]) is True
    assert "advisory fees" in jpm_row["article"]
    assert gs_row["article"] == "Goldman Sachs summary fallback preserved."
    assert len(jpm_row["record_id"]) == 24


@pytest.mark.asyncio
async def test_daily_news_etl_single_step_run_end_to_end():
    compactor = ParquetCompactor()
    tfm_bucket: dict[str, bytes] = {}
    scraper_bucket: dict[str, bytes] = {}

    storage = AsyncMock()
    storage.save = AsyncMock(side_effect=lambda key, body: tfm_bucket.__setitem__(key, body))
    storage.get = AsyncMock(side_effect=lambda key: tfm_bucket[key])
    storage.close = AsyncMock()

    scraper_storage = AsyncMock()
    scraper_storage.get = AsyncMock(side_effect=lambda key: scraper_bucket[key])
    scraper_storage.close = AsyncMock()

    articles = [
        DiscoveredArticle(
            ticker="JPM",
            title="JPMorgan and Goldman Sachs lead debt issuance",
            url="https://finance.yahoo.com/news/shared-story.html",
            published_utc="2026-12-14 13:15:00",
            publisher="Yahoo Finance",
            source_dataset="yahoo_rss",
            summary="Shared summary",
            should_scrape=True,
        ),
        DiscoveredArticle(
            ticker="GS",
            title="JPMorgan and Goldman Sachs lead debt issuance",
            url="https://finance.yahoo.com/news/shared-story.html",
            published_utc="2026-12-14 13:15:00",
            publisher="Yahoo Finance",
            source_dataset="yahoo_rss",
            summary="Shared summary",
            should_scrape=True,
        ),
        DiscoveredArticle(
            ticker="BAC",
            title="Bank of America headline only from Seeking Alpha",
            url="https://seekingalpha.com/news/bac-1",
            published_utc="2026-12-14 13:20:00",
            publisher="Seeking Alpha",
            source_dataset="seekingalpha_rss",
            summary="",
            should_scrape=False,
        ),
    ]

    discovery = AsyncMock()
    discovery.discover_all = AsyncMock(return_value=articles)

    scraper_parquet_key = "compacted-data/job_id=tfm-news-daily/year=2026/month=12/day=14/part-0000.parquet"
    scraper_rows = [
        {
            "url": "https://finance.yahoo.com/news/shared-story.html",
            "data": json.dumps(
                {
                    "title": ["JPMorgan and Goldman Sachs lead debt issuance"],
                    "body_text": [
                        "JPMorgan Chase and Goldman Sachs led Wall Street investment-grade bond underwriting in December. "
                        * 2
                    ],
                }
            ),
        }
    ]
    scraper_bucket[scraper_parquet_key] = compactor.compact(scraper_rows, compression="ZSTD")

    scraper_client = AsyncMock()
    scraper_client.dispatch_tasks = AsyncMock(
        return_value={"status": "SUCCESS", "run_id": "news-test-01", "run_ids": ["news-test-01"], "accepted_tasks": 1}
    )
    scraper_client.wait_for_run = AsyncMock(
        return_value={
            "run_id": "news-test-01",
            "status": "READY",
            "is_terminal": True,
            "storage": {"parquet_files": [scraper_parquet_key]},
        }
    )

    etl = DailyNewsETL(
        discovery=discovery,
        scraper_client=scraper_client,
        storage=storage,
        scraper_storage=scraper_storage,
        compactor=compactor,
    )

    # Dry-run no toca ni scraper ni R2
    dry = await etl.run(run_id="news-dry", dry_run=True)
    assert dry["status"] == "DRY_RUN"
    assert dry["scrape_tasks_count"] == 1
    assert len(tfm_bucket) == 0

    # Ejecución completa en 1 paso sin Benzinga -> raw/news/news_2026.parquet
    res = await etl.run(
        run_id="news-test-01",
        deadline_seconds=210,
        target_date="2026-12-14",
        enable_benzinga=False,
        poll_interval_s=0.01,
    )
    assert res["status"] == "SUCCESS"
    assert res["scraper_status"] == "READY"
    assert res["rows_new"] == 3
    assert res["rows_saved"] == 3
    assert list(tfm_bucket.keys()) == ["raw/news/news_2026.parquet"]

    # Re-ejecutar el día siguiente con los mismos artículos hace append idempotente sin duplicar
    res2 = await etl.run(
        run_id="news-test-02",
        deadline_seconds=210,
        target_date="2026-12-15",
        enable_benzinga=False,
        poll_interval_s=0.01,
    )
    assert res2["rows_saved"] == 3
    assert res2["bronze_key"] == "raw/news/news_2026.parquet"

    saved_rows = compactor.decompact(tfm_bucket[res["bronze_key"]])
    jpm_saved = next(r for r in saved_rows if r["ticker"] == "JPM")
    assert jpm_saved["is_multisubject"] is True
    assert jpm_saved["ticker_count"] == 2
    assert "investment-grade bond underwriting" in jpm_saved["article"]


def test_google_news_rss_talkmarkets_and_benzinga_index_extraction():
    gnews_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Citigroup expands wealth management - Reuters</title>
        <link>https://news.google.com/rss/articles/CBMi123</link>
        <pubDate>Mon, 14 Dec 2026 13:10:00 GMT</pubDate>
        <source url="https://www.reuters.com">Reuters</source>
      </item>
    </channel></rss>"""
    g_arts = NewsDiscoveryAdapter.parse_rss_xml(
        gnews_xml,
        ticker="C",
        source_dataset="google_news_rss",
        default_publisher="Google News",
        should_scrape=False,
    )
    assert len(g_arts) == 1
    assert g_arts[0].publisher == "Reuters"
    assert g_arts[0].should_scrape is False

    tm_html = '<a href="../article/jpm-rally-2026">JPMorgan Rally Continues Into Year End</a>'
    tm_arts = NewsDiscoveryAdapter.parse_talkmarkets_html(tm_html, ticker="JPM")
    assert len(tm_arts) == 1
    assert tm_arts[0].url == "https://talkmarkets.com/article/jpm-rally-2026"
    assert tm_arts[0].should_scrape is True

    bz_tasks = build_benzinga_index_tasks(["JPM"])
    assert len(bz_tasks) == 1
    assert bz_tasks[0].parser_type == "dynamic_playwright"

    bz_rows = [
        {
            "context": json.dumps({"ticker": "JPM"}),
            "data": json.dumps(
                {
                    "links": [
                        "/markets/options",
                        "https://www.benzinga.com/markets/bank-stocks/26/12/64105255/jpmorgan-raises-guidance",
                    ]
                }
            ),
        }
    ]
    bz_arts = extract_benzinga_articles_from_index_rows(bz_rows)
    assert len(bz_arts) == 1
    assert bz_arts[0].ticker == "JPM"
    assert bz_arts[0].parser_type == "dynamic_playwright"
    assert bz_arts[0].should_scrape is True


def test_build_article_scraper_task_selects_domain_config():
    art = DiscoveredArticle(
        ticker="JPM",
        title="Test",
        url="https://www.nasdaq.com/articles/123",
        published_utc="2026-12-14 13:00:00",
        publisher="Nasdaq",
        source_dataset="nasdaq_rss",
        should_scrape=True,
        parser_type="dynamic_playwright",
    )
    task = build_article_scraper_task(art)
    assert task.parser_type == "dynamic_playwright"
    assert task.fixed_sleep_s == 3.0
    assert task.exclude_selectors is None


def test_discovery_helpers_edge_cases():
    assert canonicalize_url("") == ""
    assert canonicalize_url("not-a-url") == "not-a-url"
    assert parse_rss_datetime_to_utc(None) is None
    assert parse_rss_datetime_to_utc("") is None
    assert parse_rss_datetime_to_utc("2026-12-14T13:15:00Z") == datetime(2026, 12, 14, 13, 15, 0, tzinfo=timezone.utc)
    assert parse_rss_datetime_to_utc("2026-12-14T13:15:00") == datetime(2026, 12, 14, 13, 15, 0, tzinfo=timezone.utc)

    # XML inválido devuelve lista vacía sin lanzar
    assert NewsDiscoveryAdapter.parse_rss_xml("<broken><xml", "JPM", "yahoo_rss", "Yahoo", True) == []

    # _google_news_query y _rss_feeds
    adapter = NewsDiscoveryAdapter(
        finnhub_api_key="k",
        scrape_nasdaq_body=True,
        enable_seekingalpha_rss=True,
        enable_google_news_rss=True,
    )
    assert "Citigroup" in adapter._google_news_query("C")
    assert "JPM+stock" in adapter._google_news_query("JPM")
    feeds = adapter._rss_feeds("JPM")
    assert [f[0] for f in feeds] == ["yahoo_rss", "nasdaq_rss", "seekingalpha_rss", "google_news_rss"]
    assert feeds[1][3] is True and feeds[1][4] == "dynamic_playwright"

    # parse_talkmarkets_html filtra cortos/duplicados y respeta max_links
    tm_html = (
        '<a href="/article/short">Short</a>'
        '<a href="/article/a-1">First Valid TalkMarkets Article Title</a>'
        '<a href="/article/a-1">Duplicate First Valid TalkMarkets Article</a>'
        '<a href="/article/a-2">Second Valid TalkMarkets Article Title</a>'
    )
    tm_arts = NewsDiscoveryAdapter.parse_talkmarkets_html(tm_html, "JPM", max_links=1)
    assert len(tm_arts) == 1

    # parse_finnhub_json omite elementos vacíos o vídeos
    fh = NewsDiscoveryAdapter.parse_finnhub_json(
        [
            {"headline": "", "url": "https://reuters.com/1"},
            {"headline": "Video", "url": "https://reuters.com/video/1"},
        ],
        "JPM",
    )
    assert fh == []

    # filter_and_deduplicate tolera fecha inválida
    bad_art = DiscoveredArticle("JPM", "Bad date", "https://reuters.com/x", "invalid-dt", "Reuters", "yahoo_rss")
    assert len(NewsDiscoveryAdapter.filter_and_deduplicate([bad_art], datetime(2026, 1, 1, tzinfo=timezone.utc))) == 1


@pytest.mark.asyncio
async def test_discovery_fetch_and_discover_all_end_to_end():
    adapter = NewsDiscoveryAdapter(
        finnhub_api_key="test-key",
        enable_seekingalpha_rss=False,
        enable_google_news_rss=False,
        enable_talkmarkets=True,
    )

    def _cm(resp):
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=resp)
        cm.__aexit__ = AsyncMock(return_value=None)
        return cm

    sem = __import__("asyncio").Semaphore(2)
    mock_session = MagicMock()

    resp_text = AsyncMock(status=200)
    resp_text.text = AsyncMock(return_value="hello")
    resp_json = AsyncMock(status=200)
    resp_json.json = AsyncMock(return_value=[{"ok": True}])
    resp_500 = AsyncMock(status=500)

    mock_session.get.side_effect = [_cm(resp_text), _cm(resp_json), _cm(resp_500)]
    assert await adapter._fetch(mock_session, sem, "https://example.com/1") == "hello"
    assert await adapter._fetch(mock_session, sem, "https://example.com/2", as_json=True) == [{"ok": True}]
    assert await adapter._fetch(mock_session, sem, "https://example.com/3") is None

    mock_session.get.side_effect = aiohttp.ClientError("network down")
    assert await adapter._fetch(mock_session, sem, "https://example.com/4") is None

    # discover_all completo con _fetch mockeado (RSS + TalkMarkets + Finnhub)
    rss_xml = """<?xml version="1.0"?><rss version="2.0"><channel><item>
        <title>JPMorgan RSS story</title>
        <link>https://finance.yahoo.com/news/jpm-rss-1</link>
        <pubDate>Mon, 14 Dec 2026 13:15:00 +0000</pubDate>
    </item></channel></rss>"""
    tm_html = '<a href="/article/jpm-tm-1">JPMorgan TalkMarkets Analysis Story</a>'
    fh_json = [
        {
            "headline": "JPMorgan Finnhub story",
            "url": "https://www.reuters.com/jpm-fh-1",
            "datetime": 1797254400,
            "source": "Reuters",
            "summary": "Summary",
        }
    ]

    async def _fake_fetch(_session, _sem, url, params=None, as_json=False):
        if as_json:
            return fh_json
        if "talkmarkets" in url:
            return tm_html
        return rss_xml

    with patch.object(adapter, "_fetch", side_effect=_fake_fetch):
        found = await adapter.discover_all(
            tickers=["JPM"],
            since_utc=datetime(2026, 12, 13, 0, 0, 0),  # naive datetime cubre conversión a UTC
        )
    assert len(found) == 3


def test_etl_news_daily_edge_cases_benzinga_bronze_and_merge():
    # extract_benzinga_articles_from_index_rows con JSON inválido, sin ticker, str link y max_per_ticker
    rows = [
        {"context": "{bad-json", "data": "{}"},
        {
            "context": json.dumps({"ticker": "JPM"}),
            "data": "{bad-json",
        },
        {
            "context": json.dumps({"ticker": "JPM"}),
            "data": json.dumps(
                {
                    "links": "https://www.benzinga.com/markets/bank-stocks/26/12/64105255/jpmorgan-single-link"
                }
            ),
        },
        {
            "context": json.dumps({"ticker": "GS"}),
            "data": json.dumps(
                {
                    "links": [
                        "https://www.benzinga.com/markets/bank-stocks/26/12/64105256/gs-link-one",
                        "https://www.benzinga.com/markets/bank-stocks/26/12/64105257/gs-link-two",
                    ]
                }
            ),
        },
    ]
    extracted = extract_benzinga_articles_from_index_rows(rows, max_per_ticker=1)
    assert len(extracted) == 2
    assert {a.ticker for a in extracted} == {"JPM", "GS"}

    # build_bronze_dataframe vacío y filtro total de ruido Citi
    assert build_bronze_dataframe([], {}).empty
    citi_noise = [
        DiscoveredArticle("C", "C language guide", "https://example.com/c", "2026-12-14 13:00:00", "Blog", "yahoo_rss")
    ]
    assert build_bronze_dataframe(citi_noise, {}).empty

    # merge_yearly_bronze con new_df vacío conserva existentes
    existing = [
        {col: ("2026-12-14 13:00:00" if col == "datetime" else "val") for col in BRONZE_COLUMNS}
    ]
    merged = DailyNewsETL.merge_yearly_bronze(existing, pd.DataFrame(columns=BRONZE_COLUMNS))
    assert len(merged) == 1


@pytest.mark.asyncio
async def test_daily_news_etl_benzinga_corrupt_records_close_and_cli(monkeypatch: pytest.MonkeyPatch):
    compactor = ParquetCompactor()
    tfm_bucket: dict[str, bytes] = {}
    scraper_bucket: dict[str, bytes] = {}

    storage = AsyncMock()
    storage.save = AsyncMock(side_effect=lambda key, body: tfm_bucket.__setitem__(key, body))
    storage.get = AsyncMock(side_effect=lambda key: tfm_bucket[key])
    storage.close = AsyncMock()

    scraper_storage = AsyncMock()
    scraper_storage.get = AsyncMock(side_effect=lambda key: scraper_bucket[key])
    scraper_storage.close = AsyncMock()

    bz_idx_key = "compacted-data/job_id=tfm-news-daily-benzinga-idx/part-0.parquet"
    scraper_bucket[bz_idx_key] = compactor.compact(
        [
            {
                "context": json.dumps({"ticker": "JPM"}),
                "data": json.dumps(
                    {"links": ["https://www.benzinga.com/markets/bank-stocks/26/12/64105299/jpmorgan-outlook"]}
                ),
            }
        ],
        compression="ZSTD",
    )

    body_key = "compacted-data/job_id=tfm-news-daily/part-0.parquet"
    scraper_bucket[body_key] = compactor.compact(
        [
            {"url": "", "context": "{bad", "data": "{bad"},
            {"url": "https://example.com/non-dict", "context": "{}", "data": json.dumps(["not", "a", "dict"])},
            {
                "url": "https://www.benzinga.com/markets/bank-stocks/26/12/64105299/jpmorgan-outlook",
                "context": "{}",
                "data": json.dumps(
                    {
                        "title": ["JPMorgan Official Outlook"],
                        "body_text": ["JPMorgan Chase issued updated guidance for 2027 trading and lending. " * 3],
                    }
                ),
            },
        ],
        compression="ZSTD",
    )

    discovery = AsyncMock()
    discovery.discover_all = AsyncMock(return_value=[])

    scraper_client = AsyncMock()
    scraper_client.dispatch_tasks = AsyncMock(return_value={"status": "SUCCESS"})
    scraper_client.wait_for_run = AsyncMock(
        side_effect=[
            {"status": "READY", "storage": {"parquet_files": [bz_idx_key]}},
            {"status": "READY", "storage": {"parquet_files": [body_key]}},
        ]
    )

    etl = DailyNewsETL(
        discovery=discovery,
        scraper_client=scraper_client,
        storage=storage,
        scraper_storage=scraper_storage,
        compactor=compactor,
    )
    res = await etl.run(
        tickers=["JPM"],
        run_id="news-bz-1",
        target_date="2026-12-14",
        enable_benzinga=True,
        poll_interval_s=0.01,
    )
    assert res["status"] == "SUCCESS"
    assert res["rows_saved"] == 1
    await etl.close()
    storage.close.assert_awaited_once()
    scraper_storage.close.assert_awaited_once()

    # CLI _parse_args y _async_main
    monkeypatch.setattr("sys.argv", ["etl_news_daily", "--dry-run", "--no-benzinga"])
    args = _parse_args()
    assert args.dry_run is True and args.no_benzinga is True

    fake_etl = MagicMock()
    fake_etl.run = AsyncMock(return_value={"status": "DRY_RUN"})
    fake_etl.close = AsyncMock()
    with patch("articulos.daily.etl_news_daily.DailyNewsETL", return_value=fake_etl):
        await _async_main(args)
    fake_etl.run.assert_awaited_once()
    fake_etl.close.assert_awaited_once()
