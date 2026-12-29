"""Tests unitarios aislados para el backfill histórico anual de noticias (Finnhub + Batch)."""

from dataclasses import asdict
import json
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from articulos.daily.backfill_news import (
    NewsBackfillETL,
    _async_main,
    _google_news_window_query,
    _parse_args,
    build_date_windows,
)
from articulos.daily.discovery import DiscoveredArticle
from infrastructure.compaction.parquet import ParquetCompactor


def test_build_date_windows():
    windows = build_date_windows("2026-01-01", "2026-01-16", step_days=7)
    assert windows == [
        ("2026-01-01", "2026-01-07"),
        ("2026-01-08", "2026-01-14"),
        ("2026-01-15", "2026-01-16"),
    ]
    with pytest.raises(ValueError):
        build_date_windows("2026-02-01", "2026-01-01")


@pytest.mark.asyncio
async def test_backfill_dispatch_and_consolidate_with_finnhub_redirect():
    compactor = ParquetCompactor()
    tfm_bucket: dict[str, bytes] = {}
    scraper_bucket: dict[str, bytes] = {}

    storage = AsyncMock()
    storage.save = AsyncMock(side_effect=lambda key, body: tfm_bucket.__setitem__(key, body))
    storage.get = AsyncMock(side_effect=lambda key: tfm_bucket[key])
    storage.close = AsyncMock()

    scraper_storage = AsyncMock()
    scraper_storage.list_keys = AsyncMock(side_effect=lambda prefix: [k for k in scraper_bucket if k.startswith(prefix)])
    scraper_storage.get = AsyncMock(side_effect=lambda key: scraper_bucket[key])
    scraper_storage.close = AsyncMock()

    # Simular checkpoint descubierto en Paso 1
    discovered = [
        DiscoveredArticle(
            ticker="JPM",
            title="JPMorgan Q1 profit beats forecasts",
            url="https://finnhub.io/api/news?id=abc123",
            published_utc="2026-04-15 12:30:00",
            publisher="Reuters",
            source_dataset="finnhub_api",
            summary="Fallback summary JPM.",
            should_scrape=True,
            parser_type="static_css",
        ),
        DiscoveredArticle(
            ticker="GS",
            title="Goldman Sachs expands credit desk",
            url="https://news.google.com/rss/articles/CBMi999",
            published_utc="2026-04-15 13:00:00",
            publisher="Bloomberg",
            source_dataset="google_news_rss",
            summary="",
            should_scrape=False,
            parser_type="static_css",
        ),
    ]
    ckpt_key = NewsBackfillETL.checkpoint_key(2026)
    tfm_bucket[ckpt_key] = compactor.compact([asdict(a) for a in discovered], compression="ZSTD")

    scraper_client = AsyncMock()
    scraper_client.dispatch_tasks = AsyncMock(
        return_value={"status": "SUCCESS", "total_tasks": 1, "accepted_tasks": 1}
    )

    etl = NewsBackfillETL(
        finnhub_api_key="test-key",
        scraper_client=scraper_client,
        storage=storage,
        scraper_storage=scraper_storage,
        compactor=compactor,
    )

    # Paso 2: dispatch en modo batch
    d_res = await etl.dispatch(year=2026, batch_size=50)
    assert d_res["unique_urls_dispatched"] == 1
    assert d_res["job_id"] == "tfm-news-backfill-2026"
    call_kwargs = scraper_client.dispatch_tasks.call_args.kwargs
    assert call_kwargs["execution_mode"] == "batch"
    assert call_kwargs["tasks"][0].context["original_url"] == "https://finnhub.io/api/news?id=abc123"

    # Simular Parquet compactado del scraper donde la URL final cambió por redirect 302
    part_key = "compacted-data/job_id=tfm-news-backfill-2026/year=2026/month=12/day=29/part-0000.parquet"
    scraper_rows = [
        {
            "url": "https://www.reuters.com/business/finance/jpmorgan-q1-profit-beats-2026-04-15",
            "context": json.dumps({"original_url": "https://finnhub.io/api/news?id=abc123", "ticker": "JPM"}),
            "data": json.dumps(
                {
                    "title": ["JPMorgan Q1 profit beats forecasts"],
                    "body_text": [
                        "JPMorgan Chase posted first-quarter net income above Wall Street consensus on strong trading. "
                        * 2
                    ],
                }
            ),
        }
    ]
    scraper_bucket[part_key] = compactor.compact(scraper_rows, compression="ZSTD")

    # Paso 3: consolidate -> raw/news/news_2026.parquet
    c_res = await etl.consolidate(year=2026)
    assert c_res["bronze_key"] == "raw/news/news_2026.parquet"
    assert c_res["rows_saved"] == 2
    assert c_res["scraped_urls_loaded"] >= 1

    saved = compactor.decompact(tfm_bucket["raw/news/news_2026.parquet"])
    jpm = next(r for r in saved if r["ticker"] == "JPM")
    assert "above Wall Street consensus" in jpm["article"]


@pytest.mark.asyncio
async def test_google_window_retries_on_429_and_succeeds():
    etl = NewsBackfillETL(finnhub_api_key="test-key")

    resp_429 = AsyncMock()
    resp_429.status = 429

    resp_ok = AsyncMock()
    resp_ok.status = 200
    resp_ok.text = AsyncMock(
        return_value="""<?xml version="1.0"?>
        <rss version="2.0"><channel><item>
          <title>JPMorgan launches new fund</title>
          <link>https://news.google.com/rss/articles/CBMi1</link>
          <pubDate>Thu, 05 Mar 2026 12:00:00 GMT</pubDate>
          <source>Reuters</source>
        </item></channel></rss>"""
    )

    cm1, cm2 = MagicMock(), MagicMock()
    cm1.__aenter__, cm1.__aexit__ = AsyncMock(return_value=resp_429), AsyncMock(return_value=None)
    cm2.__aenter__, cm2.__aexit__ = AsyncMock(return_value=resp_ok), AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get.side_effect = [cm1, cm2]

    with patch("asyncio.sleep", new=AsyncMock()):
        arts = await etl._fetch_google_window(mock_session, "JPM", "2026-03-05", "2026-03-11")

    assert len(arts) == 1
    assert arts[0].publisher == "Reuters"
    assert mock_session.get.call_count == 2


@pytest.mark.asyncio
async def test_backfill_dispatch_excludes_blocked_publishers_and_resumes():
    compactor = ParquetCompactor()
    tfm_bucket: dict[str, bytes] = {}
    scraper_bucket: dict[str, bytes] = {}

    storage = AsyncMock()
    storage.get = AsyncMock(side_effect=lambda key: tfm_bucket[key])
    storage.close = AsyncMock()

    scraper_storage = AsyncMock()
    scraper_storage.list_keys = AsyncMock(side_effect=lambda prefix: [k for k in scraper_bucket if k.startswith(prefix)])
    scraper_storage.get = AsyncMock(side_effect=lambda key: scraper_bucket[key])
    scraper_storage.close = AsyncMock()

    discovered = [
        DiscoveredArticle("JPM", "Already done", "https://finnhub.io/api/news?id=1", "2026-01-05 12:00:00", "Yahoo", "finnhub_api", "", True),
        DiscoveredArticle("JPM", "New Yahoo", "https://finnhub.io/api/news?id=2", "2026-01-05 12:05:00", "Yahoo", "finnhub_api", "", True),
        DiscoveredArticle("JPM", "Blocked SA", "https://finnhub.io/api/news?id=3", "2026-01-05 12:10:00", "SeekingAlpha", "finnhub_api", "", True),
        DiscoveredArticle("JPM", "Blocked BZ", "https://finnhub.io/api/news?id=4", "2026-01-05 12:15:00", "Benzinga", "finnhub_api", "", True),
    ]
    tfm_bucket[NewsBackfillETL.checkpoint_key(2026)] = compactor.compact([asdict(a) for a in discovered], compression="ZSTD")
    scraper_bucket["compacted-data/job_id=tfm-news-backfill-2026/part-0.parquet"] = compactor.compact(
        [{"url": "https://finance.yahoo.com/a", "context": json.dumps({"original_url": "https://finnhub.io/api/news?id=1"}), "data": json.dumps({"body_text": "Long enough body " * 10})}],
        compression="ZSTD",
    )

    scraper_client = AsyncMock()
    scraper_client.dispatch_tasks = AsyncMock(return_value={"status": "SUCCESS", "accepted_tasks": 1})

    etl = NewsBackfillETL(
        finnhub_api_key="test-key",
        scraper_client=scraper_client,
        storage=storage,
        scraper_storage=scraper_storage,
        compactor=compactor,
    )
    res = await etl.dispatch(year=2026, resume=True, exclude_blocked_publishers=True)
    assert res["unique_urls_dispatched"] == 2
    assert res["skipped_blocked_publishers"] == 1
    assert res["skipped_already_scraped"] == 1
    dispatched_tasks = scraper_client.dispatch_tasks.call_args.kwargs["tasks"]
    by_url = {t.url: t for t in dispatched_tasks}
    assert by_url["https://finnhub.io/api/news?id=2"].parser_type == "static_css"
    assert by_url["https://finnhub.io/api/news?id=4"].parser_type == "dynamic_playwright"


def test_google_news_window_query_short_and_long_ticker():
    q_c = _google_news_window_query("C", "2026-01-01", "2026-01-07")
    q_jpm = _google_news_window_query("JPM", "2026-01-01", "2026-01-07")
    assert "Citigroup" in q_c
    assert "after%3A2026-01-01" in q_c
    assert "before%3A2026-01-08" in q_c
    assert "JPM+stock" in q_jpm


@pytest.mark.asyncio
async def test_fetch_finnhub_window_handles_200_429_500_and_errors():
    etl = NewsBackfillETL(finnhub_api_key="test-key")

    def _cm(resp):
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=resp)
        cm.__aexit__ = AsyncMock(return_value=None)
        return cm

    # 429 -> 200 OK
    resp_429 = AsyncMock(status=429)
    resp_ok = AsyncMock(status=200)
    resp_ok.json = AsyncMock(
        return_value=[
            {
                "headline": "JPMorgan Q2 update",
                "url": "https://www.reuters.com/jpm-q2",
                "datetime": 1775000000,
                "source": "Reuters",
                "summary": "Summary",
            }
        ]
    )
    mock_session = MagicMock()
    mock_session.get.side_effect = [_cm(resp_429), _cm(resp_ok)]

    with patch("asyncio.sleep", new=AsyncMock()):
        arts = await etl._fetch_finnhub_window(mock_session, "JPM", "2026-04-01", "2026-04-07")
    assert len(arts) == 1
    assert arts[0].publisher == "Reuters"

    # HTTP 500 -> []
    resp_500 = AsyncMock(status=500)
    mock_session.get.side_effect = [_cm(resp_500)]
    arts_500 = await etl._fetch_finnhub_window(mock_session, "JPM", "2026-04-01", "2026-04-07")
    assert arts_500 == []

    # ClientError en los 3 intentos -> []
    mock_session.get.side_effect = aiohttp.ClientError("boom")
    with patch("asyncio.sleep", new=AsyncMock()):
        arts_err = await etl._fetch_finnhub_window(mock_session, "JPM", "2026-04-01", "2026-04-07")
    assert arts_err == []


@pytest.mark.asyncio
async def test_fetch_google_window_handles_500_and_client_error():
    etl = NewsBackfillETL(finnhub_api_key="test-key")

    cm_500 = MagicMock()
    cm_500.__aenter__ = AsyncMock(return_value=AsyncMock(status=500))
    cm_500.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get.side_effect = [cm_500]
    assert await etl._fetch_google_window(mock_session, "JPM", "2026-03-01", "2026-03-07") == []

    mock_session.get.side_effect = aiohttp.ClientError("timeout")
    with patch("asyncio.sleep", new=AsyncMock()):
        assert await etl._fetch_google_window(mock_session, "JPM", "2026-03-01", "2026-03-07") == []


@pytest.mark.asyncio
async def test_backfill_discover_saves_checkpoint_and_validates_key():
    compactor = ParquetCompactor()
    tfm_bucket: dict[str, bytes] = {}
    storage = AsyncMock()
    storage.save = AsyncMock(side_effect=lambda key, body: tfm_bucket.__setitem__(key, body))
    storage.close = AsyncMock()
    scraper_storage = AsyncMock()
    scraper_storage.close = AsyncMock()

    etl_no_key = NewsBackfillETL(
        finnhub_api_key="",
        scraper_client=AsyncMock(),
        storage=storage,
        scraper_storage=scraper_storage,
        compactor=compactor,
    )
    with pytest.raises(ValueError, match="FINNHUB_API_KEY"):
        await etl_no_key.discover("2026-01-01", "2026-01-07")

    etl = NewsBackfillETL(
        finnhub_api_key="test-key",
        scraper_client=AsyncMock(),
        storage=storage,
        scraper_storage=scraper_storage,
        compactor=compactor,
        finnhub_delay_s=0.01,
        google_delay_s=0.01,
    )

    fh_articles = [
        DiscoveredArticle("JPM", "In range", "https://reuters.com/in", "2026-01-03 12:00:00", "Reuters", "finnhub_api", "s", True),
        DiscoveredArticle("JPM", "After end", "https://reuters.com/after", "2026-02-01 12:00:00", "Reuters", "finnhub_api", "s", True),
        DiscoveredArticle("JPM", "Bad date", "https://reuters.com/bad", "not-a-date", "Reuters", "finnhub_api", "s", True),
    ]
    g_articles = [
        DiscoveredArticle("JPM", "Google headline", "https://news.google.com/1", "2026-01-04 10:00:00", "Reuters", "google_news_rss", "", False),
    ]

    with (
        patch.object(etl, "_fetch_finnhub_window", new=AsyncMock(return_value=fh_articles)),
        patch.object(etl, "_fetch_google_window", new=AsyncMock(return_value=g_articles)),
        patch("asyncio.sleep", new=AsyncMock()),
    ):
        res = await etl.discover(
            start_date="2026-01-01",
            end_date="2026-01-07",
            tickers=["JPM"],
            step_days=7,
            include_google_news=True,
            year=2026,
        )

    assert res["status"] == "SUCCESS"
    assert res["discovered_count"] == 3
    assert res["scrapeable_rows"] == 2
    assert NewsBackfillETL.checkpoint_key(2026) in tfm_bucket

    await etl.close()
    storage.close.assert_awaited_once()
    scraper_storage.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_backfill_dispatch_max_urls_and_empty_resume():
    compactor = ParquetCompactor()
    tfm_bucket: dict[str, bytes] = {}
    storage = AsyncMock()
    storage.get = AsyncMock(side_effect=lambda key: tfm_bucket[key])
    storage.close = AsyncMock()

    scraper_storage = AsyncMock()
    scraper_storage.list_keys = AsyncMock(return_value=[])
    scraper_storage.close = AsyncMock()

    discovered = [
        DiscoveredArticle("JPM", "One", "https://finnhub.io/api/news?id=10", "2026-01-05 12:00:00", "Yahoo", "finnhub_api", "", True),
        DiscoveredArticle("JPM", "Two", "https://finnhub.io/api/news?id=11", "2026-01-05 12:05:00", "Yahoo", "finnhub_api", "", True),
    ]
    tfm_bucket[NewsBackfillETL.checkpoint_key(2026)] = compactor.compact([asdict(a) for a in discovered], compression="ZSTD")

    scraper_client = AsyncMock()
    scraper_client.dispatch_tasks = AsyncMock(return_value={"status": "SUCCESS", "accepted_tasks": 1})

    etl = NewsBackfillETL(
        finnhub_api_key="test-key",
        scraper_client=scraper_client,
        storage=storage,
        scraper_storage=scraper_storage,
        compactor=compactor,
    )
    res = await etl.dispatch(year=2026, max_urls=1, resume=True)
    assert res["unique_urls_dispatched"] == 1
    assert res["skipped_already_scraped"] == 0


@pytest.mark.asyncio
async def test_backfill_cli_parse_args_and_async_main(monkeypatch: pytest.MonkeyPatch):
    for step in ("discover", "dispatch", "consolidate"):
        monkeypatch.setattr("sys.argv", ["backfill_news", "--step", step, "--year", "2026"])
        args = _parse_args()
        assert args.step == step

        fake_etl = MagicMock()
        fake_etl.discover = AsyncMock(return_value={"status": "SUCCESS"})
        fake_etl.dispatch = AsyncMock(return_value={"status": "SUCCESS"})
        fake_etl.consolidate = AsyncMock(return_value={"status": "SUCCESS"})
        fake_etl.close = AsyncMock()

        with patch("articulos.daily.backfill_news.NewsBackfillETL", return_value=fake_etl):
            await _async_main(args)

        getattr(fake_etl, step).assert_awaited_once()
        fake_etl.close.assert_awaited_once()
