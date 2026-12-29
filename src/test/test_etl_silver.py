"""Tests de integración/orquestación para el pipeline ETL Silver (src/articulos/etl_silver.py)."""

from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import pandas as pd
import pytest

from articulos.etl_silver import (
    COLUMNAS_DESCARTAR_SILVER,
    cargar_sesiones_nyse,
    normalizar_timestamps_silver_noticias,
    process_data,
    resolver_modo_ejecucion,
    transformar_a_silver_realtime,
)
from articulos.models.sentiment import preparar_entradas_sentimiento
from gold.etl_gold import mapear_eventos_a_sesion
from infrastructure.compaction.parquet import ParquetCompactor


def test_resolver_modo_ejecucion_lambda_vs_local(monkeypatch):
    """Verifica cambio automático a realtime en AWS Lambda y batch en local."""
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    monkeypatch.delenv("LAMBDA_TASK_ROOT", raising=False)
    assert resolver_modo_ejecucion("auto") == "batch"
    assert resolver_modo_ejecucion("realtime") == "realtime"

    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "tfm-daily-inference")
    assert resolver_modo_ejecucion("auto") == "realtime"


def test_transformar_a_silver_realtime_poda_ruido_y_enriquece():
    """Verifica poda de is_ruido=True, poda de columnas crudas, trazabilidad y sentimiento realtime."""
    raw_records = [
        {
            "ticker": "JPM",
            "date": "2023-04-14 08:00:00",
            "title": "JPMorgan Q1 profit surges on net interest income",
            "article": "JPMorgan Chase beat analyst estimates easily.",
            "text": "full raw text",
            "publisher": "Reuters",
            "url": "https://example.com/1",
            "source_dataset": "fnspid",
        },
        {
            "ticker": "BAC",
            "date": "2023-04-14 09:00:00",
            "title": "Random unrelated lifestyle piece",
            "article": "Nothing about banking here.",
            "text": "full noise text",
            "publisher": "Other",
            "url": "https://example.com/2",
            "source_dataset": "fnspid",
        },
    ]

    mock_cat = MagicMock()
    mock_cat.clasificar_dataset.side_effect = lambda recs, **kw: [
        {**recs[0], "process_text": "JPMorgan Chase beat analyst estimates easily.", "category": "earnings", "confianza": 82.0, "is_ruido": False},
        {**recs[1], "process_text": "Nothing about banking here.", "category": "ruido", "confianza": 15.0, "is_ruido": True},
    ]

    mock_engine = MagicMock()
    mock_engine.model = "claude-haiku-5-5"
    mock_engine.prompt_version = "v1_en"

    def fake_realtime(entradas, batch_size=10):
        return {
            e.input_hash: {
                "input_hash": e.input_hash,
                "sentiment_label": 1,
                "sentiment_score": 0.9,
                "p_pos": 0.92,
                "p_neg": 0.02,
                "p_neu": 0.06,
                "sentiment_motivo": "Strong NII beat",
                "sentiment_model": "claude-haiku-5-5",
                "sentiment_prompt_ver": "v1_en",
            }
            for e in entradas
        }

    mock_engine.clasificar_realtime.side_effect = fake_realtime

    silver_rows, cache = transformar_a_silver_realtime(
        raw_records,
        nyse_sessions={date(2023, 4, 14)},
        categorizador=mock_cat,
        engine=mock_engine,
    )

    assert len(silver_rows) == 1
    row = silver_rows[0]
    for col in COLUMNAS_DESCARTAR_SILVER:
        assert col not in row
    assert len(row["record_id"]) == 24
    assert len(row["input_hash"]) == 64
    assert row["sentiment_label"] == 1
    assert row["sentiment_score"] == 0.9
    assert len(cache) == 1


@pytest.mark.asyncio
async def test_process_data_batch_dry_run_y_end_to_end(tmp_path):
    """Verifica dry-run sin llamadas API y orquestación completa categorizador -> sentimientos -> R2."""
    raw_records = [
        {
            "record_id": "abc123456789012345678901",
            "ticker": "C",
            "company_name": "Citigroup Inc.",
            "date": "2023-05-01 10:00:00",
            "title": "Citigroup expands wealth management",
            "article": "Citigroup announced new wealth advisors.",
            "text": "dropped",
            "publisher": "Reuters",
            "url": "https://example.com/c",
            "source_dataset": "fnspid",
        }
    ]
    classified = [
        {**raw_records[0], "process_text": "Citigroup announced new wealth advisors.", "category": "m&a", "confianza": 71.0, "is_ruido": False}
    ]

    real_compactor = ParquetCompactor()
    raw_bytes = real_compactor.compact(raw_records)

    mock_repo = MagicMock()
    mock_repo.bucket_name = "test-bucket"
    mock_repo.save = AsyncMock()
    mock_repo.close = AsyncMock()

    mock_cat = MagicMock()
    mock_cat.clasificar_dataset.side_effect = lambda recs, **kw: [
        {**recs[0], "process_text": "Citigroup announced new wealth advisors.", "category": "m&a", "confianza": 71.0, "is_ruido": False}
    ]

    mock_engine = MagicMock()
    mock_engine.model = "claude-haiku-5-5"
    mock_engine.prompt_version = "v1_en"
    mock_engine.construir_batch_requests.return_value = ([{"custom_id": "chunk_00000", "params": {}}], {"chunk_00000": ["h1"]})
    mock_engine.enviar_batch.return_value = {"id": "msgbatch_test_1"}
    mock_engine.consultar_batch.return_value = {"processing_status": "ended", "results_url": "https://mock/res"}

    def fake_download(url, cmap):
        _, unicas = preparar_entradas_sentimiento(classified)
        h = next(iter(unicas.keys()))
        return ({h: {"input_hash": h, "sentiment_label": 1, "sentiment_score": 0.6, "p_pos": 0.7, "p_neg": 0.1, "p_neu": 0.2, "sentiment_motivo": "Expansion", "sentiment_model": "claude-haiku-5-5", "sentiment_prompt_ver": "v1_en"}}, 1, 0)

    mock_engine.descargar_resultados_batch.side_effect = fake_download

    # 1. Dry-run: categoriza, siembra cat_cache + checkpoint en R2 y no llama a enviar_batch
    mock_repo.get = AsyncMock(side_effect=[RuntimeError("no sent cache"), RuntimeError("no cat cache"), raw_bytes])
    with patch("shared.parquet_cache.get_compactor", return_value=real_compactor), \
         patch("shared.parquet_cache.get_storage_repository", return_value=mock_repo), \
         patch("articulos.etl_categorizador.get_compactor", return_value=real_compactor), \
         patch("articulos.etl_categorizador.get_storage_repository", return_value=mock_repo), \
         patch("articulos.etl_categorizador.CategorizadorArticulos", return_value=mock_cat), \
         patch("articulos.etl_sentimientos.AnthropicSentimentEngine", return_value=mock_engine):
        summary_dry = await process_data(
            mode="batch",
            dry_run=True,
            local_backup_path=tmp_path / "out.parquet",
            local_cache_path=tmp_path / "cache.parquet",
            local_cat_cache_path=tmp_path / "cat_cache.parquet",
            checkpoint_path=tmp_path / "ckpt.parquet",
            batch_state_path=tmp_path / "state.json",
        )
    assert summary_dry["pendientes"] == 1
    assert (tmp_path / "cat_cache.parquet").exists()
    assert (tmp_path / "ckpt.parquet").exists()
    mock_engine.enviar_batch.assert_not_called()

    stocks_bytes = real_compactor.compact([{"session_date": date(2023, 5, 1), "ticker": "C"}])
    # 2. Ejecución all: reutiliza cat_cache sin re-ejecutar CategorizadorArticulos y carga calendario NYSE desde R2
    mock_repo.get = AsyncMock(side_effect=[RuntimeError("no sent cache"), raw_bytes, stocks_bytes])
    with patch("shared.parquet_cache.get_compactor", return_value=real_compactor), \
         patch("shared.parquet_cache.get_storage_repository", return_value=mock_repo), \
         patch("articulos.etl_categorizador.get_compactor", return_value=real_compactor), \
         patch("articulos.etl_categorizador.get_storage_repository", return_value=mock_repo), \
         patch("articulos.etl_silver.get_compactor", return_value=real_compactor), \
         patch("articulos.etl_silver.get_storage_repository", return_value=mock_repo), \
         patch("articulos.etl_categorizador.CategorizadorArticulos", return_value=mock_cat) as mock_cat_cls, \
         patch("articulos.etl_sentimientos.AnthropicSentimentEngine", return_value=mock_engine):
        summary_all = await process_data(
            mode="batch",
            step="all",
            wait=True,
            poll_interval_s=0,
            local_backup_path=tmp_path / "out.parquet",
            local_cache_path=tmp_path / "cache.parquet",
            local_cat_cache_path=tmp_path / "cat_cache.parquet",
            checkpoint_path=tmp_path / "ckpt.parquet",
            batch_state_path=tmp_path / "state.json",
        )
    assert summary_all["rows"] == 1
    assert summary_all["batch_id"] == "msgbatch_test_1"
    mock_cat_cls.assert_not_called()
    assert (tmp_path / "out.parquet").exists()
    assert (tmp_path / "cache.parquet").exists()
    assert mock_repo.save.await_count == 5  # (cat_cache + ckpt_r2) + (ckpt_r2 + sent_cache + silver final)


def test_normalizar_timestamps_silver_noticias_nyse_vs_fin_semana_y_festivos():
    """Reclasifica solo `00:00:xx`/`00:01:00 ET` en sesiones NYSE y preserva IDs, textos, scores y fin de semana/festivo."""
    nyse_sessions = {
        date(2011, 1, 14),
        date(2011, 1, 18),
        date(2015, 4, 16),
        date(2015, 4, 17),
        date(2015, 7, 2),
        date(2015, 7, 6),
        date(2018, 12, 20),
        date(2018, 12, 21),
    }
    silver_in = [
        {
            "record_id": "rec_gs_nyse_0001",
            "ticker": "GS",
            "date": "2015-04-16 00:01:00",
            "datetime": pd.Timestamp("2015-04-16 00:01:00", tz="America/New_York"),
            "has_exact_time": True,
            "market_session": "premarket",
            "title": "Goldman a Buy After ‘Very Impressive’ First Quarter",
            "process_text": "Strong Q1 beat.",
            "input_hash": "h_gs",
            "sentiment_score": 0.85,
        },
        {
            "record_id": "rec_bac_nyse_000001",
            "ticker": "BAC",
            "date": "2018-12-20 00:00:01",
            "datetime": pd.Timestamp("2018-12-20 00:00:01", tz="America/New_York"),
            "has_exact_time": True,
            "market_session": "premarket",
            "title": "BofA CEO Feels His Bankers' Pain",
            "process_text": "Careful lending commentary.",
            "input_hash": "h_bac",
            "sentiment_score": -0.15,
        },
        {
            "record_id": "rec_bac_sat_0001",
            "ticker": "BAC",
            "date": "2011-01-15 00:01:00",
            "datetime": pd.Timestamp("2011-01-15 00:01:00", tz="America/New_York"),
            "has_exact_time": True,
            "market_session": "premarket",
            "title": "U.S. stock market readies for earnings blitz",
            "process_text": "Saturday MarketWatch snapshot.",
            "input_hash": "h_sat",
            "sentiment_score": 0.10,
        },
        {
            "record_id": "rec_jpm_hol_0001",
            "ticker": "JPM",
            "date": "2015-07-03 00:01:00",
            "datetime": pd.Timestamp("2015-07-03 00:01:00", tz="America/New_York"),
            "has_exact_time": True,
            "market_session": "premarket",
            "title": "JPMorgan’s Private Bank Takes a Team Approach",
            "process_text": "Independence Day observed.",
            "input_hash": "h_hol",
            "sentiment_score": 0.30,
        },
        {
            "record_id": "rec_real_0002",
            "ticker": "GS",
            "date": "2015-04-16 00:02:00",
            "datetime": pd.Timestamp("2015-04-16 00:02:00", tz="America/New_York"),
            "has_exact_time": True,
            "market_session": "premarket",
            "title": "Early overnight wire at 00:02 ET",
            "process_text": "Real timestamp outside 00:01.",
            "input_hash": "h_0002",
            "sentiment_score": 0.05,
        },
    ]

    out, n_recl = normalizar_timestamps_silver_noticias(silver_in, nyse_sessions=nyse_sessions)
    assert n_recl == 2
    by_id = {r["record_id"]: r for r in out}

    # Reclasificados en sesión NYSE -> date_only (00:00:00 ET), preservando IDs, textos, hashes y scores
    assert by_id["rec_gs_nyse_0001"]["has_exact_time"] is False
    assert by_id["rec_gs_nyse_0001"]["market_session"] == "date_only"
    assert by_id["rec_gs_nyse_0001"]["date"] == "2015-04-16 00:00:00"
    assert by_id["rec_gs_nyse_0001"]["input_hash"] == "h_gs"
    assert by_id["rec_gs_nyse_0001"]["sentiment_score"] == 0.85

    assert by_id["rec_bac_nyse_000001"]["has_exact_time"] is False
    assert by_id["rec_bac_nyse_000001"]["market_session"] == "date_only"
    assert by_id["rec_bac_nyse_000001"]["date"] == "2018-12-20 00:00:00"

    # Conservados en sábado, festivo y 00:02 ET
    for keep_id in ("rec_bac_sat_0001", "rec_jpm_hol_0001", "rec_real_0002"):
        assert by_id[keep_id]["has_exact_time"] is True
        assert by_id[keep_id]["market_session"] == "premarket"

    # Al pasar por Gold mapear_eventos_a_sesion, los reclasificados saltan a t+1 y sábado/festivo quedan en overnight
    mapped = mapear_eventos_a_sesion(pd.DataFrame(out), nyse_dates=sorted(nyse_sessions), cutoff_time="09:30").set_index("record_id")
    assert mapped.loc["rec_gs_nyse_0001", "effective_session"] == date(2015, 4, 17)
    assert mapped.loc["rec_gs_nyse_0001", "effective_channel"] == "date_only"
    assert mapped.loc["rec_bac_sat_0001", "effective_session"] == date(2011, 1, 18)
    assert mapped.loc["rec_bac_sat_0001", "effective_channel"] == "overnight"
    assert mapped.loc["rec_jpm_hol_0001", "effective_session"] == date(2015, 7, 6)
    assert mapped.loc["rec_jpm_hol_0001", "effective_channel"] == "overnight"


@pytest.mark.asyncio
async def test_sin_fallbacks_silenciosos_en_calendario_nyse(tmp_path: Path):
    """Falla explícitamente si `nyse_sessions` está vacío, la ruta explícita no existe o Silver Stocks carece de fechas."""
    with pytest.raises(ValueError, match="obligatorio y no puede estar vacío"):
        normalizar_timestamps_silver_noticias([], nyse_sessions=set())

    with pytest.raises(ValueError, match="obligatorio y no puede estar vacío"):
        transformar_a_silver_realtime([], nyse_sessions=set())

    with pytest.raises(FileNotFoundError, match="no encontrado en disco"):
        await cargar_sesiones_nyse(stocks_local_path=tmp_path / "inexistente.parquet")

    comp = ParquetCompactor()
    bad_path = tmp_path / "empty_dates.parquet"
    bad_path.write_bytes(comp.compact([{"ticker": "JPM"}]))
    with patch("articulos.etl_silver.get_compactor", return_value=comp):
        with pytest.raises(ValueError, match="no contiene fechas"):
            await cargar_sesiones_nyse(stocks_local_path=bad_path)
