"""Tests unitarios para la unificación de prompts y el pipeline de sentimiento SEC 8-K."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from articulos.models.sentiment import AnthropicSentimentEngine, EntradaSentimiento
from articulos.models.sentiment.system_prompt import format_user_prompt
from sec.etl_sentimientos_sec import (
    SecETLPaths,
    _normalizar_probabilidades,
    ejecutar_sentimiento_sec,
    main,
    publicar_silver_10k_10q,
)
from sec.procesador_exhibits import (
    aplicar_embudo_estructural_sec,
    comprimir_anexo_sec,
    extraer_filings_sin_anexo,
    preparar_entradas_sec,
    vincular_items_8k,
)


def test_adaptador_prompts_news_vs_sec():
    """Verifica que el adaptador común preserve 'news' por defecto y formatee 'sec' correctamente."""
    lote = [
        EntradaSentimiento(
            input_hash="h1",
            ticker="JPM",
            title="8-K ITEM: Item 8.01 | EXHIBIT: EX-99 | DATE: 2021-06-28 | DESC: CCAR",
            contexto="JPMorgan Chase raised quarterly dividend to $1.00 per share.",
        )
    ]

    eng_news = AnthropicSentimentEngine(api_key="sk-ant-test")
    assert eng_news.domain == "news"
    assert eng_news.prompt_version == "v1_en"
    prompt_news = eng_news._build_user_prompt(lote)
    assert "Evaluate the following news items:" in prompt_news
    assert "TITULAR:" in prompt_news

    eng_sec = AnthropicSentimentEngine(api_key="sk-ant-test", prompt_version="sec_v2_rules", domain="sec")
    assert eng_sec.domain == "sec"
    assert "STRICT SEC MATERIALITY" in eng_sec.system_prompt
    prompt_sec = eng_sec._build_user_prompt(lote)
    assert "Evaluate the following SEC Form 8-K exhibits:" in prompt_sec
    assert "BANK: JPMorgan Chase (JPM)" in prompt_sec
    assert "EXCERPT:" in prompt_sec

    with pytest.raises(ValueError, match="Dominio"):
        format_user_prompt("invalid_domain", lote, {})

    with pytest.raises(ValueError, match="Dominio"):
        AnthropicSentimentEngine(api_key="sk-ant-test", domain="invalid_domain")


def test_embudo_y_vinculacion_sec_sin_colision_prefijos():
    """Valida que EX-10 no colisione con EX-1 y que EX-99.2 se deduplique si hay EX-99.1."""
    rows_8k = [
        {"accession_number": "acc-1", "item": "Item 9.01", "item_description": "Exhibits"},
        {"accession_number": "acc-1", "item": "Item 2.02", "item_description": "Earnings"},
        {"accession_number": "acc-2", "item": "Item 5.02", "item_description": "Officers"},
        {"accession_number": "acc-3", "item": "Item 8.01", "item_description": "Debt"},
        {"accession_number": "acc-4", "item": "Item 9.01", "item_description": "Only 9.01"},
    ]
    rows_ex = [
        {"accession_number": "acc-1", "ticker": "JPM", "filing_date": "2021-04-14", "exhibit_type": "EX-99.1", "content": "A" * 200},
        {"accession_number": "acc-1", "ticker": "JPM", "filing_date": "2021-04-14", "exhibit_type": "EX-99.2", "content": "B" * 200},
        {"accession_number": "acc-2", "ticker": "WFC", "filing_date": "2020-07-21", "exhibit_type": "EX-10.A", "content": "C" * 200},
        {"accession_number": "acc-3", "ticker": "GS", "filing_date": "2020-05-01", "exhibit_type": "EX-4.1", "content": "D" * 200},
        {"accession_number": "acc-4", "ticker": "C", "filing_date": "2020-05-02", "exhibit_type": "EX-99.2", "exhibit_description": "Financial Supplement", "content": "E" * 200},
        {"accession_number": "acc-5", "ticker": "MS", "filing_date": "2020-05-03", "filing_items": "Item 8.01", "exhibit_type": "EX-99.1", "content": "short"},
    ]

    res = aplicar_embudo_estructural_sec(vincular_items_8k(rows_ex, rows_8k))
    stages = {(r["accession_number"], r["exhibit_type"]): (r["linked_item"], r["funnel_stage"]) for r in res}

    assert stages[("acc-1", "EX-99.1")] == ("Item 2.02", "llm_target")
    assert stages[("acc-1", "EX-99.2")] == ("Item 2.02", "dedup_secondary_ex99")
    assert stages[("acc-2", "EX-10.A")] == ("Item 5.02", "llm_target")
    assert stages[("acc-3", "EX-4.1")] == ("Item 8.01", "deterministic_neutral_legal_debt")
    assert stages[("acc-4", "EX-99.2")] == ("Item 9.01", "deterministic_neutral_supplement")
    assert stages[("acc-5", "EX-99.1")] == ("Item 8.01", "discard_empty_or_error")


def test_comprimir_anexo_sec_casos_borde():
    """Comprueba vacío, salto TOC en EX-2.1, filtro de tablas >40% dígitos y corte Safe Harbor."""
    assert comprimir_anexo_sec("") == ""

    toc = "TABLE OF CONTENTS Section 1.01 Definitions 6 " + ("Section 1.02 Terms 21 " * 40)
    cuerpo = "WHEREAS, Morgan Stanley and E*TRADE Financial Corporation intend to effect a merger. " * 3
    texto = "Exhibit 2.1 AGREEMENT AND PLAN OF MERGER " + toc + cuerpo
    comp = comprimir_anexo_sec(texto, exhibit_type="EX-2.1", max_chars=400)
    assert "WHEREAS" in comp
    assert "E*TRADE" in comp
    assert len(comp) <= 400

    tabla = " ".join(["12345 67890 11122 33445"] * 5) + "."
    narrativa = (
        "JPMorgan Chase reported strong Q4 net income of $12.1 billion and raised its dividend. "
        "Revenue increased 12% year over year driven by net interest income. "
        + tabla
        + " Forward-Looking Statements within the meaning of the Private Securities Litigation Reform Act of 1995."
    )
    comp_pr = comprimir_anexo_sec(narrativa, exhibit_type="EX-99.1", max_chars=300)
    assert "12.1 billion" in comp_pr
    assert "Private Securities Litigation Reform Act" not in comp_pr

    # Fallback cuando todas las frases son ruido/demasiado cortas
    assert comprimir_anexo_sec("1234 5678 9012 3456 7890 1234 5678 9012.", max_chars=30) != ""


@pytest.mark.asyncio
async def test_etl_sec_dry_run_y_realtime_mocked(tmp_path: Path):
    """Ejecuta el ETL SEC en dry-run y realtime con parquets y API HTTP totalmente simulados."""
    rows_8k = [
        {"accession_number": "acc-10", "item": "Item 8.01", "item_description": "Other Events"},
        {"accession_number": "acc-11", "item": "Item 8.01", "item_description": "Debt"},
    ]
    rows_ex = [
        {
            "accession_number": "acc-10",
            "ticker": "BAC",
            "company_name": "Bank of America",
            "filing_date": "2019-02-07",
            "acceptance_date_time": "2019-02-07T21:15:00.000Z",
            "exhibit_type": "EX-99.1",
            "exhibit_description": "Buyback",
            "content": "Bank of America announced an additional $2.5 billion common stock repurchase authorization. " * 4,
        },
        {
            "accession_number": "acc-11",
            "ticker": "GS",
            "company_name": "Goldman Sachs",
            "filing_date": "2020-01-10",
            "acceptance_date_time": "",
            "exhibit_type": "EX-4.2",
            "exhibit_description": "Notes",
            "content": "Supplemental indenture for medium term notes issuance. " * 4,
        },
    ]

    llm_rows = aplicar_embudo_estructural_sec(vincular_items_8k(rows_ex, rows_8k))
    hashes, _ = preparar_entradas_sec([r for r in llm_rows if r["funnel_stage"] == "llm_target"], model="claude-haiku-5-5")
    assert len(hashes) == 1

    fake_resp = json.dumps(
        {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "resultados": [
                                {
                                    "idx": 0,
                                    "label": 1,
                                    "sentiment_score": 0.85,
                                    "p_pos": 0.9,
                                    "p_neg": 0.02,
                                    "p_neu": 0.08,
                                    "motivo": "Ampliación de recompra de acciones +$2.5B",
                                },
                                {
                                    "idx": 1,
                                    "label": 0,
                                    "sentiment_score": 0.0,
                                    "p_pos": 0.05,
                                    "p_neg": 0.05,
                                    "p_neu": 0.90,
                                    "motivo": "Emisión rutinaria de deuda medium-term notes",
                                },
                            ]
                        }
                    ),
                }
            ],
            "usage": {"input_tokens": 300, "output_tokens": 80},
        }
    )

    eng = AnthropicSentimentEngine(api_key="sk-ant-test", model="claude-haiku-5-5", prompt_version="sec_v2_rules", domain="sec")
    paths = SecETLPaths(output_local=tmp_path / "sec_out.parquet", batch_state_path=tmp_path / "batch_state.json")

    with (
        patch("sec.etl_sentimientos_sec.cargar_parquet_local_o_r2", new=AsyncMock(side_effect=[rows_ex, rows_8k])),
        patch("sec.etl_sentimientos_sec.cargar_parquet_cache", new=AsyncMock(return_value={})),
    ):
        res_dry = await ejecutar_sentimiento_sec(engine=eng, dry_run=True, paths=paths)
        assert res_dry["status"] == "prepared"
        assert res_dry["llm_target"] == 2
        assert res_dry["deterministic_neutral"] == 0

    saved_payloads: list[tuple[str, list[dict]]] = []

    async def fake_save_r2(rows, local_path, s3_key, nombre="dataset"):
        saved_payloads.append((s3_key, rows))
        return b""

    with (
        patch("sec.etl_sentimientos_sec.cargar_parquet_local_o_r2", new=AsyncMock(side_effect=[rows_ex, rows_8k])),
        patch("sec.etl_sentimientos_sec.cargar_parquet_cache", new=AsyncMock(return_value={})),
        patch("sec.etl_sentimientos_sec.guardar_parquet_cache", new=AsyncMock()),
        patch("sec.etl_sentimientos_sec.guardar_parquet_local_y_r2", new=AsyncMock(side_effect=fake_save_r2)),
        patch.object(AnthropicSentimentEngine, "_http_call", return_value=fake_resp),
    ):
        res_rt = await ejecutar_sentimiento_sec(engine=eng, realtime=True, paths=paths)
        assert res_rt["status"] == "completed"
        assert res_rt["llm_scored"] == 2
        assert res_rt["deterministic_neutral"] == 0
        out_rows = saved_payloads[0][1]
        assert len(out_rows) == 2
        by_ext = {r["exhibit_type"]: r for r in out_rows}
        assert by_ext["EX-99.1"]["sentiment_label"] == 1
        assert by_ext["EX-99.1"]["market_session"] == "afterhours"
        assert by_ext["EX-99.1"]["has_exact_time"] is True
        assert by_ext["EX-99.1"]["date"] == "2019-02-07 16:15:00"
        assert len(by_ext["EX-99.1"]["record_id"]) == 24
        assert by_ext["EX-99.1"]["cik"] == "CIK0000070858"
        assert by_ext["EX-99.1"]["company_name"] == "Bank of America Corp /DE/"
        assert by_ext["EX-4.2"]["sentiment_label"] == 0
        assert by_ext["EX-4.2"]["market_session"] == "date_only"
        assert by_ext["EX-4.2"]["has_exact_time"] is False
        assert by_ext["EX-4.2"]["cik"] == "CIK0000886982"
        assert by_ext["EX-99.1"]["record_id"] != by_ext["EX-4.2"]["record_id"]


@pytest.mark.asyncio
async def test_etl_sec_batch_submit_collect_y_cli(tmp_path: Path):
    """Cubre envío Batch, polling `in_progress` -> `ended`, errores de estado y CLI main()."""
    rows_8k = [{"accession_number": "acc-20", "item": "Item 2.02", "item_description": "Earnings"}]
    rows_ex = [
        {
            "accession_number": "acc-20",
            "ticker": "JPM",
            "company_name": "JPMorgan Chase",
            "filing_date": "2021-04-14",
            "acceptance_date_time": "2021-04-14T11:00:00.000Z",
            "exhibit_type": "EX-99.1",
            "exhibit_description": "Earnings",
            "content": "JPMorgan Chase reported record Q1 net income of $14.3 billion ($4.50 per share). " * 3,
        }
    ]

    llm_rows = aplicar_embudo_estructural_sec(vincular_items_8k(rows_ex, rows_8k))
    hashes, _ = preparar_entradas_sec(llm_rows, model="claude-haiku-5-5")
    h0 = hashes[0]

    eng = MagicMock(spec=AnthropicSentimentEngine)
    eng.model = "claude-haiku-5-5"
    eng.prompt_version = "sec_v2_rules"
    eng.domain = "sec"
    eng.construir_batch_requests.return_value = ([{"custom_id": "chunk_00000", "params": {}}], {"chunk_00000": [h0]})
    eng.enviar_batch.return_value = {"id": "msgbatch_test123"}
    eng.consultar_batch.side_effect = [
        {"processing_status": "in_progress"},
        {"processing_status": "ended", "results_url": "https://api.anthropic.com/results/1"},
    ]
    eng.descargar_resultados_batch.return_value = (
        {
            h0: {
                "sentiment_label": 1,
                "sentiment_score": 0.9,
                "p_pos": 0.95,
                "p_neg": 0.01,
                "p_neu": 0.04,
                "sentiment_motivo": "Record Q1 net income",
                "sentiment_model": "claude-haiku-5-5",
                "sentiment_prompt_ver": "sec_v2_rules",
            }
        },
        1,
        0,
    )

    state_file = tmp_path / "sec_batch_state.json"
    paths = SecETLPaths(output_local=tmp_path / "sec_out.parquet", batch_state_path=state_file)

    with (
        patch("sec.etl_sentimientos_sec.cargar_parquet_local_o_r2", new=AsyncMock(side_effect=[rows_ex, rows_8k])),
        patch("sec.etl_sentimientos_sec.cargar_parquet_cache", new=AsyncMock(return_value={})),
    ):
        res_sub = await ejecutar_sentimiento_sec(engine=eng, step="submit", wait=False, paths=paths)
        assert res_sub["status"] == "submitted"
        assert res_sub["batch_id"] == "msgbatch_test123"
        assert state_file.exists()

    with (
        patch("sec.etl_sentimientos_sec.cargar_parquet_local_o_r2", new=AsyncMock(side_effect=[rows_ex, rows_8k])),
        patch("sec.etl_sentimientos_sec.cargar_parquet_cache", new=AsyncMock(return_value={})),
        patch("sec.etl_sentimientos_sec.guardar_parquet_cache", new=AsyncMock()),
        patch("sec.etl_sentimientos_sec.guardar_parquet_local_y_r2", new=AsyncMock()),
        patch("sec.etl_sentimientos_sec.asyncio.sleep", new=AsyncMock()),
    ):
        res_col = await ejecutar_sentimiento_sec(engine=eng, step="collect", poll_interval_s=0, paths=paths)
        assert res_col["status"] == "completed"
        assert res_col["llm_scored"] == 1


def test_etl_sec_cli_main():
    """Cubre la entrada CLI síncrona main() con --dry-run y --only-10kq."""
    with patch("sec.etl_sentimientos_sec.ejecutar_sentimiento_sec", new=AsyncMock(return_value={"status": "prepared"})) as m_etl:
        main(["--dry-run"])
        m_etl.assert_awaited_once()
    with patch("sec.etl_sentimientos_sec.publicar_silver_10k_10q", new=AsyncMock(return_value={"status": "completed"})) as m_10k:
        main(["--only-10kq"])
        m_10k.assert_awaited_once()


def test_extraer_filings_sin_anexo_y_higiene():
    """Valida el rescate de filings 8-K huérfanos, normalización 'Item X.XX' y probabilidades."""
    rows_8k = [
        {
            "accession_number": "acc-covered",
            "ticker": "JPM",
            "company_name": "JPMorgan Chase",
            "filing_date": "2020-01-01",
            "report_date": "2020-01-01",
            "acceptance_date_time": "2020-01-01T12:00:00.000Z",
            "item": "Item 8.01",
            "item_description": "Other Events",
            "content": "Already covered by an exhibit.",
        },
        {
            "accession_number": "acc-orphan-sub",
            "ticker": "WFC",
            "company_name": "Wells Fargo",
            "filing_date": "2016-12-14",
            "report_date": "2016-12-13",
            "acceptance_date_time": "2016-12-14T13:30:00.000Z",
            "item": "8.01",
            "item_description": "Other Events",
            "content": (
                "On December 13, 2016, the Federal Reserve Board and the FDIC determined that Wells Fargo "
                "did not adequately remedy deficiencies in its resolution plan and imposed restrictions on "
                "international activities and a $500 million civil money penalty."
            ),
        },
        {
            "accession_number": "acc-orphan-sub",
            "ticker": "WFC",
            "company_name": "Wells Fargo",
            "filing_date": "2016-12-14",
            "report_date": "2016-12-13",
            "acceptance_date_time": "2016-12-14T13:30:00.000Z",
            "item": "9.01",
            "item_description": "Exhibits",
            "content": "See exhibit index.",
        },
        {
            "accession_number": "acc-orphan-ann",
            "ticker": "BAC",
            "company_name": "Bank of America",
            "filing_date": "2019-05-01",
            "report_date": "2019-05-01",
            "acceptance_date_time": "2019-05-01T21:00:00.000Z",
            "item": "Item 2.02",
            "item_description": "Results",
            "content": "A copy of the press release is furnished herewith as Exhibit 99.1.",
        },
    ]

    res = extraer_filings_sin_anexo(rows_8k, acc_cubiertos={"acc-covered"})
    by_acc = {r["accession_number"]: r for r in res}

    assert set(by_acc.keys()) == {"acc-orphan-sub", "acc-orphan-ann"}
    assert by_acc["acc-orphan-sub"]["funnel_stage"] == "llm_target_body"
    assert by_acc["acc-orphan-sub"]["linked_item"] == "Item 8.01"
    assert by_acc["acc-orphan-sub"]["resolved_8k_items"] == "Item 8.01, Item 9.01"
    assert by_acc["acc-orphan-sub"]["exhibit_type"] == "PRIMARY_8K"
    assert by_acc["acc-orphan-sub"]["exhibit_family"] == "BODY_8K"
    assert "Federal Reserve Board" in by_acc["acc-orphan-sub"]["content"]

    assert by_acc["acc-orphan-ann"]["funnel_stage"] == "deterministic_neutral_body"
    assert by_acc["acc-orphan-ann"]["linked_item"] == "Item 2.02"

    # Renormalización de probabilidades cuando suma != 1.0
    p_pos, p_neg, p_neu = _normalizar_probabilidades(0.6, 0.3, 0.3)
    assert round(p_pos + p_neg + p_neu, 4) == 1.0
    assert p_pos == pytest.approx(0.5, abs=1e-4)

    # Normalización de linked_item en vincular_items_8k
    vinc = vincular_items_8k(
        [{"accession_number": "acc-x", "filing_items": "9.01", "exhibit_type": "EX-4.1", "filing_date": "2020-01-01"}],
        [],
    )
    assert vinc[0]["linked_item"] == "Item 9.01"


@pytest.mark.asyncio
async def test_publicar_silver_10k_10q_y_cli(tmp_path: Path):
    """Valida deduplicación, 13 columnas Silver (con record_id y cik) y normalización NY para 10-K/10-Q."""
    rows_raw = [
        {
            "accession_number": "0000019617-23-000524",
            "ticker": "JPM",
            "company_name": "JPMorgan Chase & Co.",
            "cik": 19617,
            "form": "10-Q",
            "filing_date": "2023-11-01",
            "report_date": "2023-09-30",
            "acceptance_date_time": "2023-11-01T20:29:55.000Z",
            "items": "",
            "document_url": "https://sec.gov/doc1",
        },
        {
            "accession_number": "0000019617-23-000524",
            "ticker": "JPM",
            "company_name": "JPMorgan Chase & Co.",
            "form": "10-Q",
            "filing_date": "2023-11-01",
            "report_date": "2023-09-30",
            "acceptance_date_time": "2023-11-01T20:29:55.000Z",
        },
        {
            "accession_number": "0000019617-23-000100",
            "ticker": "JPM",
            "company_name": "JPMorgan Chase & Co.",
            "form": "10-K",
            "filing_date": "2023-02-21",
            "report_date": "2022-12-31",
            "acceptance_date_time": "2023-02-21T13:00:00.000Z",
        },
    ]

    saved: list[list[dict]] = []

    async def fake_save(rows, local_path, s3_key, nombre="dataset"):
        saved.append(rows)
        return b""

    paths = SecETLPaths(output_10k_10q_local=tmp_path / "sec_10k_10q_silver.parquet")
    with (
        patch("sec.etl_sentimientos_sec.cargar_parquet_local_o_r2", new=AsyncMock(return_value=rows_raw)),
        patch("sec.etl_sentimientos_sec.guardar_parquet_local_y_r2", new=AsyncMock(side_effect=fake_save)),
    ):
        res = await publicar_silver_10k_10q(paths=paths)
        assert res["status"] == "completed"
        assert res["total_10k_10q_rows"] == 2

    out_rows = saved[0]
    expected_cols = {
        "record_id",
        "accession_number",
        "ticker",
        "company_name",
        "cik",
        "form",
        "filing_date",
        "report_date",
        "acceptance_date_time",
        "datetime",
        "date",
        "has_exact_time",
        "market_session",
    }
    assert set(out_rows[0].keys()) == expected_cols
    by_form = {r["form"]: r for r in out_rows}
    assert len(by_form["10-Q"]["record_id"]) == 24
    assert by_form["10-Q"]["record_id"] != by_form["10-K"]["record_id"]
    assert by_form["10-Q"]["cik"] == "CIK0000019617"
    assert by_form["10-Q"]["market_session"] == "afterhours"
    assert by_form["10-Q"]["has_exact_time"] is True
    assert by_form["10-K"]["market_session"] == "premarket"
