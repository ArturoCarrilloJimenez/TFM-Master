"""Tests unitarios para la unificación de prompts y el pipeline de sentimiento SEC 8-K."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from articulos.models.sentiment import AnthropicSentimentEngine, EntradaSentimiento
from sec.etl_sentimientos_sec import ejecutar_sentimiento_sec
from sec.procesador_exhibits import (
    aplicar_embudo_estructural_sec,
    comprimir_anexo_sec,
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


def test_embudo_y_vinculacion_sec_sin_colision_prefijos():
    """Valida que EX-10 no colisione con EX-1 y que EX-99.2 se deduplique si hay EX-99.1."""
    rows_8k = [
        {"accession_number": "acc-1", "item": "Item 9.01", "item_description": "Exhibits"},
        {"accession_number": "acc-1", "item": "Item 2.02", "item_description": "Earnings"},
        {"accession_number": "acc-2", "item": "Item 5.02", "item_description": "Officers"},
        {"accession_number": "acc-3", "item": "Item 8.01", "item_description": "Debt"},
    ]
    rows_ex = [
        {"accession_number": "acc-1", "ticker": "JPM", "filing_date": "2021-04-14", "exhibit_type": "EX-99.1", "content": "A" * 200},
        {"accession_number": "acc-1", "ticker": "JPM", "filing_date": "2021-04-14", "exhibit_type": "EX-99.2", "content": "B" * 200},
        {"accession_number": "acc-2", "ticker": "WFC", "filing_date": "2020-07-21", "exhibit_type": "EX-10.A", "content": "C" * 200},
        {"accession_number": "acc-3", "ticker": "GS", "filing_date": "2020-05-01", "exhibit_type": "EX-4.1", "content": "D" * 200},
    ]

    res = aplicar_embudo_estructural_sec(vincular_items_8k(rows_ex, rows_8k))
    stages = {r["exhibit_type"]: (r["linked_item"], r["funnel_stage"]) for r in res}

    assert stages["EX-99.1"] == ("Item 2.02", "llm_target")
    assert stages["EX-99.2"] == ("Item 2.02", "dedup_secondary_ex99")
    assert stages["EX-10.A"] == ("Item 5.02", "llm_target")
    assert stages["EX-4.1"] == ("Item 8.01", "deterministic_neutral_legal_debt")


def test_comprimir_anexo_sec_salta_toc_en_ex2():
    """Comprueba el salto de índice Table of Contents hasta WHEREAS en contratos EX-2.1."""
    toc = "TABLE OF CONTENTS Section 1.01 Definitions 6 " + ("Section 1.02 Terms 21 " * 40)
    cuerpo = "WHEREAS, Morgan Stanley and E*TRADE Financial Corporation intend to effect a merger. " * 3
    texto = "Exhibit 2.1 AGREEMENT AND PLAN OF MERGER " + toc + cuerpo

    comp = comprimir_anexo_sec(texto, exhibit_type="EX-2.1", max_chars=400)
    assert "WHEREAS" in comp
    assert "E*TRADE" in comp
    assert len(comp) <= 400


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
                                }
                            ]
                        }
                    ),
                }
            ],
            "usage": {"input_tokens": 300, "output_tokens": 80},
        }
    )

    eng = AnthropicSentimentEngine(api_key="sk-ant-test", model="claude-haiku-5-5", prompt_version="sec_v2_rules", domain="sec")

    with (
        patch("sec.etl_sentimientos_sec.cargar_parquet_local_o_r2", new=AsyncMock(side_effect=[rows_ex, rows_8k])),
        patch("sec.etl_sentimientos_sec.cargar_parquet_cache", new=AsyncMock(return_value={})),
    ):
        res_dry = await ejecutar_sentimiento_sec(engine=eng, dry_run=True)
        assert res_dry["status"] == "prepared"
        assert res_dry["llm_target"] == 1
        assert res_dry["deterministic_neutral"] == 1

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
        res_rt = await ejecutar_sentimiento_sec(
            engine=eng,
            realtime=True,
            output_local=tmp_path / "sec_out.parquet",
        )
        assert res_rt["status"] == "completed"
        assert res_rt["llm_scored"] == 1
        assert res_rt["deterministic_neutral"] == 1
        assert len(saved_payloads) == 1
        out_rows = saved_payloads[0][1]
        assert len(out_rows) == 2
        assert {r["exhibit_type"]: r["sentiment_label"] for r in out_rows} == {"EX-99.1": 1, "EX-4.2": 0}
        by_ext = {r["exhibit_type"]: r for r in out_rows}
        assert by_ext["EX-99.1"]["market_session"] == "afterhours"
        assert by_ext["EX-99.1"]["has_exact_time"] is True
        assert by_ext["EX-99.1"]["date"] == "2019-02-07 16:15:00"
        assert by_ext["EX-4.2"]["market_session"] == "date_only"
        assert by_ext["EX-4.2"]["has_exact_time"] is False
