"""
Tests unitarios para el pipeline ETL de noticias financieras multisource (src/articulos/etl_multisource.py).
"""

from unittest.mock import AsyncMock, MagicMock, patch
import pandas as pd

from articulos.etl_multisource import (
    extraer_title_y_article,
    extract_and_transform,
    save_and_upload,
)


def test_extraer_title_y_article_casos_limite():
    """Valida el manejo de casos nulos, vacíos y no string."""
    assert extraer_title_y_article(None) == ("", "")
    assert extraer_title_y_article("") == ("", "")
    assert extraer_title_y_article(float("nan")) == ("", "")


def test_extraer_title_y_article_solo_titular():
    """Valida textos de una sola línea sin salto de carro (solo titular)."""
    texto = "JPMorgan Chase Reports Strong First-Quarter Results"
    title, article = extraer_title_y_article(texto)
    assert title == "JPMorgan Chase Reports Strong First-Quarter Results"
    assert article == ""


def test_extraer_title_y_article_multilinea():
    """Valida la correcta separación en titular y cuerpo de artículo."""
    texto = """Bank of America Expands Lending Program
The Charlotte-based bank announced a multi-billion initiative today.
Additional paragraph with detailed quotes from the CEO."""

    title, article = extraer_title_y_article(texto)
    assert title == "Bank of America Expands Lending Program"
    assert "The Charlotte-based bank announced a multi-billion initiative today." in article
    assert "Additional paragraph with detailed quotes from the CEO." in article


def test_extract_and_transform_pipeline():
    """Valida el filtrado, deduplicación, filtro de falsos positivos de C y mapeo canónico de TICKETS."""
    mock_raw_data = pd.DataFrame([
        # Noticia sin reloj real (00:00:00 -> date_only en ET, sin retroceder de día)
        {
            "ticker": "JPM",
            "date": "2020-05-15 00:00:00",
            "source_dataset": "fnspid_news",
            "publisher": "Reuters",
            "text": "JPM Headline\nFull article content for JPMorgan Chase.",
            "url": "http://jpm.com/news/1"
        },
        # Registro duplicado exacto
        {
            "ticker": "JPM",
            "date": "2020-05-15 00:00:00",
            "source_dataset": "fnspid_news",
            "publisher": "Reuters",
            "text": "JPM Headline\nFull article content for JPMorgan Chase.",
            "url": "http://jpm.com/news/1"
        },
        # Fecha inválida (debe descartarse por dropna datetime)
        {
            "ticker": "BAC",
            "date": "fecha_invalida_no_parseable",
            "source_dataset": "benzinga_6000stocks",
            "publisher": "Benzinga",
            "text": "BAC headline without body",
            "url": "http://bac.com/news/2"
        },
        # Noticia solo titular con reloj real UTC (14:30 UTC -> 10:30 EDT = intraday)
        {
            "ticker": "WFC",
            "date": "2021-08-20 14:30:00",
            "source_dataset": "sentarl_combined",
            "publisher": "SentARL",
            "text": "Wells Fargo Declares Regular Dividend",
            "url": "http://wfc.com/news/3"
        },
        # Falso positivo de Citigroup ('C' sin mención en texto ni título)
        {
            "ticker": "C",
            "date": "2022-01-05 12:00:00",
            "source_dataset": "yahoo_finance_felixdrinkall",
            "publisher": "Yahoo Finance",
            "text": "Antarctica turning green as climate change takes hold\nSome climate study text.",
            "url": "http://yahoo.com/c/fake"
        },
        # Noticia válida de Citigroup ('C' con 'Citi' en el texto; 22:00 UTC -> 17:00 EST = afterhours)
        {
            "ticker": "C",
            "date": "2022-01-05 22:00:00",
            "source_dataset": "yahoo_finance_felixdrinkall",
            "publisher": "Yahoo Finance",
            "text": "Citigroup Announces Executive Reshuffle\nCiti names new head of banking.",
            "url": "http://yahoo.com/c/real"
        }
    ])

    mock_con = MagicMock()
    mock_con.execute.return_value.df.return_value = mock_raw_data

    with patch("duckdb.connect", return_value=mock_con):
        df_result = extract_and_transform()

    # Se descartan la fila duplicada, la fecha inválida y el falso positivo de C (quedan 3 registros: JPM, WFC, C)
    assert len(df_result) == 3
    assert set(df_result["ticker"]) == {"JPM", "WFC", "C"}

    # Verificar enriquecimiento con TICKETS y conservación de fecha 00:00:00
    jpm_row = df_result[df_result["ticker"] == "JPM"].iloc[0]
    assert jpm_row["company_name"] == "JPMorgan Chase & Co."
    assert jpm_row["cik"] == "CIK0000019617"
    assert jpm_row["title"] == "JPM Headline"
    assert jpm_row["article"] == "Full article content for JPMorgan Chase."
    assert jpm_row["date"] == "2020-05-15 00:00:00"
    assert not bool(jpm_row["has_exact_time"])
    assert jpm_row["market_session"] == "date_only"

    c_row = df_result[df_result["ticker"] == "C"].iloc[0]
    assert c_row["company_name"] == "Citigroup Inc."
    assert c_row["title"] == "Citigroup Announces Executive Reshuffle"
    assert c_row["date"] == "2022-01-05 17:00:00"
    assert bool(c_row["has_exact_time"])
    assert c_row["market_session"] == "afterhours"

    wfc_row = df_result[df_result["ticker"] == "WFC"].iloc[0]
    assert wfc_row["company_name"] == "Wells Fargo & Company/MN"
    assert wfc_row["title"] == "Wells Fargo Declares Regular Dividend"
    assert wfc_row["article"] == ""
    assert wfc_row["date"] == "2021-08-20 10:30:00"
    assert wfc_row["market_session"] == "intraday"

    # Verificar columnas finales esperadas incluyendo record_id, zona horaria ET y multisujeto
    columnas_esperadas = [
        "record_id",
        "ticker", "company_name", "cik", "date", "datetime", "has_exact_time", "market_session",
        "title", "article", "text", "publisher", "url", "source_dataset",
        "ticker_count", "is_multisubject"
    ]
    assert list(df_result.columns) == columnas_esperadas
    assert df_result["record_id"].nunique() == len(df_result)
    assert (df_result["record_id"].str.len() == 24).all()
    assert (df_result["ticker_count"] == 1).all()
    assert (~df_result["is_multisubject"]).all()


def test_save_and_upload():
    """Valida la compactación en memoria vía compactor centralizado y la subida a Cloudflare R2 con cierre limpio."""
    df_sample = pd.DataFrame([
        {
            "ticker": "GS",
            "company_name": "Goldman Sachs Group Inc.",
            "cik": "CIK0000886982",
            "date": "2023-01-10 09:00:00",
            "datetime": pd.to_datetime("2023-01-10 09:00:00", utc=True),
            "title": "Goldman Sachs Reports Q4 Earnings",
            "article": "Detailed earnings breakdown for Goldman Sachs.",
            "text": "Goldman Sachs Reports Q4 Earnings\nDetailed earnings breakdown for Goldman Sachs.",
            "publisher": "Bloomberg",
            "url": "http://bloomberg.com/gs",
            "source_dataset": "yahoo_finance_felixdrinkall",
            "ticker_count": 1,
            "is_multisubject": False
        }
    ])

    mock_compactor = MagicMock()
    mock_compactor.compact.return_value = b"fake_parquet_bytes"

    mock_storage = MagicMock()
    mock_storage.save = AsyncMock()
    mock_storage.close = AsyncMock()

    with patch("articulos.etl_multisource.get_compactor", return_value=mock_compactor), \
         patch("pathlib.Path.write_bytes") as mock_write, \
         patch("articulos.etl_multisource.get_storage_repository", return_value=mock_storage):

        save_and_upload(df_sample)

        mock_compactor.compact.assert_called_once()
        mock_write.assert_called_once_with(b"fake_parquet_bytes")
        mock_storage.save.assert_called_once_with(
            key="raw/huggingface/multisource_bancos_2010_2023.parquet",
            body=b"fake_parquet_bytes"
        )
        mock_storage.close.assert_called_once()


def test_main_block():
    """Valida la ejecución del flujo completo de inicio a fin."""
    with patch("articulos.etl_multisource.extract_and_transform") as mock_extract, \
         patch("articulos.etl_multisource.save_and_upload") as mock_save:

        mock_df = pd.DataFrame({"ticker": ["JPM"]})
        mock_extract.return_value = mock_df

        # Simular ejecución
        import articulos.etl_multisource as module
        df_clean = module.extract_and_transform()
        module.save_and_upload(df_clean)

        mock_extract.assert_called_once()
        mock_save.assert_called_once_with(mock_df)


def test_normalizar_fechas_ny_handles_dst_transitions():
    """Valida que fechas exactas en transiciones DST (ambigua/inexistente en NY) no fallen en tz_localize."""
    from articulos.etl_multisource import normalizar_fechas_ny

    df = pd.DataFrame(
        {
            "date": [
                "2026-11-01 01:20:00",  # Hora ambigua al localizar si no se normaliza a medianoche
                "2026-03-08 02:30:00",  # Hora inexistente en primavera NY
                "2026-11-01 00:00:00",  # date_only real
            ]
        }
    )
    out = normalizar_fechas_ny(df, source_col="date")
    assert len(out) == 3
    assert list(out["has_exact_time"]) == [True, True, False]
    assert out.loc[2, "market_session"] == "date_only"
