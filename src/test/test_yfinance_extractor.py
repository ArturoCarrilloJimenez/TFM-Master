"""Tests unitarios para extracción y normalización en panel largo de yfinance."""

from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mercado.yfinance_extractor import (
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    MACRO_TICKERS_DEFAULT,
    PANEL_COLUMNS,
    descargar_cotizaciones_raw,
    normalizar_a_panel_largo,
)


def _mock_multiindex_df() -> pd.DataFrame:
    """Construye un DataFrame MultiIndex estándar (Campo, Ticker) simulando yf.download."""
    cols = pd.MultiIndex.from_tuples(
        [
            ("Open", "JPM"),
            ("Open", "BAC"),
            ("High", "JPM"),
            ("High", "BAC"),
            ("Low", "JPM"),
            ("Low", "BAC"),
            ("Close", "JPM"),
            ("Close", "BAC"),
            ("Adj Close", "JPM"),
            ("Adj Close", "BAC"),
            ("Volume", "JPM"),
            ("Volume", "BAC"),
        ]
    )
    fechas = pd.to_datetime(["2009-01-05", "2009-01-02"])  # Desordenado a propósito
    datos = [
        [31.0, 14.0, 32.0, 14.5, 30.5, 13.8, 31.5, 14.2, 22.0, 11.0, 1_200_000, 2_500_000],
        [30.0, 13.5, 31.2, 14.1, 29.8, 13.2, 31.0, 14.0, 21.6, 10.8, 1_000_000, 2_000_000],
    ]
    return pd.DataFrame(datos, index=fechas, columns=cols)


def test_normalizar_a_panel_largo_multiindex_orden_y_esquema():
    """Verifica esquema snake_case, fecha pura datetime.date y orden (session_date, ticker)."""
    df_mock = _mock_multiindex_df()

    records = normalizar_a_panel_largo(df_mock)

    assert len(records) == 4
    assert tuple(records[0].keys()) == PANEL_COLUMNS

    claves_orden = [(r["session_date"], r["ticker"]) for r in records]
    assert claves_orden == [
        (date(2009, 1, 2), "BAC"),
        (date(2009, 1, 2), "JPM"),
        (date(2009, 1, 5), "BAC"),
        (date(2009, 1, 5), "JPM"),
    ]
    assert type(records[0]["session_date"]) is date
    assert records[0]["open"] == 13.5
    assert records[0]["adj_close"] == 10.8
    assert records[0]["volume"] == 2_000_000
    assert isinstance(records[0]["volume"], int)


def test_normalizar_a_panel_largo_group_by_ticker():
    """Soporta MultiIndex invertido (Ticker, Campo) sin perder datos."""
    df_std = _mock_multiindex_df()
    df_swapped = df_std.swaplevel(0, 1, axis=1)

    records = normalizar_a_panel_largo(df_swapped)

    assert len(records) == 4
    assert records[0]["session_date"] == date(2009, 1, 2)
    assert records[0]["ticker"] == "BAC"
    assert records[0]["close"] == 14.0


def test_normalizar_a_panel_largo_single_ticker_y_tz():
    """Soporta DataFrame plano de un único ticker y elimina cualquier hora/zona horaria."""
    fechas = pd.DatetimeIndex(["2023-05-01 09:30:00-04:00", "2023-05-02 09:30:00-04:00"])
    df_single = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.5],
            "Close": [101.5, 102.0],
            "Adj Close": [98.0, 98.5],
            "Volume": [500_000.0, np.nan],
        },
        index=fechas,
    )

    records = normalizar_a_panel_largo(df_single, tickers=["^VIX"])

    assert len(records) == 2
    assert records[0]["session_date"] == date(2023, 5, 1)
    assert records[0]["ticker"] == "^VIX"
    assert records[0]["volume"] == 500_000
    assert records[1]["volume"] is None


def test_normalizar_descarta_filas_todo_nan_en_precios():
    """Descarta días festivos sin precios (ej. ^IRX en festivo de bonos) pero conserva NaN parciales."""
    cols = pd.MultiIndex.from_tuples(
        [
            ("Open", "^IRX"),
            ("High", "^IRX"),
            ("Low", "^IRX"),
            ("Close", "^IRX"),
            ("Adj Close", "^IRX"),
            ("Volume", "^IRX"),
        ]
    )
    fechas = pd.to_datetime(["2009-10-12", "2009-10-13"])
    datos = [
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [0.05, 0.06, 0.04, 0.05, 0.05, 0.0],
    ]
    df = pd.DataFrame(datos, index=fechas, columns=cols)

    records = normalizar_a_panel_largo(df)

    assert len(records) == 1
    assert records[0]["session_date"] == date(2009, 10, 13)
    assert records[0]["ticker"] == "^IRX"


def test_normalizar_dataframe_vacio_y_errores():
    """Devuelve lista vacía si el DataFrame está vacío y lanza ValueError si falta ticker en índice plano."""
    assert normalizar_a_panel_largo(pd.DataFrame()) == []

    df_flat = pd.DataFrame({"Close": [10.0]}, index=pd.to_datetime(["2009-01-02"]))
    with pytest.raises(ValueError, match="exactamente 1 ticker"):
        normalizar_a_panel_largo(df_flat)


def test_descargar_cotizaciones_raw_usa_defaults_2009_y_auto_adjust_false():
    """Verifica que descargar_cotizaciones_raw invoca yf.download con 2009-01-01 y auto_adjust=False."""
    df_mock = _mock_multiindex_df()
    with patch("mercado.yfinance_extractor.yf.download", return_value=df_mock) as mock_dl:
        records = descargar_cotizaciones_raw(tickers=["JPM", "BAC"])

    mock_dl.assert_called_once_with(
        tickers=["JPM", "BAC"],
        start=DEFAULT_START_DATE,
        end=DEFAULT_END_DATE,
        auto_adjust=False,
        threads=True,
        progress=False,
    )
    assert DEFAULT_START_DATE == "2009-01-01"
    assert DEFAULT_END_DATE == "2024-01-01"
    assert "^VIX" in MACRO_TICKERS_DEFAULT
    assert len(records) == 4
