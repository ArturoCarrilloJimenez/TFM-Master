"""Tests unitarios para el núcleo de modelado cuantílico (`src/modelos/`)."""

from datetime import date, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd
import pytest

from gold.etl_gold import GOLD_FEATURE_COLUMNS, GOLD_TARGET_COLUMN
from modelos.base import EmpiricalQuantileBaseline, quantile_col_name
from modelos.dataset import (
    FEATURE_BLOCKS,
    FEATURES_HIBRIDO_FULL,
    FEATURES_HIBRIDO_PRODUCCION,
    PILLAR_COLUMNS,
    ejecutar_boruta_train_inicial,
    generar_splits_walk_forward,
)
from modelos.metrics import (
    bootstrap_ci_diferencia,
    calcular_metricas_bloque,
    crossing_rate,
    empirical_coverage,
    evaluar_estratificado,
    marcar_dias_evento,
    pinball_loss,
    winkler_score,
)
from modelos.postprocess import (
    agrupar_shap_por_pilar,
    aplicar_cqr,
    aplicar_risk_overlay_electoral,
    calibrar_cqr,
    es_ventana_post_presidencial,
    fecha_eleccion_presidencial,
)
from modelos.runner import cargar_tabla_comparativa, ejecutar_walk_forward


def _build_synthetic_gold(years: tuple[int, ...] = (2017, 2018, 2019, 2020), days_per_year: int = 30) -> pd.DataFrame:
    """Genera un panel Gold sintético con las 49 features oficiales y target controlado."""
    rng = np.random.default_rng(123)
    tickers = ("JPM", "BAC")
    rows: list[dict[str, object]] = []

    for year in years:
        base_day = date(year, 1, 5)
        for d_i in range(days_per_year):
            session_d = base_day + timedelta(days=d_i * 2)
            vix = 30.0 if d_i % 10 == 0 else 15.0
            for ticker in tickers:
                signal_x = float(rng.normal(0.0, 1.0))
                noise = float(rng.normal(0.0, 0.005))
                row: dict[str, object] = {
                    "session_date": session_d,
                    "ticker": ticker,
                    GOLD_TARGET_COLUMN: 0.015 * signal_x + noise,
                }
                for col in GOLD_FEATURE_COLUMNS:
                    row[col] = float(rng.normal(0.0, 1.0))
                row["vix_close_t1"] = vix
                row["gk_vol_20d"] = signal_x  # Feature con señal real para Boruta
                row["sec_8k_is_earnings_today"] = 1 if d_i == 0 else 0
                row["sec_8k_has_overnight_t0"] = 1 if d_i == 0 else 0
                row["cpi_core_accel_z_t0"] = 1.2 if d_i == 5 else np.nan
                row["days_to_next_fomc"] = 0 if d_i == 3 else 5
                row["days_since_last_fomc"] = 1 if d_i == 4 else 5
                rows.append(row)

    return pd.DataFrame(rows)


def test_bloques_features_coherentes_con_gold() -> None:
    """Verifica que los bloques de ablación y pilares cubran exactamente las 49 features Gold."""
    assert len(FEATURES_HIBRIDO_FULL) == 49
    assert len(FEATURES_HIBRIDO_PRODUCCION) == 48
    assert "news_sent_date_only_t0" not in FEATURES_HIBRIDO_PRODUCCION
    assert set(FEATURE_BLOCKS.keys()) == {"solo_precio", "mercado_macro", "hibrido_produccion", "hibrido_full"}

    union_pilares = set().union(*PILLAR_COLUMNS.values())
    assert union_pilares == set(GOLD_FEATURE_COLUMNS)


def test_quantile_col_name_y_baseline_empirico() -> None:
    """Valida el contrato de `BaseQuantileModel` con `EmpiricalQuantileBaseline`."""
    assert quantile_col_name(0.10) == "q10"
    assert quantile_col_name(0.50) == "q50"
    assert quantile_col_name(0.90) == "q90"
    with pytest.raises(ValueError):
        quantile_col_name(1.0)

    df = _build_synthetic_gold(years=(2018, 2019), days_per_year=15)
    model = EmpiricalQuantileBaseline()
    model.fit(df[["vix_close_t1"]], df[GOLD_TARGET_COLUMN])
    preds = model.validate_predictions(model.predict_quantiles(df[["vix_close_t1"]]), n_rows=len(df))
    assert list(preds.columns) == ["q10", "q90"]
    assert (preds["q10"] <= preds["q90"]).all()


def test_splits_walk_forward_sin_fuga_temporal() -> None:
    """Asegura que cada fold expansivo cumpla estrictamente `train_end < test_start`."""
    df = _build_synthetic_gold(years=(2017, 2018, 2019, 2020), days_per_year=20)
    folds = generar_splits_walk_forward(df, eval_years=(2019, 2020), min_train_rows=50)
    assert len(folds) == 2
    assert folds[0].eval_year == 2019
    assert folds[0].train_end.year == 2018
    assert folds[0].test_start.year == 2019
    assert folds[0].train_end < folds[0].test_start

    assert folds[1].eval_year == 2020
    assert folds[1].train_end.year == 2019
    assert len(folds[1].train_idx) > len(folds[0].train_idx)


def test_boruta_train_inicial_detecta_senal_sin_leakage() -> None:
    """Verifica que Boruta en `<= 2018` confirme la feature con señal real y devuelva estructura válida."""
    df = _build_synthetic_gold(years=(2017, 2018, 2019), days_per_year=35)
    cols = ["gk_vol_20d", "vix_close_t1", "rv_5d", "rv_60d", "ret_5d"]
    res = ejecutar_boruta_train_inicial(
        df,
        feature_cols=cols,
        train_end_year=2018,
        max_iter=15,
        n_estimators=40,
        random_state=42,
    )
    assert res["train_end_year"] == 2018
    assert res["n_train_rows"] == 2 * 35 * 2  # 2 años x 35 días x 2 tickers
    assert "gk_vol_20d" in res["confirmed"]
    assert set(res["confirmed"] + res["tentative"] + res["rejected"]) == set(cols)


def test_metricas_cuantilicas_y_estratificadas() -> None:
    """Valida fórmulas de Pinball, Winkler, cobertura, cruces, días con evento y bootstrap."""
    y = np.array([-0.02, 0.0, 0.01, 0.03])
    q10 = np.array([-0.01, -0.01, -0.01, -0.01])
    q50 = np.array([0.0, 0.0, 0.0, 0.0])
    q90 = np.array([0.02, 0.02, 0.02, 0.02])

    assert pinball_loss(y, q10, 0.10) > 0.0
    assert empirical_coverage(y, q10, q90) == pytest.approx(0.50)
    assert crossing_rate(q10, q90, q50) == pytest.approx(0.0)
    # En i=0 falla por 0.01 debajo; en i=3 falla por 0.01 arriba -> penalización (2/0.2)*0.01 = 0.10 en 2 de 4 obs
    expected_winkler = 0.03 + (0.10 * 2) / 4.0
    assert winkler_score(y, q10, q90, alpha=0.20) == pytest.approx(expected_winkler)

    df_gold = _build_synthetic_gold(years=(2019,), days_per_year=12)
    mask_ev = marcar_dias_evento(df_gold)
    assert mask_ev.any() and (~mask_ev).any()

    df_oof = pd.DataFrame(
        {
            "session_date": df_gold["session_date"],
            "ticker": df_gold["ticker"],
            "eval_year": 2019,
            "y_true": df_gold[GOLD_TARGET_COLUMN],
            "q10": -0.015,
            "q90": 0.015,
        }
    )
    res = evaluar_estratificado(df_oof, df_context=df_gold)
    assert res["global"]["n_obs"] == len(df_oof)
    assert "2019" in res["por_anio"]
    assert set(res["por_ticker"].keys()) == {"BAC", "JPM"}
    assert res["dias_evento"]["n_obs"] + res["dias_normales"]["n_obs"] == len(df_oof)

    blk = calcular_metricas_bloque(df_oof)
    assert "pinball_q50" not in blk

    ci = bootstrap_ci_diferencia(np.full(50, 0.01), np.full(50, 0.05), n_bootstrap=200)
    assert ci["mean_diff"] == pytest.approx(-0.04)
    assert ci["significant"] is True


@pytest.mark.asyncio
async def test_runner_walk_forward_local_y_r2_mock(tmp_path: Path) -> None:
    """Valida el orquestador Walk-Forward, persistencia Parquet/JSON y tabla comparativa."""
    df = _build_synthetic_gold(years=(2017, 2018, 2019, 2020), days_per_year=20)
    mock_repo = AsyncMock()

    with patch("shared.parquet_cache.get_storage_repository", return_value=mock_repo), patch(
        "modelos.runner.get_storage_repository", return_value=mock_repo
    ):
        df_oof, report = await ejecutar_walk_forward(
            model_factory=EmpiricalQuantileBaseline,
            df_gold=df,
            feature_cols=FEATURES_HIBRIDO_PRODUCCION,
            experiment_id="baseline_test",
            eval_years=(2019, 2020),
            min_train_rows=50,
            save_artifacts=True,
            upload_r2=True,
            local_dir=tmp_path,
        )

    assert len(df_oof) == 2 * 20 * 2  # 2 años x 20 días x 2 tickers
    assert (tmp_path / "oof" / "baseline_test.parquet").exists()
    assert (tmp_path / "metrics" / "baseline_test.json").exists()
    assert report["experiment_id"] == "baseline_test"
    assert mock_repo.save.await_count == 2  # OOS Parquet + Metrics JSON

    tabla = cargar_tabla_comparativa(local_dir=tmp_path)
    assert len(tabla) == 1
    assert tabla.loc[0, "experiment_id"] == "baseline_test"


def test_postprocess_cqr_shap_y_risk_overlay_electoral() -> None:
    """Valida CQR, agrupación SHAP por los 4 pilares y el Risk Overlay post-presidencial."""
    # 1. CQR
    y_cal = np.linspace(-0.03, 0.03, 100)
    lo = np.full(100, -0.01)
    hi = np.full(100, 0.01)
    delta = calibrar_cqr(y_cal, lo, hi, alpha=0.20)
    assert delta > 0.0
    df_cqr = aplicar_cqr(pd.DataFrame({"q10": [-0.01], "q90": [0.01]}), delta)
    assert df_cqr.loc[0, "q90"] - df_cqr.loc[0, "q10"] > 0.02

    # 2. SHAP por pilares
    shap_ex = agrupar_shap_por_pilar(
        {
            "vix_close_t1": 0.012,
            "gk_vol_20d": 0.008,
            "sec_8k_is_earnings_today": 0.010,
            "news_sent_overnight_t0": -0.010,
        },
        top_k=2,
    )
    assert set(shap_ex["pilares"].keys()) == {"Mercado", "Macro", "Prensa", "SEC"}
    assert sum(p["share_pct"] for p in shap_ex["pilares"].values()) == pytest.approx(100.0, abs=0.1)
    assert len(shap_ex["top_factores"]) == 2
    assert shap_ex["top_factores"][0]["feature"] == "vix_close_t1"

    # 3. Risk Overlay electoral (2024: elección martes 5 nov -> tau+1 mié 6 nov, tau+2 jue 7 nov)
    assert fecha_eleccion_presidencial(2024) == date(2024, 11, 5)
    assert fecha_eleccion_presidencial(2025) is None
    assert es_ventana_post_presidencial(date(2024, 11, 6)) == (True, 1)
    assert es_ventana_post_presidencial(date(2024, 11, 7)) == (True, 2)
    assert es_ventana_post_presidencial(date(2024, 11, 8)) == (False, None)

    df_elec = pd.DataFrame(
        {
            "session_date": [date(2024, 11, 5), date(2024, 11, 6), date(2024, 11, 8)],
            "q10": [-0.01, -0.01, -0.01],
            "q90": [0.014, 0.014, 0.014],
        }
    )
    out = aplicar_risk_overlay_electoral(df_elec, width_multiplier=1.5)
    assert out["risk_overlay_active"].tolist() == [False, True, False]
    assert 0.5 * (out.loc[1, "q10"] + out.loc[1, "q90"]) == pytest.approx(0.002)
    assert (out.loc[1, "q90"] - out.loc[1, "q10"]) == pytest.approx((0.014 - (-0.01)) * 1.5)
    assert out.loc[1, "risk_overlay_reason"] == "post_presidential_election_tau_+1"
