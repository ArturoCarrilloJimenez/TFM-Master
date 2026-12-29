"""Regression and zero-leakage tests for shared.quantile_eval and shared.quantile_pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dependencies.dependencies import get_compactor
from shared.quantile_eval import (
    BANK_ORDER,
    diagnosticos_calibracion_por_banco,
    evaluar_oof,
    generar_splits_walk_forward,
    metricas_bloque,
    pinball_loss,
    validar_oof,
    winkler_score,
)
from shared.quantile_pipeline import (
    ENSEMBLE_OOF_COLUMNS,
    aplicar_calibracion_causal,
    aplicar_escala_target,
    calcular_factor_escala,
    cargar_oof_ensemble,
    exportar_oof_ensemble,
    revertir_escala_cuantiles,
)

ROOT = Path(__file__).resolve().parents[2]
GOLD_PATH = ROOT / "data" / "gold_market_sentiment_2010_2023.parquet"
H01_OOF_PATH = ROOT / "data" / "experiments" / "oof_lgbm_hibrido_s10_h01_optuna_reg_gold52.parquet"
C01_OOF_PATH = ROOT / "data" / "experiments" / "oof_lgbm_hibrido_s10_h01_c01_sym_w120_gold52.parquet"


def _synthetic_panel(n_dates: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020-01-02", periods=n_dates, freq="B")
    rows_oof, rows_ref = [], []
    for dt in dates:
        vix = float(rng.uniform(14.0, 35.0))
        kre = float(rng.uniform(0.008, 0.025))
        for tk in BANK_ORDER:
            rv5 = float(rng.uniform(0.008, 0.025))
            y = float(rng.normal(0.0, 0.012))
            q10, q90 = -0.012, 0.012
            rows_oof.append({"session_date": dt, "ticker": tk, "fold": 2020, "y_true": y, "q10": q10, "q90": q90})
            rows_ref.append({
                "session_date": dt,
                "ticker": tk,
                "target_overnight_gap": y,
                "vix_close_t1": vix,
                "kre_rv_20d_t1": kre,
                "rv_5d": rv5,
                "sec_8k_is_earnings_today": 0,
                "sec_8k_sent_t0": np.nan,
                "cpi_core_accel_z_t0": np.nan,
                "days_to_next_nfp": 5,
                "days_since_last_fomc": 10,
            })
    return pd.DataFrame(rows_oof), pd.DataFrame(rows_ref)


def test_winkler_pinball_identity_and_crossing_contract() -> None:
    y = np.array([-0.02, 0.0, 0.015, 0.03])
    q10 = np.array([-0.01, -0.01, -0.01, -0.01])
    q90 = np.array([0.01, 0.01, 0.01, 0.01])
    w = winkler_score(y, q10, q90, alpha=0.20)
    pm = 0.5 * (pinball_loss(y, q10, 0.10) + pinball_loss(y, q90, 0.90))
    assert np.isclose(w, 20.0 * pm, atol=1e-12)

    df_cross = pd.DataFrame({
        "session_date": pd.date_range("2020-01-02", periods=5, freq="B"),
        "ticker": ["JPM"] * 5,
        "fold": [2020] * 5,
        "y_true": [0.0, 0.01, -0.01, 0.005, -0.005],
        "q10": [-0.01, -0.01, -0.01, -0.01, 0.02],
        "q90": [0.01, 0.01, 0.01, 0.01, 0.01],
    })
    m = metricas_bloque(df_cross)
    assert m["crossing_n"] == 1
    assert np.isnan(m["winkler_bps"])
    assert np.isnan(m["width_mean_%"])
    assert np.isfinite(m["winkler_valid_bps"])
    assert np.isfinite(m["width_mean_valid_%"])


def test_scaler_and_inverse_transform_roundtrip() -> None:
    _, df_ref = _synthetic_panel(10)
    s = calcular_factor_escala(df_ref, "S10")
    y = df_ref["target_overnight_gap"].to_numpy(dtype=float)
    z = aplicar_escala_target(y, s)
    q10_r, q90_r = revertir_escala_cuantiles(z, z, s)
    assert np.allclose(q10_r, y, atol=1e-15)
    assert np.allclose(q90_r, y, atol=1e-15)


def test_causal_calibration_has_zero_same_day_or_future_leakage() -> None:
    df_oof, df_ref = _synthetic_panel(30)
    cal_a, _, _ = aplicar_calibracion_causal(df_oof, df_ref, mode="symmetric", space="s10_normalized", window=15)

    # Perturb y_true on day 20 (0-indexed) and all future days -> day 20 predictions must be bit-for-bit identical
    target_date = sorted(df_oof["session_date"].unique())[20]
    df_oof_mod = df_oof.copy()
    mask_future = df_oof_mod["session_date"] >= target_date
    df_oof_mod.loc[mask_future, "y_true"] = df_oof_mod.loc[mask_future, "y_true"] + 0.50
    cal_b, _, _ = aplicar_calibracion_causal(df_oof_mod, df_ref, mode="symmetric", space="s10_normalized", window=15)

    day_a = cal_a[cal_a["session_date"] == target_date]
    day_b = cal_b[cal_b["session_date"] == target_date]
    assert np.array_equal(day_a["q10"].to_numpy(), day_b["q10"].to_numpy())
    assert np.array_equal(day_a["q90"].to_numpy(), day_b["q90"].to_numpy())


def test_ensemble_oof_export_roundtrip(tmp_path: Path) -> None:
    df_oof, df_ref = _synthetic_panel(25)
    cal_df, cal_log, _ = aplicar_calibracion_causal(df_oof, df_ref, mode="symmetric", space="s10_normalized", window=10)
    pq_path, meta_path = exportar_oof_ensemble(
        df_oof_raw=df_oof,
        df_ref=df_ref,
        model_family="test_family",
        experiment_id="test_exp_gold52",
        output_dir=tmp_path,
        dataset_sha256="dummy_sha",
        scaler_code="S10",
        df_oof_cal=cal_df,
        df_calib_log=cal_log,
    )
    assert pq_path.is_file() and meta_path.is_file()
    loaded = cargar_oof_ensemble(pq_path)
    assert tuple(loaded.columns) == ENSEMBLE_OOF_COLUMNS
    assert len(loaded) == len(df_oof)
    assert loaded["is_warmup"].sum() == 10 * len(BANK_ORDER)


@pytest.mark.skipif(not (GOLD_PATH.is_file() and H01_OOF_PATH.is_file() and C01_OOF_PATH.is_file()), reason="Local artifacts unavailable")
def test_regression_reproduces_h01_and_c01_exact_metrics() -> None:
    comp = get_compactor()
    df_gold = pd.DataFrame(comp.decompact(GOLD_PATH.read_bytes()))
    df_gold["session_date"] = pd.to_datetime(df_gold["session_date"])
    df_gold["year"] = df_gold["session_date"].dt.year

    oof_h01 = pd.DataFrame(comp.decompact(H01_OOF_PATH.read_bytes()))
    oof_h01["session_date"] = pd.to_datetime(oof_h01["session_date"])
    oof_c01_saved = pd.DataFrame(comp.decompact(C01_OOF_PATH.read_bytes()))
    oof_c01_saved["session_date"] = pd.to_datetime(oof_c01_saved["session_date"])

    # Verify Walk-Forward split sizes
    splits = generar_splits_walk_forward(df_gold)
    assert sum(len(va) for _, _, va in splits) == 7548

    # Verify H01 metrics match reference
    sl_h01, _, _ = evaluar_oof(oof_h01, df_gold)
    assert abs(sl_h01.loc["Global (2019-2023)", "winkler_bps"] - 431.5920) < 1e-3
    assert abs(sl_h01.loc["Global (2019-2023)", "coverage_80_%"] - 78.4579) < 1e-3
    assert int(sl_h01.loc["Global (2019-2023)", "crossing_n"]) == 0

    # Verify modularized C01_120 reproduces saved C01_120 OOF bit-for-bit
    oof_c01_recalc, _, _ = aplicar_calibracion_causal(oof_h01, df_gold, mode="symmetric", space="s10_normalized", window=120)
    validar_oof(oof_c01_recalc)
    assert np.allclose(oof_c01_recalc["q10"].to_numpy(), oof_c01_saved["q10"].to_numpy(), atol=1e-12)
    assert np.allclose(oof_c01_recalc["q90"].to_numpy(), oof_c01_saved["q90"].to_numpy(), atol=1e-12)
    sl_c01, _, _ = evaluar_oof(oof_c01_recalc, df_gold)
    assert abs(sl_c01.loc["Global (2019-2023)", "winkler_bps"] - 429.3170) < 1e-3
    assert abs(sl_c01.loc["Global (2019-2023)", "coverage_80_%"] - 80.0609) < 1e-3
    diag = diagnosticos_calibracion_por_banco(oof_c01_recalc)
    assert len(diag) == 6
