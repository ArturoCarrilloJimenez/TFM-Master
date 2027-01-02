"""Regression and zero-leakage tests for shared.quantile_eval and shared.quantile_pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dependencies.dependencies import get_compactor
from gold.etl_gold import GOLD_COLUMNS, GOLD_TARGET_COLUMN
from shared.quantile_eval import (
    BANK_ORDER,
    bootstrap_bloques_pareados,
    diagnosticos_calibracion_por_banco,
    evaluar_oof,
    evaluar_significancia_panel,
    generar_splits_walk_forward,
    json_safe,
    metricas_bloque,
    obtener_o_calcular_bootstrap_pareado,
    oof_fingerprints,
    pinball_loss,
    unir_contexto_oof,
    validar_contrato_gold_pit,
    validar_oof,
    validar_oof_compatibles,
    winkler_score,
)
from shared.quantile_pipeline import (
    ENSEMBLE_OOF_COLUMNS,
    SCALE_FLOOR,
    aplicar_calibracion_causal,
    aplicar_escala_target,
    calcular_factor_escala,
    cargar_oof_ensemble,
    exportar_oof_ensemble,
    parkinson_diario,
    revertir_escala_cuantiles,
    vix_banco,
    vix_diario,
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


def _synthetic_gold_contract_df(n_dates: int = 5) -> pd.DataFrame:
    dates = pd.date_range("2020-01-02", periods=n_dates, freq="B")
    rows = []
    for dt in dates:
        for tk in BANK_ORDER:
            row = {col: 0.01 for col in GOLD_COLUMNS}
            row["session_date"] = dt
            row["ticker"] = tk
            rows.append(row)
    return pd.DataFrame(rows, columns=list(GOLD_COLUMNS))


def test_json_safe_and_gold_pit_contract_validation() -> None:
    payload = json_safe({
        1: [np.int64(3), np.float64(1.5), float("nan"), float("inf")],
        "nested": (np.bool_(True), "ok"),
    })
    assert payload == {"1": [3, 1.5, None, None], "nested": [True, "ok"]}

    df_gold = _synthetic_gold_contract_df(4)
    df_with_year = df_gold.assign(year=df_gold["session_date"].dt.year)
    summary = validar_contrato_gold_pit(df_with_year)
    assert summary["n_gold_columns"] == 55
    assert summary["n_features_gold"] == 52
    assert summary["n_features_prod"] == 51
    assert summary["pit_cutoff_et"] == "09:30"

    with pytest.raises(ValueError, match="Esquema Gold distinto"):
        validar_contrato_gold_pit(df_gold.drop(columns=[GOLD_TARGET_COLUMN]))

    bad_dates = df_gold.copy()
    bad_dates["session_date"] = "not-a-date"
    with pytest.raises(ValueError, match="fechas invalidas"):
        validar_contrato_gold_pit(bad_dates)

    dup_gold = pd.concat([df_gold, df_gold.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="claves duplicadas"):
        validar_contrato_gold_pit(dup_gold)

    missing_bank = df_gold[df_gold["ticker"] != "WFC"].copy()
    with pytest.raises(ValueError, match="exactamente"):
        validar_contrato_gold_pit(missing_bank)


def test_walk_forward_splits_expanding_rolling_and_errors() -> None:
    dates = pd.to_datetime(["2017-06-01", "2018-06-01", "2019-06-01", "2020-06-01"])
    df = pd.DataFrame({"session_date": dates})

    exp_splits = generar_splits_walk_forward(df, test_years=(2019, 2020), mode="expanding")
    assert [yr for yr, _, _ in exp_splits] == [2019, 2020]
    assert len(exp_splits[0][1]) == 2 and len(exp_splits[1][1]) == 3

    df_year = df.assign(year=df["session_date"].dt.year)
    roll_splits = generar_splits_walk_forward(df_year, test_years=(2020,), mode="rolling", window_years=2)
    assert roll_splits[0][1].tolist() == [1, 2]
    assert roll_splits[0][2].tolist() == [3]

    with pytest.raises(ValueError, match="mode invalido"):
        generar_splits_walk_forward(df_year, test_years=(2020,), mode="invalid")


def test_metrics_validation_and_compatibility_errors() -> None:
    with pytest.raises(ValueError, match="alpha"):
        pinball_loss(np.array([0.0]), np.array([0.0]), alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        winkler_score(np.array([0.0]), np.array([-0.1]), np.array([0.1]), alpha=1.0)
    with pytest.raises(ValueError, match="cruzados"):
        winkler_score(np.array([0.0]), np.array([0.2]), np.array([0.1]))

    empty_m = metricas_bloque(pd.DataFrame(columns=["y_true", "q10", "q90"]))
    assert empty_m["n"] == 0 and np.isnan(empty_m["winkler_bps"])

    df_oof, _ = _synthetic_panel(5)
    df_with_q50 = df_oof.assign(q50=0.0)
    info = validar_oof(df_with_q50)
    assert info["q50_available"] is True
    fps = oof_fingerprints(df_with_q50)
    assert len(fps["oof_predictions_sha256"]) == 64

    with pytest.raises(ValueError, match="Faltan columnas OOF"):
        validar_oof(df_oof.drop(columns=["q90"]))
    bad_key = df_oof.copy()
    bad_key.loc[0, "ticker"] = None
    with pytest.raises(ValueError, match="valores ausentes"):
        validar_oof(bad_key)
    bad_dt = df_oof.copy()
    bad_dt["session_date"] = "bad-date"
    with pytest.raises(ValueError, match="fechas invalidas"):
        validar_oof(bad_dt)
    with pytest.raises(ValueError, match="duplicadas"):
        validar_oof(pd.concat([df_oof, df_oof.iloc[[0]]], ignore_index=True))
    bad_num = df_oof.copy()
    bad_num.loc[0, "q10"] = np.inf
    with pytest.raises(ValueError, match="no finitos"):
        validar_oof(bad_num)

    a, b = validar_oof_compatibles(df_oof, df_oof.copy())
    assert len(a) == len(b)
    with pytest.raises(ValueError, match="difieren claves"):
        validar_oof_compatibles(df_oof, df_oof.iloc[1:].copy())
    diff_fold = df_oof.copy()
    diff_fold.loc[0, "fold"] = 2021
    with pytest.raises(ValueError, match="difieren folds"):
        validar_oof_compatibles(df_oof, diff_fold)
    diff_y = df_oof.copy()
    diff_y.loc[0, "y_true"] += 0.1
    with pytest.raises(ValueError, match="difieren targets"):
        validar_oof_compatibles(df_oof, diff_y)
    crossed = df_oof.copy()
    crossed.loc[0, "q10"] = 0.05
    crossed.loc[0, "q90"] = 0.01
    with pytest.raises(ValueError, match="intervalos invalidos"):
        validar_oof_compatibles(df_oof, crossed, require_same_crossings=True)
    with pytest.raises(ValueError, match="cruces originales"):
        validar_oof_compatibles(crossed, crossed.copy(), require_no_crossings=True)


def test_evaluar_oof_context_errors_and_diagnostics() -> None:
    df_oof, df_ref = _synthetic_panel(30)
    df_ref.loc[df_ref.index[:6], "sec_8k_is_earnings_today"] = 1
    df_ref.loc[df_ref.index[6:12], "days_to_next_nfp"] = 0
    df_ref.loc[df_ref.index[12:18], "days_since_last_fomc"] = 1

    by_slice, by_year, by_bank = evaluar_oof(df_oof, df_ref)
    assert "Global (2019-2023)" in by_slice.index
    assert int(by_slice.loc["Global (2019-2023)", "n"]) == len(df_oof)
    assert 2020 in by_year.index
    assert set(by_bank.index) == set(BANK_ORDER)

    with pytest.raises(ValueError, match="claves duplicadas"):
        unir_contexto_oof(df_oof, pd.concat([df_ref, df_ref.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError, match=GOLD_TARGET_COLUMN):
        unir_contexto_oof(df_oof, df_ref.drop(columns=[GOLD_TARGET_COLUMN]))
    with pytest.raises(ValueError, match="ausentes en Gold"):
        unir_contexto_oof(df_oof, df_ref.iloc[1:].copy())
    bad_target = df_ref.copy()
    bad_target.loc[0, GOLD_TARGET_COLUMN] += 0.25
    with pytest.raises(ValueError, match="Target OOF no coincide"):
        unir_contexto_oof(df_oof, bad_target)

    diag_ok = diagnosticos_calibracion_por_banco(df_oof)
    assert len(diag_ok) == 6
    assert (diag_ok["kupiec_status"] == "ok").all()

    small_oof, _ = _synthetic_panel(10)
    diag_small = diagnosticos_calibracion_por_banco(small_oof)
    assert (diag_small["kupiec_status"] == "N/D: menos de 20 observaciones").all()
    assert (diag_small["christoffersen_cc_status"] == "N/D: requiere Kupiec e independencia validos").all()


def test_panel_bootstrap_significance_and_cache(tmp_path: Path) -> None:
    nd = bootstrap_bloques_pareados(np.array([1.0]), np.array([1.0]), block_length=5, n_boot=10, seed=1)
    assert nd["status"].startswith("N/D")

    df_model, df_ref = _synthetic_panel(25)
    df_bench = df_model.copy()
    df_bench["q10"] = -0.025
    df_bench["q90"] = 0.025

    sig = evaluar_significancia_panel(
        df_model,
        df_bench,
        n_boot=50,
        seed=42,
        block_length=5,
        sensitivity_lengths=(3, 5),
        session_calendar=df_ref["session_date"],
    )
    assert sig["bootstrap_default"]["status"] == "ok"
    assert list(sig["bootstrap_sensitivity"].index) == [3, 5]

    incomplete = df_model[df_model["ticker"] != "WFC"].copy()
    with pytest.raises(ValueError, match="seis bancos"):
        evaluar_significancia_panel(incomplete, incomplete.copy(), n_boot=10)

    extra_cal = pd.concat([df_ref["session_date"], pd.Series([pd.Timestamp("2020-01-05")])], ignore_index=True)
    with pytest.raises(ValueError, match="faltan sesiones Gold"):
        evaluar_significancia_panel(df_model, df_bench, n_boot=10, session_calendar=extra_cal)

    cache_path = tmp_path / "boot_cache.json"
    oofs = {"m1": df_model, "b0": df_bench}
    res1 = obtener_o_calcular_bootstrap_pareado(
        oofs,
        (("m1", "b0"),),
        cache_path=cache_path,
        dataset_sha256="sha_test",
        block_length=5,
        sensitivity_lengths=(3, 5),
        n_boot=30,
        seed=7,
    )
    assert cache_path.is_file()
    res2 = obtener_o_calcular_bootstrap_pareado(
        oofs,
        (("m1", "b0"),),
        cache_path=cache_path,
        dataset_sha256="sha_test",
        block_length=5,
        sensitivity_lengths=(3, 5),
        n_boot=30,
        seed=7,
    )
    assert res1["generated_at_utc"] == res2["generated_at_utc"]
    assert "m1__vs__b0" in res2["results"]


def test_scalers_helpers_and_validation_errors() -> None:
    df = pd.DataFrame({
        "vix_close_t1": [20.0, 0.0],
        "beta_spx_60d": [0.2, 4.0],
        "range_1d_t1": [0.02, 0.04],
        "rv_5d": [0.015, 0.0],
        "kre_rv_20d_t1": [0.012, 0.0],
    })
    assert np.allclose(vix_banco(df), vix_diario(df) * np.array([0.7, 2.5]))
    assert np.all(parkinson_diario(df) > 0.0)
    assert calcular_factor_escala(df, "S01")[1] == SCALE_FLOOR
    assert calcular_factor_escala(df, "S04")[1] == SCALE_FLOOR

    with pytest.raises(ValueError, match="Escalador desconocido"):
        calcular_factor_escala(df, "S99")
    with pytest.raises(ValueError, match="faltan columnas"):
        calcular_factor_escala(df.drop(columns=["rv_5d"]), "S01")
    df_nan = df.copy()
    df_nan.loc[0, "rv_5d"] = np.nan
    with pytest.raises(ValueError, match="valores ausentes"):
        calcular_factor_escala(df_nan, "S01")
    df_inf = df.copy()
    df_inf.loc[0, "rv_5d"] = np.inf
    with pytest.raises(ValueError, match="no finitos"):
        calcular_factor_escala(df_inf, "S01")

    with pytest.raises(ValueError, match="invalido"):
        aplicar_escala_target(np.array([0.01]), np.array([0.0]))
    with pytest.raises(ValueError, match="no finitas"):
        revertir_escala_cuantiles(np.array([np.nan]), np.array([1.0]), np.array([0.01]))


def test_causal_calibration_all_modes_and_export_branches(tmp_path: Path) -> None:
    df_oof, df_ref = _synthetic_panel(35)
    # Force structured stress vs calm regimes so regime_asymmetric hits both fallback and shrinkage
    dates = sorted(df_ref["session_date"].unique())
    stress_dates = set(dates[:12])
    df_ref["vix_close_t1"] = np.where(df_ref["session_date"].isin(stress_dates), 30.0, 18.0)

    out_none, log_none, elapsed_none = aplicar_calibracion_causal(df_oof, df_ref, mode="none")
    assert log_none.empty and elapsed_none == 0.0
    assert len(out_none) == len(df_oof)

    out_orig, _, _ = aplicar_calibracion_causal(df_oof, df_ref, mode="symmetric", space="original", window=10)
    assert len(out_orig) == len(df_oof)

    out_asym, log_asym, _ = aplicar_calibracion_causal(df_oof, df_ref, mode="asymmetric", window=10)
    assert len(out_asym) == len(df_oof) and len(log_asym) == 35

    out_reg, log_reg, _ = aplicar_calibracion_causal(
        df_oof,
        df_ref,
        mode="regime_asymmetric",
        window=15,
        min_regime_dates=5,
        shrinkage_k=10.0,
    )
    assert len(out_reg) == len(df_oof)
    post_warmup = log_reg[~log_reg["warmup"]]
    assert post_warmup["lambda_regime"].max() > 0.0

    _, log_fb, _ = aplicar_calibracion_causal(
        df_oof,
        df_ref,
        mode="regime_asymmetric",
        window=15,
        min_regime_dates=20,
    )
    assert log_fb.loc[~log_fb["warmup"], "used_fallback"].all()

    with pytest.raises(ValueError, match="Modo desconocido"):
        aplicar_calibracion_causal(df_oof, df_ref, mode="bad_mode", window=5)

    # Export without calibration and with scaler_code="NONE"
    pq_none, meta_none = exportar_oof_ensemble(
        df_oof_raw=df_oof,
        df_ref=df_ref,
        model_family="test_family",
        experiment_id="exp_raw_only",
        output_dir=tmp_path,
        dataset_sha256="sha_raw",
        scaler_code="NONE",
    )
    loaded_none = cargar_oof_ensemble(pq_none)
    assert (loaded_none["scale_factor"] == 1.0).all()
    assert not loaded_none["is_warmup"].any()
    assert meta_none.is_file()

    # Misaligned calibration DataFrame
    with pytest.raises(ValueError, match="no estan alineados"):
        exportar_oof_ensemble(
            df_oof_raw=df_oof,
            df_ref=df_ref,
            model_family="test_family",
            experiment_id="exp_bad",
            output_dir=tmp_path,
            dataset_sha256="sha_raw",
            df_oof_cal=df_oof.iloc[1:].copy(),
        )

    # Invalid parquet schema on load
    bad_pq = tmp_path / "bad_ensemble.parquet"
    bad_pq.write_bytes(get_compactor().compact([{"session_date": "2020-01-02", "ticker": "JPM"}]))
    with pytest.raises(ValueError, match="Faltan columnas del esquema comun"):
        cargar_oof_ensemble(bad_pq)
