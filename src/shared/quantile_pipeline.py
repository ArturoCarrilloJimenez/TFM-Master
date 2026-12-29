"""Model-agnostic adaptive scalers, causal conformal calibration, and common ensemble OOF storage.

Reuses the project ParquetCompactor (Parquet ZSTD) and enforces strict PIT/zero-leakage guarantees.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from dependencies.dependencies import get_compactor
from shared.quantile_eval import (
    OOS_COLUMNS,
    event_mask,
    json_safe,
    oof_fingerprints,
    sorted_oof,
    unir_contexto_oof,
    validar_oof,
)

SCALE_FLOOR: float = 1e-4
TRADING_DAYS_YEAR: float = 252.0
VIX_DAILY_DENOM: float = float(100.0 * np.sqrt(TRADING_DAYS_YEAR))
PARKINSON_DENOM: float = float(np.sqrt(4.0 * np.log(2.0)))
BETA_CLIP_MIN: float = 0.7
BETA_CLIP_MAX: float = 2.5

ENSEMBLE_OOF_COLUMNS: tuple[str, ...] = (
    "session_date",
    "ticker",
    "fold",
    "model_family",
    "experiment_id",
    "y_true",
    "q10_raw",
    "q90_raw",
    "q10_cal",
    "q90_cal",
    "scale_factor",
    "scaler_code",
    "is_warmup",
    "is_event",
    "is_earnings",
    "is_vix_gt25",
)


def vix_diario(df: pd.DataFrame) -> np.ndarray:
    """Convert annualized VIX close (t-1) to daily decimal volatility."""
    return df["vix_close_t1"].to_numpy(dtype=float) / VIX_DAILY_DENOM


def vix_banco(df: pd.DataFrame) -> np.ndarray:
    """Scale daily VIX by clipped 60-day SPX beta."""
    beta = np.clip(df["beta_spx_60d"].to_numpy(dtype=float), BETA_CLIP_MIN, BETA_CLIP_MAX)
    return vix_diario(df) * beta


def parkinson_diario(df: pd.DataFrame) -> np.ndarray:
    """Convert prior-session high-low range to Parkinson daily decimal volatility."""
    return df["range_1d_t1"].to_numpy(dtype=float) / PARKINSON_DENOM


SCALER_SPECS: dict[str, dict[str, Any]] = {
    "S01": {
        "label": "S01 rv_5d",
        "formula": "max(rv_5d, 1e-4)",
        "columns": ["rv_5d"],
        "fn": lambda df: df["rv_5d"].to_numpy(dtype=float),
    },
    "S04": {
        "label": "S04 VIX diario",
        "formula": "max(vix_close_t1 / (100 * sqrt(252)), 1e-4)",
        "columns": ["vix_close_t1"],
        "fn": vix_diario,
    },
    "S10": {
        "label": "S10 (VIX_d + KRE_rv20 + rv_5d)/3",
        "formula": "max((VIX_diario + kre_rv_20d_t1 + rv_5d) / 3, 1e-4)",
        "columns": ["vix_close_t1", "kre_rv_20d_t1", "rv_5d"],
        "fn": lambda df: (vix_diario(df) + df["kre_rv_20d_t1"].to_numpy(dtype=float) + df["rv_5d"].to_numpy(dtype=float)) / 3.0,
    },
}


def calcular_factor_escala(df: pd.DataFrame, scaler_code: str = "S10") -> np.ndarray:
    """Compute and strictly validate a causal positive daily volatility scaling factor."""
    if scaler_code not in SCALER_SPECS:
        raise ValueError(f"Escalador desconocido: {scaler_code!r}. Disponibles: {sorted(SCALER_SPECS)}")
    spec = SCALER_SPECS[scaler_code]
    missing = [c for c in spec["columns"] if c not in df.columns]
    if missing:
        raise ValueError(f"Escalador {scaler_code}: faltan columnas {missing}.")
    if df[spec["columns"]].isna().any().any():
        raise ValueError(f"Escalador {scaler_code}: valores ausentes detectados; no se imputa.")
    raw = np.asarray(spec["fn"](df), dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError(f"Escalador {scaler_code}: valores no finitos.")
    scale = np.maximum(raw, SCALE_FLOOR)
    if not np.isfinite(scale).all() or (scale <= 0.0).any():
        raise ValueError(f"Escalador {scaler_code}: escala no positiva tras aplicar suelo.")
    return scale


def aplicar_escala_target(y: np.ndarray | pd.Series, scale: np.ndarray) -> np.ndarray:
    """Normalize target returns by a validated positive scale factor: z = y / s."""
    y_arr = np.asarray(y, dtype=float)
    s_arr = np.asarray(scale, dtype=float)
    if not np.isfinite(y_arr).all() or not np.isfinite(s_arr).all() or (s_arr <= 0.0).any():
        raise ValueError("Target o factor de escala invalido en aplicar_escala_target.")
    return y_arr / s_arr


def revertir_escala_cuantiles(
    q10_norm: np.ndarray,
    q90_norm: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Revert normalized quantile predictions back to original return space: q = q_norm * s."""
    s_arr = np.asarray(scale, dtype=float)
    q10 = np.asarray(q10_norm, dtype=float) * s_arr
    q90 = np.asarray(q90_norm, dtype=float) * s_arr
    if not (np.isfinite(q10).all() and np.isfinite(q90).all()):
        raise ValueError("Predicciones no finitas tras revertir el escalado.")
    return q10, q90


def aplicar_calibracion_causal(
    df_oof: pd.DataFrame,
    df_ref: pd.DataFrame,
    *,
    mode: str = "symmetric",
    space: str = "s10_normalized",
    window: int = 120,
    scaler_code: str = "S10",
    min_regime_dates: int = 30,
    shrinkage_k: float = 60.0,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Apply strictly causal date-by-date conformal quantile calibration across all 6 banks.

    Args:
        df_oof: Raw OOF DataFrame with required OOF columns.
        df_ref: Gold reference DataFrame providing causal scale features and ``vix_close_t1``.
        mode: ``"none"``, ``"symmetric"``, ``"asymmetric"``, or ``"regime_asymmetric"``.
        space: ``"s10_normalized"`` or ``"original"``.
        window: Rolling lookback window in past trading sessions (also used as explicit warm-up).
        scaler_code: Scaler used when ``space == "s10_normalized"``.
        min_regime_dates: Minimum past regime dates before fallback in ``regime_asymmetric``.
        shrinkage_k: Conservative shrinkage constant in ``regime_asymmetric``.

    Returns:
        Tuple ``(df_oof_calibrated, df_daily_log, elapsed_seconds)``.
    """
    t0 = time.perf_counter()
    base = sorted_oof(df_oof)
    ctx_cols = ["session_date", "ticker", "vix_close_t1", "kre_rv_20d_t1", "rv_5d"]
    ref_ctx = df_ref[[c for c in ctx_cols if c in df_ref.columns]].copy()
    ref_ctx["session_date"] = pd.to_datetime(ref_ctx["session_date"]).dt.normalize()
    panel = base.merge(ref_ctx, on=["session_date", "ticker"], how="left", validate="one_to_one")
    panel = panel.sort_values(["session_date", "ticker"]).reset_index(drop=True)

    if mode == "none":
        return panel[list(OOS_COLUMNS)].copy(), pd.DataFrame(), 0.0

    use_s10 = space == "s10_normalized"
    scale_all = calcular_factor_escala(panel, scaler_code) if use_s10 else np.ones(len(panel), dtype=float)
    y_sp = panel["y_true"].to_numpy(dtype=float) / scale_all
    q10_sp = panel["q10"].to_numpy(dtype=float) / scale_all
    q90_sp = panel["q90"].to_numpy(dtype=float) / scale_all

    score_low_all = q10_sp - y_sp
    score_high_all = y_sp - q90_sp
    score_sym_all = np.maximum(score_low_all, score_high_all)
    regime_all = (panel["vix_close_t1"].to_numpy(dtype=float) > 25.0).astype(int)

    dates_unique = panel["session_date"].drop_duplicates().sort_values().to_numpy()
    date_groups = panel.groupby("session_date", sort=True).indices

    q10_cal = panel["q10"].to_numpy(dtype=float).copy()
    q90_cal = panel["q90"].to_numpy(dtype=float).copy()
    daily_logs = []

    past_low: list[np.ndarray] = []
    past_high: list[np.ndarray] = []
    past_sym: list[np.ndarray] = []
    past_reg: list[int] = []

    for dt in dates_unique:
        idx_t = date_groups[dt]
        fold_t = int(panel["fold"].iloc[idx_t[0]])
        reg_t = int(regime_all[idx_t[0]])

        if len(past_sym) < window:
            d_low = d_high = 0.0
            used_fb, n_reg_dates, lam, is_warmup = False, 0, 0.0, True
        else:
            is_warmup = False
            win_low = past_low[-window:]
            win_high = past_high[-window:]
            win_sym = past_sym[-window:]
            win_reg = past_reg[-window:]
            arr_low_g = np.concatenate(win_low)
            arr_high_g = np.concatenate(win_high)
            arr_sym_g = np.concatenate(win_sym)

            if mode == "symmetric":
                d_sym = float(np.quantile(arr_sym_g, 0.80))
                d_low, d_high = d_sym, d_sym
                used_fb, n_reg_dates, lam = False, window, 0.0
            elif mode == "asymmetric":
                d_low = float(np.quantile(arr_low_g, 0.90))
                d_high = float(np.quantile(arr_high_g, 0.90))
                used_fb, n_reg_dates, lam = False, window, 0.0
            elif mode == "regime_asymmetric":
                d_low_g = float(np.quantile(arr_low_g, 0.90))
                d_high_g = float(np.quantile(arr_high_g, 0.90))
                reg_pos = [k for k, r in enumerate(win_reg) if r == reg_t]
                n_reg_dates = len(reg_pos)
                if n_reg_dates < min_regime_dates:
                    d_low, d_high, used_fb, lam = d_low_g, d_high_g, True, 0.0
                else:
                    d_low_r = float(np.quantile(np.concatenate([win_low[k] for k in reg_pos]), 0.90))
                    d_high_r = float(np.quantile(np.concatenate([win_high[k] for k in reg_pos]), 0.90))
                    lam = float(n_reg_dates / (n_reg_dates + shrinkage_k))
                    d_low = lam * d_low_r + (1.0 - lam) * d_low_g
                    d_high = lam * d_high_r + (1.0 - lam) * d_high_g
                    used_fb = False
            else:
                raise ValueError(f"Modo desconocido: {mode!r}")

            q10_cal[idx_t] = (q10_sp[idx_t] - d_low) * scale_all[idx_t]
            q90_cal[idx_t] = (q90_sp[idx_t] + d_high) * scale_all[idx_t]

        delta_w_bps = float(
            np.mean((q90_cal[idx_t] - q10_cal[idx_t]) - (panel["q90"].iloc[idx_t].to_numpy() - panel["q10"].iloc[idx_t].to_numpy()))
            * 10_000.0
        )
        daily_logs.append({
            "session_date": pd.Timestamp(dt),
            "fold": fold_t,
            "regime_stress": reg_t,
            "warmup": is_warmup,
            "used_fallback": used_fb,
            "n_regime_dates": n_reg_dates,
            "lambda_regime": lam,
            "delta_low": d_low,
            "delta_high": d_high,
            "delta_width_bps": delta_w_bps,
        })

        past_low.append(score_low_all[idx_t])
        past_high.append(score_high_all[idx_t])
        past_sym.append(score_sym_all[idx_t])
        past_reg.append(reg_t)

    oof_out = panel[list(OOS_COLUMNS)].copy()
    oof_out["q10"] = q10_cal
    oof_out["q90"] = q90_cal
    validar_oof(oof_out)
    return oof_out, pd.DataFrame(daily_logs), time.perf_counter() - t0


def exportar_oof_ensemble(
    *,
    df_oof_raw: pd.DataFrame,
    df_ref: pd.DataFrame,
    model_family: str,
    experiment_id: str,
    output_dir: Path,
    dataset_sha256: str,
    scaler_code: str = "S10",
    df_oof_cal: pd.DataFrame | None = None,
    df_calib_log: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    pit_cutoff_et: str = "09:30",
) -> tuple[Path, Path]:
    """Persist model predictions in the standardized ensemble-ready Parquet ZSTD + JSON schema."""
    raw = sorted_oof(df_oof_raw)
    ctx = unir_contexto_oof(raw, df_ref)
    if df_oof_cal is not None:
        cal = sorted_oof(df_oof_cal)
        if not raw[["session_date", "ticker", "fold"]].equals(cal[["session_date", "ticker", "fold"]]):
            raise ValueError("df_oof_raw y df_oof_cal no estan alineados.")
        q10_cal = cal["q10"].to_numpy(dtype=float)
        q90_cal = cal["q90"].to_numpy(dtype=float)
        cal_fps = oof_fingerprints(cal)
    else:
        q10_cal = raw["q10"].to_numpy(dtype=float)
        q90_cal = raw["q90"].to_numpy(dtype=float)
        cal_fps = oof_fingerprints(raw)

    # Obtener scale_factor desde df_ref
    scale_cols = ["session_date", "ticker", "vix_close_t1", "kre_rv_20d_t1", "rv_5d"]
    ref_s = df_ref[[c for c in scale_cols if c in df_ref.columns]].copy()
    ref_s["session_date"] = pd.to_datetime(ref_s["session_date"]).dt.normalize()
    joined_s = raw[["session_date", "ticker"]].merge(ref_s, on=["session_date", "ticker"], how="left", validate="one_to_one")
    scale_factor = calcular_factor_escala(joined_s, scaler_code) if scaler_code != "NONE" else np.ones(len(raw), dtype=float)

    if df_calib_log is not None and not df_calib_log.empty:
        wu_map = df_calib_log.assign(session_date=pd.to_datetime(df_calib_log["session_date"]).dt.normalize()).set_index("session_date")["warmup"]
        is_warmup = raw["session_date"].map(wu_map).fillna(False).astype(bool).to_numpy()
    else:
        is_warmup = np.zeros(len(raw), dtype=bool)

    ev_mask = event_mask(ctx).astype(bool).to_numpy()
    out_df = pd.DataFrame({
        "session_date": raw["session_date"].dt.date,
        "ticker": raw["ticker"].to_numpy(),
        "fold": raw["fold"].astype(int).to_numpy(),
        "model_family": model_family,
        "experiment_id": experiment_id,
        "y_true": raw["y_true"].to_numpy(dtype=float),
        "q10_raw": raw["q10"].to_numpy(dtype=float),
        "q90_raw": raw["q90"].to_numpy(dtype=float),
        "q10_cal": q10_cal,
        "q90_cal": q90_cal,
        "scale_factor": scale_factor,
        "scaler_code": scaler_code,
        "is_warmup": is_warmup,
        "is_event": ev_mask,
        "is_earnings": (ctx["sec_8k_is_earnings_today"] == 1).astype(bool).to_numpy(),
        "is_vix_gt25": (ctx["vix_close_t1"] > 25.0).astype(bool).to_numpy(),
    })[list(ENSEMBLE_OOF_COLUMNS)]

    output_dir.mkdir(parents=True, exist_ok=True)
    pq_path = output_dir / f"ensemble_oof_{experiment_id}.parquet"
    meta_path = output_dir / f"ensemble_meta_{experiment_id}.json"

    comp = get_compactor()
    pq_path.write_bytes(comp.compact(out_df.to_dict(orient="records")))
    meta = json_safe({
        "schema_version": "1.0",
        "model_family": model_family,
        "experiment_id": experiment_id,
        "dataset_sha256": dataset_sha256,
        "pit_cutoff_et": pit_cutoff_et,
        "scaler_code": scaler_code,
        "has_calibration": df_oof_cal is not None,
        "n_rows": int(len(out_df)),
        "columns": list(ENSEMBLE_OOF_COLUMNS),
        "raw_fingerprints": oof_fingerprints(raw),
        "cal_fingerprints": cal_fps,
        "config": config or {},
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return pq_path, meta_path


def cargar_oof_ensemble(parquet_path: Path) -> pd.DataFrame:
    """Load and validate an ensemble-ready OOF Parquet file via ParquetCompactor."""
    comp = get_compactor()
    df = pd.DataFrame(comp.decompact(parquet_path.read_bytes()))
    missing = [c for c in ENSEMBLE_OOF_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas del esquema comun de ensemble: {missing}")
    df["session_date"] = pd.to_datetime(df["session_date"]).dt.normalize()
    return df[list(ENSEMBLE_OOF_COLUMNS)]
