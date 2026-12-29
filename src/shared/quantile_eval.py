"""Model-agnostic Walk-Forward, PIT validation, quantile metrics, and paired bootstrap utilities.

Designed for reuse across LightGBM, CatBoost, XGBoost, LightGBM-LSS, NGBoost, QRF, and ensembles
without altering validated mathematical definitions.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

from gold.etl_gold import GOLD_COLUMNS, GOLD_FEATURE_COLUMNS, GOLD_TARGET_COLUMN

QUANTILES: tuple[float, float] = (0.10, 0.90)
BANK_ORDER: tuple[str, ...] = ("BAC", "C", "GS", "JPM", "MS", "WFC")
OOF_KEYS: tuple[str, str] = ("session_date", "ticker")
OOF_REQUIRED: tuple[str, ...] = ("session_date", "ticker", "fold", "y_true", "q10", "q90")
OOS_COLUMNS: tuple[str, ...] = ("session_date", "ticker", "fold", "y_true", "q10", "q90")
FEATURES_HIBRIDO_PROD: list[str] = [c for c in GOLD_FEATURE_COLUMNS if c != "news_sent_date_only_t0"]


def json_safe(value: Any) -> Any:
    """Convert NumPy scalars and non-finite floats into JSON-compliant primitives."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def validar_contrato_gold_pit(df_gold: pd.DataFrame) -> dict[str, Any]:
    """Validate Gold52 schema, 6-bank panel uniqueness, chronological order, and PIT cutoff readiness.

    Args:
        df_gold: Gold DataFrame loaded from canonical Parquet (with or without auxiliary ``year`` column).

    Returns:
        Summary dictionary with row/column counts, date span, and bank panel verification.
    """
    contract_cols = [c for c in df_gold.columns if c != "year"]
    if contract_cols != list(GOLD_COLUMNS):
        missing = [c for c in GOLD_COLUMNS if c not in contract_cols]
        extra = [c for c in contract_cols if c not in GOLD_COLUMNS]
        raise ValueError(f"Esquema Gold distinto del contrato: missing={missing}, extra={extra}")
    if len(GOLD_COLUMNS) != 55 or len(GOLD_FEATURE_COLUMNS) != 52:
        raise ValueError("El contrato Gold debe declarar 55 columnas y 52 features.")

    dates = pd.to_datetime(df_gold["session_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Gold contiene fechas invalidas en session_date.")
    norm_keys = pd.DataFrame({"session_date": dates.dt.normalize(), "ticker": df_gold["ticker"].to_numpy()})
    if norm_keys.duplicated(list(OOF_KEYS)).any():
        raise ValueError("Gold contiene claves duplicadas (session_date, ticker).")
    if set(df_gold["ticker"].unique()) != set(BANK_ORDER):
        raise ValueError(f"Gold debe contener exactamente {BANK_ORDER}.")
    if "ticker" in FEATURES_HIBRIDO_PROD:
        raise ValueError("ticker no debe aparecer como feature numerica en FEATURES_HIBRIDO_PROD.")

    return {
        "n_rows": int(len(df_gold)),
        "n_gold_columns": len(contract_cols),
        "n_features_gold": len(GOLD_FEATURE_COLUMNS),
        "n_features_prod": len(FEATURES_HIBRIDO_PROD),
        "date_min": dates.min().date().isoformat(),
        "date_max": dates.max().date().isoformat(),
        "n_sessions": int(dates.dt.normalize().nunique()),
        "pit_cutoff_et": "09:30",
    }


def generar_splits_walk_forward(
    df: pd.DataFrame,
    test_years: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023),
    mode: str = "expanding",
    window_years: int = 5,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Generate strictly causal Walk-Forward splits grouped by calendar year."""
    if "year" not in df.columns:
        years = pd.to_datetime(df["session_date"]).dt.year
    else:
        years = df["year"]
    splits: list[tuple[int, np.ndarray, np.ndarray]] = []
    for yr in test_years:
        if mode == "expanding":
            train_mask = years < yr
        elif mode == "rolling":
            train_mask = (years >= yr - window_years) & (years < yr)
        else:
            raise ValueError(f"mode invalido: {mode!r}. Usa 'expanding' o 'rolling'.")
        splits.append((yr, np.where(train_mask)[0], np.where(years == yr)[0]))
    return splits


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Compute mean quantile pinball loss in target units (lower is better)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha debe estar estrictamente entre 0 y 1.")
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def winkler_score(y_true: np.ndarray, q10: np.ndarray, q90: np.ndarray, alpha: float = 0.20) -> float:
    """Compute mean Winkler Interval Score for non-crossed intervals (lower is better)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha debe estar estrictamente entre 0 y 1.")
    y, lo, hi = (np.asarray(v, dtype=float) for v in (y_true, q10, q90))
    if np.any(lo > hi):
        raise ValueError("Winkler no se calcula sobre intervalos cruzados.")
    return float(np.mean((hi - lo) + (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))))


def validar_oof(df_oof: pd.DataFrame) -> dict[str, Any]:
    """Validate OOF schema, key uniqueness, and finiteness; report crossings without repairing them."""
    missing = [c for c in OOF_REQUIRED if c not in df_oof.columns]
    if missing:
        raise ValueError(f"Faltan columnas OOF requeridas: {missing}")
    if df_oof[["session_date", "ticker", "fold"]].isna().any().any():
        raise ValueError("Claves OOF o fold contienen valores ausentes.")
    dates = pd.to_datetime(df_oof["session_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("session_date OOF contiene fechas invalidas.")
    norm_keys = pd.DataFrame({"session_date": dates.dt.normalize(), "ticker": df_oof["ticker"].to_numpy()})
    if norm_keys.duplicated(list(OOF_KEYS)).any():
        raise ValueError("Claves OOF duplicadas tras normalizar session_date.")
    numeric_cols = ["y_true", "q10", "q90"] + (["q50"] if "q50" in df_oof.columns else [])
    if not np.isfinite(df_oof[numeric_cols].to_numpy(dtype=float)).all():
        raise ValueError(f"Valores no finitos en columnas OOF: {numeric_cols}")
    crossing = df_oof["q10"].to_numpy(dtype=float) > df_oof["q90"].to_numpy(dtype=float)
    n = len(df_oof)
    return {
        "n": int(n),
        "crossing_n": int(crossing.sum()),
        "crossing_%": float(crossing.mean() * 100.0) if n else float("nan"),
        "valid_interval_n": int((~crossing).sum()),
        "q50_available": "q50" in df_oof.columns,
    }


def sorted_oof(df_oof: pd.DataFrame) -> pd.DataFrame:
    """Validate and return a canonically sorted copy of an OOF DataFrame."""
    validar_oof(df_oof)
    result = df_oof.copy()
    result["session_date"] = pd.to_datetime(result["session_date"]).dt.normalize()
    return result.sort_values(["session_date", "ticker"]).reset_index(drop=True)


def validar_oof_compatibles(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    require_same_crossings: bool = True,
    require_no_crossings: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ensure two OOF DataFrames have identical keys, folds, targets, and crossing policy."""
    a, b = sorted_oof(df_a), sorted_oof(df_b)
    if not a[["session_date", "ticker"]].equals(b[["session_date", "ticker"]]):
        raise ValueError("OOF no comparables: difieren claves (session_date, ticker).")
    if not np.array_equal(a["fold"].to_numpy(), b["fold"].to_numpy()):
        raise ValueError("OOF no comparables: difieren folds.")
    if not np.array_equal(a["y_true"].to_numpy(float), b["y_true"].to_numpy(float)):
        raise ValueError("OOF no comparables: difieren targets.")
    ca = a["q10"].to_numpy(float) > a["q90"].to_numpy(float)
    cb = b["q10"].to_numpy(float) > b["q90"].to_numpy(float)
    if require_same_crossings and not np.array_equal(ca, cb):
        raise ValueError("OOF no comparables: intervalos invalidos en claves distintas.")
    if require_no_crossings and (ca.any() or cb.any()):
        raise ValueError("Comparacion inferencial N/D: hay cruces originales de cuantiles.")
    return a, b


def fingerprint_oof(df_oof: pd.DataFrame, columns: tuple[str, ...]) -> str:
    """Compute a deterministic SHA-256 fingerprint over selected columns of an OOF frame."""
    ordered = df_oof.copy()
    if "session_date" in ordered:
        ordered["session_date"] = pd.to_datetime(ordered["session_date"]).dt.normalize()
        ordered = ordered.sort_values([c for c in ("session_date", "ticker") if c in ordered])
    hashed = pd.util.hash_pandas_object(ordered[list(columns)], index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def oof_fingerprints(df_oof: pd.DataFrame) -> dict[str, str]:
    """Compute alignment, predictions, and crossing-key SHA-256 fingerprints."""
    ordered = sorted_oof(df_oof)
    alignment = fingerprint_oof(ordered, ("session_date", "ticker", "fold", "y_true"))
    pred_cols = ("session_date", "ticker", "fold", "y_true", "q10", "q90") + (("q50",) if "q50" in ordered else ())
    predictions = fingerprint_oof(ordered, pred_cols)
    crossed = ordered.loc[ordered["q10"] > ordered["q90"], ["session_date", "ticker"]]
    crossing_fp = fingerprint_oof(crossed, ("session_date", "ticker"))
    return {
        "oof_alignment_sha256": alignment,
        "oof_predictions_sha256": predictions,
        "crossing_keys_sha256": crossing_fp,
    }


def metricas_bloque(sub: pd.DataFrame) -> dict[str, Any]:
    """Compute full interval metrics without rounding; main Winkler/widths are NaN if crossings exist."""
    n = len(sub)
    metrics: dict[str, Any] = {
        "n": int(n),
        "winkler_bps": float("nan"),
        "winkler_valid_bps": float("nan"),
        "pinball_q10_bps": float("nan"),
        "pinball_q90_bps": float("nan"),
        "pinball_mean_bps": float("nan"),
        "coverage_80_%": float("nan"),
        "coverage_valid_80_%": float("nan"),
        "tail_low_%": float("nan"),
        "tail_high_%": float("nan"),
        "tail_low_n": 0,
        "tail_high_n": 0,
        "cal_error_pp": float("nan"),
        "width_mean_%": float("nan"),
        "width_median_%": float("nan"),
        "width_p90_%": float("nan"),
        "width_mean_valid_%": float("nan"),
        "width_median_valid_%": float("nan"),
        "width_p90_valid_%": float("nan"),
        "mean_lower_exc_bps": float("nan"),
        "mean_upper_exc_bps": float("nan"),
        "crossing_%": float("nan"),
        "crossing_n": 0,
        "valid_interval_n": 0,
    }
    if not n:
        return metrics
    y, lo, hi = (sub[k].to_numpy(dtype=float) for k in ("y_true", "q10", "q90"))
    crossed = lo > hi
    valid = ~crossed
    has_crossings = bool(crossed.any())
    below, above = y < lo, y > hi
    inside = (y >= lo) & (y <= hi)
    p10, p90 = pinball_loss(y, lo, 0.10) * 10_000.0, pinball_loss(y, hi, 0.90) * 10_000.0
    valid_n = int(valid.sum())
    w_valid = winkler_score(y[valid], lo[valid], hi[valid]) * 10_000.0 if valid_n else float("nan")
    widths_valid = (hi[valid] - lo[valid]) * 100.0
    width_mean_valid = float(widths_valid.mean()) if valid_n else float("nan")
    width_median_valid = float(np.median(widths_valid)) if valid_n else float("nan")
    width_p90_valid = float(np.percentile(widths_valid, 90)) if valid_n else float("nan")
    lower_exc, upper_exc = lo[below] - y[below], y[above] - hi[above]
    metrics.update({
        "winkler_bps": float("nan") if has_crossings else w_valid,
        "winkler_valid_bps": w_valid,
        "pinball_q10_bps": p10,
        "pinball_q90_bps": p90,
        "pinball_mean_bps": (p10 + p90) / 2.0,
        "coverage_80_%": float(inside.mean() * 100.0),
        "coverage_valid_80_%": float(inside[valid].mean() * 100.0) if valid_n else float("nan"),
        "tail_low_%": float(below.mean() * 100.0),
        "tail_high_%": float(above.mean() * 100.0),
        "tail_low_n": int(below.sum()),
        "tail_high_n": int(above.sum()),
        "cal_error_pp": float(inside.mean() * 100.0 - 80.0),
        "width_mean_%": float("nan") if has_crossings else width_mean_valid,
        "width_median_%": float("nan") if has_crossings else width_median_valid,
        "width_p90_%": float("nan") if has_crossings else width_p90_valid,
        "width_mean_valid_%": width_mean_valid,
        "width_median_valid_%": width_median_valid,
        "width_p90_valid_%": width_p90_valid,
        "mean_lower_exc_bps": float(lower_exc.mean() * 10_000.0) if len(lower_exc) else float("nan"),
        "mean_upper_exc_bps": float(upper_exc.mean() * 10_000.0) if len(upper_exc) else float("nan"),
        "crossing_%": float(crossed.mean() * 100.0),
        "crossing_n": int(crossed.sum()),
        "valid_interval_n": valid_n,
    })
    return metrics


def event_mask(df: pd.DataFrame) -> pd.Series:
    """Return boolean mask identifying sessions with at least one event or VIX > 25."""
    mask = (
        (df["sec_8k_is_earnings_today"] == 1)
        | df["sec_8k_sent_t0"].notna()
        | df["cpi_core_accel_z_t0"].notna()
        | (df["days_since_last_fomc"] == 1)
        | (df["vix_close_t1"] > 25.0)
    )
    if "days_to_next_nfp" in df:
        mask = mask | (df["days_to_next_nfp"] == 0)
    return mask


def unir_contexto_oof(df_oof: pd.DataFrame, df_ref: pd.DataFrame) -> pd.DataFrame:
    """Join Gold regime context 1:1 onto an OOF DataFrame and verify exact target equality."""
    oof = sorted_oof(df_oof)
    ref = df_ref.copy()
    if ref.duplicated(["session_date", "ticker"]).any():
        raise ValueError("Gold de referencia tiene claves duplicadas.")
    ref["session_date"] = pd.to_datetime(ref["session_date"]).dt.normalize()
    if GOLD_TARGET_COLUMN not in ref:
        raise ValueError(f"Gold no contiene {GOLD_TARGET_COLUMN!r}.")
    ctx_cols = [
        "session_date", "ticker", GOLD_TARGET_COLUMN, "sec_8k_is_earnings_today",
        "sec_8k_sent_t0", "cpi_core_accel_z_t0", "days_to_next_nfp", "days_since_last_fomc", "vix_close_t1",
    ]
    ctx = ref[[c for c in ctx_cols if c in ref.columns]]
    merged = oof.merge(ctx, on=["session_date", "ticker"], how="left", validate="one_to_one", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Claves OOF ausentes en Gold de referencia.")
    if not np.array_equal(merged["y_true"].to_numpy(float), merged[GOLD_TARGET_COLUMN].to_numpy(float)):
        raise ValueError("Target OOF no coincide exactamente con Gold.")
    return merged.drop(columns=["_merge", GOLD_TARGET_COLUMN])


def evaluar_oof(df_oof: pd.DataFrame, df_ref: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate OOF globally, by event/stress regimes, by year, and by bank."""
    m = unir_contexto_oof(df_oof, df_ref)
    event = event_mask(m)
    slices = {
        "Global (2019-2023)": m,
        "Dias con Evento": m[event],
        "Dias sin Evento": m[~event],
        "Earnings (Item 2.02)": m[m["sec_8k_is_earnings_today"] == 1],
        "Alta Volatilidad (VIX>25)": m[m["vix_close_t1"] > 25.0],
    }
    by_slice = pd.DataFrame({k: metricas_bloque(v) for k, v in slices.items()}).T
    by_year = pd.DataFrame({int(k): metricas_bloque(v) for k, v in m.groupby("fold")}).T
    by_year.index.name = "year"
    by_bank = pd.DataFrame({k: metricas_bloque(v) for k, v in m.groupby("ticker")}).T
    by_bank.index.name = "ticker"
    return by_slice, by_year, by_bank


def diagnosticos_calibracion_por_banco(df_oof: pd.DataFrame) -> pd.DataFrame:
    """Compute per-bank Kupiec, Christoffersen Independence, and Conditional Coverage tests."""
    rows = []
    for tk, sub in sorted_oof(df_oof).groupby("ticker", sort=True):
        y, lo, hi = (sub[k].to_numpy(float) for k in ("y_true", "q10", "q90"))
        v = ((y < lo) | (y > hi)).astype(int)
        n, x = len(v), int(v.sum())
        ph = np.clip(x / n, 1e-12, 1.0 - 1e-12) if n else np.nan
        if n >= 20:
            lr_uc = float(max(0.0, -2.0 * (x * np.log(0.20 / ph) + (n - x) * np.log(0.80 / (1.0 - ph)))))
            pk, sk = float(chi2.sf(lr_uc, 1)), "ok"
        else:
            lr_uc, pk, sk = np.nan, np.nan, "N/D: menos de 20 observaciones"

        n00 = int(np.sum((v[:-1] == 0) & (v[1:] == 0)))
        n01 = int(np.sum((v[:-1] == 0) & (v[1:] == 1)))
        n10 = int(np.sum((v[:-1] == 1) & (v[1:] == 0)))
        n11 = int(np.sum((v[:-1] == 1) & (v[1:] == 1)))
        good, bad = n00 + n01, n10 + n11
        pi0 = n01 / good if good else np.nan
        pi1 = n11 / bad if bad else np.nan
        nt = n00 + n01 + n10 + n11
        if nt >= 20 and good and bad:
            pi = np.clip((n01 + n11) / nt, 1e-12, 1.0 - 1e-12)
            p0 = np.clip(pi0, 1e-12, 1.0 - 1e-12)
            p1 = np.clip(pi1, 1e-12, 1.0 - 1e-12)
            li = (n00 + n10) * np.log(1.0 - pi) + (n01 + n11) * np.log(pi)
            ld = n00 * np.log(1.0 - p0) + n01 * np.log(p0) + n10 * np.log(1.0 - p1) + n11 * np.log(p1)
            lr_ind = float(max(0.0, -2.0 * (li - ld)))
            pc, sc = float(chi2.sf(lr_ind, 1)), "ok"
        else:
            lr_ind, pc, sc = np.nan, np.nan, "N/D: transiciones insuficientes"

        if sk == "ok" and sc == "ok":
            pcc, scc = float(chi2.sf(lr_uc + lr_ind, 2)), "ok"
        else:
            pcc, scc = np.nan, "N/D: requiere Kupiec e independencia validos"

        rows.append({
            "ticker": tk,
            "n": n,
            "violations_n": x,
            "coverage_80_%": (1.0 - x / n) * 100.0 if n else np.nan,
            "kupiec_p": pk,
            "kupiec_status": sk,
            "christoffersen_ind_p": pc,
            "christoffersen_status": sc,
            "christoffersen_cc_p": pcc,
            "christoffersen_cc_status": scc,
            "prob_fallo_tras_acierto_%": pi0 * 100.0 if np.isfinite(pi0) else np.nan,
            "prob_fallo_tras_fallo_%": pi1 * 100.0 if np.isfinite(pi1) else np.nan,
            "n_transitions": nt,
        })
    return pd.DataFrame(rows).set_index("ticker")


def bootstrap_bloques_pareados(
    model_daily: np.ndarray,
    bench_daily: np.ndarray,
    *,
    block_length: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Run paired moving-block bootstrap over daily panel-averaged Winkler scores."""
    n = len(model_daily)
    if n < 2 or n_boot < 1 or block_length < 1:
        return {"status": "N/D: observaciones insuficientes", "n_sessions": n}
    length = min(block_length, n)
    n_blocks = int(np.ceil(n / length))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - length + 1, size=(n_boot, n_blocks))
    offsets = np.arange(length)
    ix = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
    wm, wb = model_daily[ix].mean(axis=1), bench_daily[ix].mean(axis=1)
    diff, skill = wm - wb, (1.0 - wm / wb) * 100.0
    return {
        "status": "ok",
        "block_length_sessions": int(length),
        "n_sessions": n,
        "n_boot": n_boot,
        "diff_winkler_bps": float(np.mean(model_daily - bench_daily)),
        "diff_ic95_bps": tuple(np.percentile(diff, [2.5, 97.5]).astype(float)),
        "skill_%": float((1.0 - np.mean(model_daily) / np.mean(bench_daily)) * 100.0),
        "skill_ic95_%": tuple(np.percentile(skill, [2.5, 97.5]).astype(float)),
        "significativo_95": bool(np.percentile(diff, 97.5) < 0.0),
    }


def evaluar_significancia_panel(
    df_modelo: pd.DataFrame,
    df_bench: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    block_length: int = 10,
    sensitivity_lengths: tuple[int, ...] = (5, 10, 20),
    session_calendar: pd.Series | None = None,
) -> dict[str, Any]:
    """Run paired panel moving-block bootstrap preserving cross-sectional bank dependence."""
    a, b = validar_oof_compatibles(df_modelo, df_bench, require_same_crossings=True, require_no_crossings=True)

    def _score(frame: pd.DataFrame) -> np.ndarray:
        y, lo, hi = (frame[k].to_numpy(float) for k in ("y_true", "q10", "q90"))
        return (hi - lo + 10.0 * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))) * 10_000.0

    daily = pd.DataFrame({"session_date": a["session_date"], "ticker": a["ticker"], "model": _score(a), "benchmark": _score(b)})
    ticker_sets = daily.groupby("session_date")["ticker"].agg(lambda values: tuple(sorted(values)))
    if not ticker_sets.map(len).eq(6).all() or ticker_sets.nunique() != 1:
        raise ValueError("Bootstrap N/D: cada sesion debe conservar el mismo panel de seis bancos.")
    daily = daily.groupby("session_date", sort=True)[["model", "benchmark"]].mean()
    if session_calendar is not None:
        calendar = pd.DatetimeIndex(pd.to_datetime(session_calendar).unique()).normalize().unique().sort_values()
        calendar = calendar[(calendar >= daily.index.min()) & (calendar <= daily.index.max())]
        if not calendar.equals(pd.DatetimeIndex(daily.index)):
            raise ValueError("Bootstrap N/D: faltan sesiones Gold en el panel OOF.")
    lengths = sorted(set(sensitivity_lengths) | {block_length})
    results = {
        L: bootstrap_bloques_pareados(
            daily.model.to_numpy(),
            daily.benchmark.to_numpy(),
            block_length=L,
            n_boot=n_boot,
            seed=seed,
        )
        for L in lengths
    }
    return {
        "bootstrap_default": results[block_length],
        "bootstrap_sensitivity": pd.DataFrame.from_dict(results, orient="index").rename_axis("block_length_sessions"),
        "diagnosticos_por_banco": diagnosticos_calibracion_por_banco(a),
        "diagnostico_panel": "Sin p-value agregado: los seis bancos comparten shocks y no son independientes.",
    }


def obtener_o_calcular_bootstrap_pareado(
    oofs: dict[str, pd.DataFrame],
    pairs: tuple[tuple[str, str], ...],
    *,
    cache_path: Path,
    dataset_sha256: str,
    block_length: int = 10,
    sensitivity_lengths: tuple[int, ...] = (5, 10, 20),
    n_boot: int = 2000,
    seed: int = 42,
    session_calendar: pd.Series | None = None,
) -> dict[str, Any]:
    """Reuse or compute paired block bootstrap and persist to an independent JSON file."""
    involved_ids = sorted({eid for pair in pairs for eid in pair})
    oof_fps = {eid: oof_fingerprints(oofs[eid]) for eid in involved_ids}
    params = {
        "block_length": int(block_length),
        "sensitivity_lengths": [int(x) for x in sorted(set(sensitivity_lengths) | {block_length})],
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
    pair_list = [[m, b] for m, b in pairs]

    if cache_path.is_file():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            saved.get("dataset_sha256") == dataset_sha256
            and saved.get("params") == params
            and saved.get("pairs") == pair_list
            and saved.get("oof_fingerprints") == oof_fps
        ):
            return saved

    results: dict[str, Any] = {}
    for model_id, bench_id in pairs:
        sig = evaluar_significancia_panel(
            oofs[model_id],
            oofs[bench_id],
            n_boot=n_boot,
            seed=seed,
            block_length=block_length,
            sensitivity_lengths=sensitivity_lengths,
            session_calendar=session_calendar,
        )
        sens_dict = {str(int(L)): row.to_dict() for L, row in sig["bootstrap_sensitivity"].iterrows()}
        results[f"{model_id}__vs__{bench_id}"] = {
            "model_id": model_id,
            "benchmark_id": bench_id,
            "default": sig["bootstrap_default"],
            "sensitivity": sens_dict,
        }

    payload = json_safe({
        "dataset_sha256": dataset_sha256,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "params": params,
        "pairs": pair_list,
        "oof_fingerprints": oof_fps,
        "results": results,
    })
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return payload
