"""Métricas cuantílicas, evaluación estratificada y contrastes bootstrap."""

from typing import Any

import numpy as np
import pandas as pd


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Calcula la *Pinball Loss* (check loss) media para el cuantil `alpha`."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha debe estar en (0, 1), recibido: {alpha}")
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    diff = y_t - y_p
    loss = np.maximum(alpha * diff, (alpha - 1.0) * diff)
    return float(np.mean(loss))


def pinball_loss_per_obs(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> np.ndarray:
    """Devuelve el vector de *Pinball Loss* por observación (útil para bootstrap pareado)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    diff = y_t - y_p
    return np.maximum(alpha * diff, (alpha - 1.0) * diff)


def winkler_score(
    y_true: np.ndarray,
    q_low: np.ndarray,
    q_high: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Calcula el *Winkler / Interval Score* medio para una banda de confianza `(1 - alpha)`.

    Premia intervalos estrechos y penaliza con `2 / alpha` cada desviación fuera de `[q_low, q_high]`.
    Para `[q10, q90]`, `alpha = 0.20` (cobertura nominal del 80 %).
    """
    return float(np.mean(winkler_score_per_obs(y_true, q_low, q_high, alpha=alpha)))


def winkler_score_per_obs(
    y_true: np.ndarray,
    q_low: np.ndarray,
    q_high: np.ndarray,
    alpha: float = 0.20,
) -> np.ndarray:
    """Devuelve el *Winkler Score* por observación."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha debe estar en (0, 1), recibido: {alpha}")
    y_t = np.asarray(y_true, dtype=float)
    lo = np.asarray(q_low, dtype=float)
    hi = np.asarray(q_high, dtype=float)
    width = hi - lo
    below = np.maximum(lo - y_t, 0.0)
    above = np.maximum(y_t - hi, 0.0)
    return width + (2.0 / alpha) * (below + above)


def empirical_coverage(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray) -> float:
    """Proporción de observaciones reales dentro del túnel `[q_low, q_high]`."""
    y_t = np.asarray(y_true, dtype=float)
    lo = np.asarray(q_low, dtype=float)
    hi = np.asarray(q_high, dtype=float)
    return float(np.mean((y_t >= lo) & (y_t <= hi)))


def crossing_rate(
    q_low: np.ndarray,
    q_high: np.ndarray,
    q_mid: np.ndarray | None = None,
) -> float:
    """Proporción de observaciones con cruce de cuantiles (`q_low > q_high` o fuera de orden con `q_mid`)."""
    lo = np.asarray(q_low, dtype=float)
    hi = np.asarray(q_high, dtype=float)
    crossed = lo > hi
    if q_mid is not None:
        mid = np.asarray(q_mid, dtype=float)
        crossed = crossed | (lo > mid) | (mid > hi)
    return float(np.mean(crossed))


def marcar_dias_evento(df_context: pd.DataFrame, vix_threshold: float = 25.0) -> pd.Series:
    """Identifica sesiones de alto impacto (Días con Evento) para evaluación estratificada.

    Se marca como Día con Evento si ocurre al menos una de las siguientes condiciones
    (respetando las columnas presentes en `df_context`):
    - Publicación de resultados (`sec_8k_is_earnings_today == 1`) o 8-K overnight (`sec_8k_has_overnight_t0 == 1`).
    - Día de IPC (`cpi_core_accel_z_t0` no nulo o `is_cpi_day == 1`).
    - Ventana FOMC inmediata (`days_to_next_fomc == 0` o `days_since_last_fomc <= 1` o `is_fomc_prev_day == 1`).
    - Régimen de estrés de mercado (`vix_close_t1 >= vix_threshold`).
    """
    mask = pd.Series(False, index=df_context.index, dtype=bool)

    if "sec_8k_is_earnings_today" in df_context.columns:
        mask = mask | (df_context["sec_8k_is_earnings_today"] == 1)
    if "sec_8k_has_overnight_t0" in df_context.columns:
        mask = mask | (df_context["sec_8k_has_overnight_t0"] == 1)
    if "cpi_core_accel_z_t0" in df_context.columns:
        mask = mask | df_context["cpi_core_accel_z_t0"].notna()
    elif "is_cpi_day" in df_context.columns:
        mask = mask | (df_context["is_cpi_day"] == 1)

    if "days_to_next_fomc" in df_context.columns:
        mask = mask | (df_context["days_to_next_fomc"] == 0)
    if "days_since_last_fomc" in df_context.columns:
        mask = mask | (df_context["days_since_last_fomc"] <= 1)
    elif "is_fomc_prev_day" in df_context.columns:
        mask = mask | (df_context["is_fomc_prev_day"] == 1)

    if "vix_close_t1" in df_context.columns:
        mask = mask | (df_context["vix_close_t1"].astype(float) >= vix_threshold)

    return mask


def calcular_metricas_bloque(
    df_oof: pd.DataFrame,
    alpha_low: float = 0.10,
    alpha_mid: float = 0.50,
    alpha_high: float = 0.90,
) -> dict[str, float | int]:
    """Calcula el conjunto estándar de métricas cuantílicas sobre un bloque OOS."""
    if df_oof.empty:
        return {"n_obs": 0}

    y_true = df_oof["y_true"].to_numpy(dtype=float)
    q10 = df_oof["q10"].to_numpy(dtype=float)
    q90 = df_oof["q90"].to_numpy(dtype=float)
    has_q50 = "q50" in df_oof.columns
    q50 = df_oof["q50"].to_numpy(dtype=float) if has_q50 else None

    p10 = pinball_loss(y_true, q10, alpha_low)
    p90 = pinball_loss(y_true, q90, alpha_high)
    p50 = pinball_loss(y_true, q50, alpha_mid) if q50 is not None else None
    pinball_vals = [p10, p90] + ([p50] if p50 is not None else [])

    nominal_cov = alpha_high - alpha_low
    cov = empirical_coverage(y_true, q10, q90)
    winkler = winkler_score(y_true, q10, q90, alpha=1.0 - nominal_cov)

    out: dict[str, float | int] = {
        "n_obs": int(len(df_oof)),
        "pinball_q10": p10,
        "pinball_q90": p90,
        "pinball_mean": float(np.mean(pinball_vals)),
        "winkler_80": winkler,
        "coverage_80": cov,
        "coverage_error_80": float(cov - nominal_cov),
        "mean_width": float(np.mean(q90 - q10)),
        "crossing_rate": crossing_rate(q10, q90, q50),
    }
    if p50 is not None:
        out["pinball_q50"] = p50
    return out


def evaluar_estratificado(
    df_oof: pd.DataFrame,
    df_context: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evalúa un DataFrame OOS en Global, por Año, por Banco y en Días con Evento vs. Normales.

    Args:
        df_oof: DataFrame con columnas `session_date`, `ticker`, `y_true`, `q10`, `q90` (y opcional `q50`).
        df_context: DataFrame Gold opcional para cruzar las banderas de Días con Evento.

    Returns:
        Diccionario JSON-serializable con métricas globales y estratificadas.
    """
    resumen: dict[str, Any] = {
        "global": calcular_metricas_bloque(df_oof),
        "por_anio": {},
        "por_ticker": {},
    }

    if "eval_year" in df_oof.columns:
        for year, grp in df_oof.groupby("eval_year", sort=True):
            resumen["por_anio"][str(int(year))] = calcular_metricas_bloque(grp)

    if "ticker" in df_oof.columns:
        for ticker, grp in df_oof.groupby("ticker", sort=True):
            resumen["por_ticker"][str(ticker)] = calcular_metricas_bloque(grp)

    if df_context is not None and {"session_date", "ticker"}.issubset(df_oof.columns):
        ctx = df_context.copy()
        ctx["session_date"] = pd.to_datetime(ctx["session_date"]).dt.date
        oof_copy = df_oof.copy()
        oof_copy["session_date"] = pd.to_datetime(oof_copy["session_date"]).dt.date

        ctx["_is_event_day"] = marcar_dias_evento(ctx).to_numpy()
        merged = oof_copy.merge(
            ctx[["session_date", "ticker", "_is_event_day"]],
            on=["session_date", "ticker"],
            how="left",
        )
        event_mask = merged["_is_event_day"].fillna(False).astype(bool)
        resumen["dias_evento"] = calcular_metricas_bloque(merged.loc[event_mask])
        resumen["dias_normales"] = calcular_metricas_bloque(merged.loc[~event_mask])

    return resumen


def bootstrap_ci_diferencia(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> dict[str, float | bool]:
    """Calcula un intervalo de confianza bootstrap pareado para `mean(loss_a - loss_b)`.

    Un valor negativo indica que el modelo A tiene menor error que el modelo B.
    """
    a = np.asarray(loss_a, dtype=float)
    b = np.asarray(loss_b, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("loss_a y loss_b deben tener la misma longitud positiva.")

    diff = a - b
    rng = np.random.default_rng(random_state)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = diff[idx].mean(axis=1)

    tail = (1.0 - ci) / 2.0
    ci_low = float(np.quantile(boot_means, tail))
    ci_high = float(np.quantile(boot_means, 1.0 - tail))
    return {
        "mean_diff": float(np.mean(diff)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "significant": bool((ci_low > 0.0) or (ci_high < 0.0)),
    }
