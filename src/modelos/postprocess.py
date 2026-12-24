"""Post-procesado del Copiloto Pre-Mercado: calibración CQR, SHAP por pilar y Risk Overlay electoral."""

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from modelos.dataset import PILLAR_COLUMNS


def calibrar_cqr(
    y_cal: np.ndarray,
    q_low_cal: np.ndarray,
    q_high_cal: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Calcula el ajuste conformal de *Conformalized Quantile Regression (CQR)*.

    Garantiza cobertura empírica finita `>= 1 - alpha` sumando/restando `delta` a `[q10, q90]`.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha debe estar en (0, 1), recibido: {alpha}")
    y = np.asarray(y_cal, dtype=float)
    lo = np.asarray(q_low_cal, dtype=float)
    hi = np.asarray(q_high_cal, dtype=float)
    n = len(y)
    if n == 0:
        raise ValueError("El conjunto de calibración CQR está vacío.")

    scores = np.maximum(lo - y, y - hi)
    q_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / n))
    return float(np.quantile(scores, q_level, method="higher"))


def aplicar_cqr(df_preds: pd.DataFrame, delta: float) -> pd.DataFrame:
    """Aplica el ajuste conformal `delta` simétricamente a `q10` y `q90` sin alterar `q50`."""
    out = df_preds.copy()
    out["q10"] = out["q10"].astype(float) - float(delta)
    out["q90"] = out["q90"].astype(float) + float(delta)
    return out


def agrupar_shap_por_pilar(
    shap_values: dict[str, float],
    top_k: int = 3,
    pillar_map: dict[str, tuple[str, ...]] = PILLAR_COLUMNS,
) -> dict[str, Any]:
    """Agrupa valores SHAP individuales en los 4 pilares del Copiloto (Mercado, Macro, Prensa, SEC).

    Args:
        shap_values: Diccionario `{feature_name: shap_value}` para una predicción diaria.
        top_k: Número de variables individuales más influyentes a destacar.
        pillar_map: Mapeo de pilar -> tupla de nombres de variables.

    Returns:
        Diccionario listo para JSON/UI con impacto firmado, peso porcentual por pilar y top factores.
    """
    feature_to_pillar: dict[str, str] = {}
    for pillar, cols in pillar_map.items():
        for col in cols:
            feature_to_pillar[col] = pillar

    signed_by_pillar: dict[str, float] = {p: 0.0 for p in pillar_map}
    abs_by_pillar: dict[str, float] = {p: 0.0 for p in pillar_map}
    other_signed = 0.0
    other_abs = 0.0

    for feat, val in shap_values.items():
        fval = float(val)
        pillar = feature_to_pillar.get(feat)
        if pillar is not None:
            signed_by_pillar[pillar] += fval
            abs_by_pillar[pillar] += abs(fval)
        else:
            other_signed += fval
            other_abs += abs(fval)

    total_abs = sum(abs_by_pillar.values()) + other_abs
    pilares: dict[str, dict[str, float]] = {}
    for pillar in pillar_map:
        share = (abs_by_pillar[pillar] / total_abs) if total_abs > 0.0 else 0.0
        pilares[pillar] = {
            "shap_sum": round(signed_by_pillar[pillar], 6),
            "abs_impact": round(abs_by_pillar[pillar], 6),
            "share_pct": round(share * 100.0, 2),
        }
    if other_abs > 0.0:
        pilares["Otros"] = {
            "shap_sum": round(other_signed, 6),
            "abs_impact": round(other_abs, 6),
            "share_pct": round((other_abs / total_abs) * 100.0, 2),
        }

    ranked = sorted(shap_values.items(), key=lambda kv: abs(float(kv[1])), reverse=True)[:top_k]
    top_factores = [
        {
            "feature": feat,
            "pillar": feature_to_pillar.get(feat, "Otros"),
            "shap_value": round(float(val), 6),
        }
        for feat, val in ranked
    ]

    return {"pilares": pilares, "top_factores": top_factores}


def fecha_eleccion_presidencial(year: int) -> date | None:
    """Calcula la fecha legal de elecciones presidenciales EE.UU. (fórmula federal determinista).

    Primer martes después del primer lunes de noviembre en años divisibles por 4 (2012, 2016, 2020, 2024...).
    """
    if year % 4 != 0:
        return None
    nov_1 = date(year, 11, 1)
    # weekday(): lunes=0, martes=1 ... domingo=6
    days_to_monday = (0 - nov_1.weekday()) % 7
    first_monday = nov_1 + timedelta(days=days_to_monday)
    return first_monday + timedelta(days=1)


def es_ventana_post_presidencial(
    session_date: date,
    nyse_dates: list[date] | None = None,
) -> tuple[bool, int | None]:
    """Detecta si `session_date` cae en `tau ∈ {+1, +2}` tras una elección presidencial (ADR-MACRO-03).

    Args:
        session_date: Fecha de la sesión NYSE a evaluar.
        nyse_dates: Calendario NYSE ordenado opcional. Si no se pasa, usa días laborables lunes–viernes.

    Returns:
        Tupla `(is_active, tau)` donde `tau` es `1` (miércoles post-elección) o `2` (jueves post-elección).
    """
    election_day = fecha_eleccion_presidencial(session_date.year)
    if election_day is None or session_date <= election_day:
        return False, None

    if nyse_dates is not None:
        post_dates = sorted(d for d in nyse_dates if d > election_day)
        if session_date in post_dates[:2]:
            tau = post_dates.index(session_date) + 1
            return True, tau
        return False, None

    # Fallback determinista sin calendario externo (miércoles = +1, jueves = +2)
    delta_days = (session_date - election_day).days
    if delta_days in (1, 2):
        return True, delta_days
    return False, None


def aplicar_risk_overlay_electoral(
    df_preds: pd.DataFrame,
    nyse_dates: list[date] | None = None,
    width_multiplier: float = 1.50,
) -> pd.DataFrame:
    """Aplica la capa de seguridad post-elecciones presidenciales (ADR-MACRO-03).

    En `tau ∈ {+1, +2}` tras una elección presidencial EE.UU., ensancha simétricamente
    el túnel `[q10, q90]` alrededor de su centro (`q50` si existe, o punto medio) sin alterar `q50`.
    """
    if width_multiplier < 1.0:
        raise ValueError(f"width_multiplier debe ser >= 1.0, recibido: {width_multiplier}")

    out = df_preds.copy()
    dates = pd.to_datetime(out["session_date"]).dt.date.tolist()

    q10_new = out["q10"].astype(float).to_numpy().copy()
    q90_new = out["q90"].astype(float).to_numpy().copy()
    has_q50 = "q50" in out.columns
    centers = out["q50"].astype(float).to_numpy() if has_q50 else 0.5 * (q10_new + q90_new)

    active_flags: list[bool] = []
    reasons: list[str | None] = []

    for i, d in enumerate(dates):
        is_active, tau = es_ventana_post_presidencial(d, nyse_dates=nyse_dates)
        active_flags.append(is_active)
        if is_active:
            c = centers[i]
            q10_new[i] = c - (c - q10_new[i]) * width_multiplier
            q90_new[i] = c + (q90_new[i] - c) * width_multiplier
            reasons.append(f"post_presidential_election_tau_+{tau}")
        else:
            reasons.append(None)

    out["q10"] = q10_new
    out["q90"] = q90_new
    out["risk_overlay_active"] = active_flags
    out["risk_overlay_reason"] = reasons
    return out
