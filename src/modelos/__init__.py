"""Núcleo común de modelado cuantílico para el Copiloto Pre-Mercado (US Big 6 Banks)."""

from modelos.base import DEFAULT_QUANTILES, BaseQuantileModel, EmpiricalQuantileBaseline, quantile_col_name
from modelos.dataset import (
    FEATURE_BLOCKS,
    FEATURES_HIBRIDO_FULL,
    FEATURES_HIBRIDO_PRODUCCION,
    FEATURES_MERCADO_MACRO,
    FEATURES_SOLO_PRECIO,
    PILLAR_COLUMNS,
    WalkForwardFold,
    cargar_gold,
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

__all__ = [
    "DEFAULT_QUANTILES",
    "BaseQuantileModel",
    "EmpiricalQuantileBaseline",
    "quantile_col_name",
    "FEATURE_BLOCKS",
    "FEATURES_SOLO_PRECIO",
    "FEATURES_MERCADO_MACRO",
    "FEATURES_HIBRIDO_PRODUCCION",
    "FEATURES_HIBRIDO_FULL",
    "PILLAR_COLUMNS",
    "WalkForwardFold",
    "cargar_gold",
    "generar_splits_walk_forward",
    "ejecutar_boruta_train_inicial",
    "pinball_loss",
    "winkler_score",
    "empirical_coverage",
    "crossing_rate",
    "marcar_dias_evento",
    "calcular_metricas_bloque",
    "evaluar_estratificado",
    "bootstrap_ci_diferencia",
    "ejecutar_walk_forward",
    "cargar_tabla_comparativa",
    "calibrar_cqr",
    "aplicar_cqr",
    "agrupar_shap_por_pilar",
    "fecha_eleccion_presidencial",
    "es_ventana_post_presidencial",
    "aplicar_risk_overlay_electoral",
]
