"""Módulo de Capa Gold: unificación multi-fuente y generación de matriz de modelado."""

from gold.etl_gold import (
    DEFAULT_CUTOFF_TIME,
    DEFAULT_GOLD_LOCAL_PATH,
    DEFAULT_GOLD_S3_KEY,
    GOLD_COLUMNS,
    GOLD_FEATURE_COLUMNS,
    GOLD_NULLABLE_SENTIMENT_COLUMNS,
    GoldETL,
    ensamblar_gold,
    run_gold_pipeline,
)

__all__ = [
    "DEFAULT_CUTOFF_TIME",
    "DEFAULT_GOLD_LOCAL_PATH",
    "DEFAULT_GOLD_S3_KEY",
    "GOLD_COLUMNS",
    "GOLD_FEATURE_COLUMNS",
    "GOLD_NULLABLE_SENTIMENT_COLUMNS",
    "GoldETL",
    "ensamblar_gold",
    "run_gold_pipeline",
]
