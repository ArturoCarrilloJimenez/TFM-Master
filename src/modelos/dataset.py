"""Gestión de Capa Gold, bloques de ablación, splits Walk-Forward y Boruta anti-leakage."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestRegressor

from gold.etl_gold import (
    DEFAULT_GOLD_LOCAL_PATH,
    DEFAULT_GOLD_S3_KEY,
    GOLD_CALENDAR_COLUMNS,
    GOLD_FEATURE_COLUMNS,
    GOLD_KEY_COLUMNS,
    GOLD_MACRO_COLUMNS,
    GOLD_NEWS_COLUMNS,
    GOLD_SEC_COLUMNS,
    GOLD_STOCKS_COLUMNS,
    GOLD_TARGET_COLUMN,
)
from shared.logging import Logger
from shared.parquet_cache import cargar_parquet_local_o_r2

logger = Logger("ModelosDataset")

DEFAULT_EVAL_YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023)
TRAIN_ONLY_FEATURES: frozenset[str] = frozenset({"news_sent_date_only_t0"})

# Bloques de features para la escalera de ablación (fuente única de verdad desde gold.etl_gold)
FEATURES_SOLO_PRECIO: tuple[str, ...] = GOLD_STOCKS_COLUMNS + GOLD_CALENDAR_COLUMNS
FEATURES_MERCADO_MACRO: tuple[str, ...] = GOLD_STOCKS_COLUMNS + GOLD_CALENDAR_COLUMNS + GOLD_MACRO_COLUMNS
FEATURES_HIBRIDO_FULL: tuple[str, ...] = GOLD_FEATURE_COLUMNS
FEATURES_HIBRIDO_PRODUCCION: tuple[str, ...] = tuple(
    col for col in GOLD_FEATURE_COLUMNS if col not in TRAIN_ONLY_FEATURES
)

FEATURE_BLOCKS: dict[str, tuple[str, ...]] = {
    "solo_precio": FEATURES_SOLO_PRECIO,
    "mercado_macro": FEATURES_MERCADO_MACRO,
    "hibrido_produccion": FEATURES_HIBRIDO_PRODUCCION,
    "hibrido_full": FEATURES_HIBRIDO_FULL,
}

# Agrupación en los 4 pilares de explicabilidad del Copiloto Pre-Mercado
PILLAR_COLUMNS: dict[str, tuple[str, ...]] = {
    "Mercado": GOLD_STOCKS_COLUMNS + GOLD_CALENDAR_COLUMNS,
    "Macro": GOLD_MACRO_COLUMNS,
    "Prensa": GOLD_NEWS_COLUMNS,
    "SEC": GOLD_SEC_COLUMNS,
}


@dataclass(frozen=True)
class WalkForwardFold:
    """Describe un fold temporal expansivo estrictamente causal (sin fuga futura)."""

    fold_id: int
    eval_year: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    train_idx: np.ndarray
    test_idx: np.ndarray


def _normalize_date_series(series: pd.Series) -> pd.Series:
    """Convierte una serie de fechas/timestamps a `datetime.date` puro."""
    return pd.to_datetime(series).dt.date


async def cargar_gold(
    local_path: Path = DEFAULT_GOLD_LOCAL_PATH,
    s3_key: str = DEFAULT_GOLD_S3_KEY,
) -> pd.DataFrame:
    """Carga la matriz Gold desde disco local o Cloudflare R2 usando `parquet_cache`.

    Args:
        local_path: Ruta local de caché del Parquet Gold.
        s3_key: Clave S3/R2 del Parquet Gold.

    Returns:
        DataFrame ordenado por `(session_date, ticker)` con `session_date` tipado como `date`.
    """
    rows = await cargar_parquet_local_o_r2(local_path=local_path, s3_key=s3_key, nombre="matriz Gold")
    if not rows:
        raise FileNotFoundError(
            f"No se pudo cargar la matriz Gold ni en local [{local_path}] ni en R2 [{s3_key}]."
        )
    df = pd.DataFrame(rows)
    df["session_date"] = _normalize_date_series(df["session_date"])
    df = df.sort_values(list(GOLD_KEY_COLUMNS)).reset_index(drop=True)
    logger.info(f"Matriz Gold cargada: {len(df):,} filas x {len(df.columns)} columnas.")
    return df


def generar_splits_walk_forward(
    df: pd.DataFrame,
    eval_years: tuple[int, ...] = DEFAULT_EVAL_YEARS,
    min_train_rows: int = 100,
) -> list[WalkForwardFold]:
    """Genera folds anuales de validación *Walk-Forward* con ventana expansiva.

    Para cada año de evaluación `Y` en `eval_years`:
    - `train`: todas las observaciones con `session_date.year < Y`.
    - `test`: todas las observaciones con `session_date.year == Y`.

    Args:
        df: DataFrame Gold con columna `session_date`.
        eval_years: Años ordenados de evaluación *out-of-sample*.
        min_train_rows: Mínimo exigido de filas en entrenamiento por fold.

    Returns:
        Lista de `WalkForwardFold` con índices posicionales (`iloc`) sobre `df`.
    """
    if "session_date" not in df.columns:
        raise ValueError("El DataFrame debe incluir la columna 'session_date'.")

    dates = _normalize_date_series(df["session_date"])
    years = pd.Series([d.year for d in dates], index=df.index)

    folds: list[WalkForwardFold] = []
    for fold_id, eval_year in enumerate(sorted(eval_years), start=1):
        train_mask = years < eval_year
        test_mask = years == eval_year

        train_idx = np.flatnonzero(train_mask.to_numpy())
        test_idx = np.flatnonzero(test_mask.to_numpy())

        if len(train_idx) < min_train_rows:
            raise ValueError(
                f"Fold {fold_id} (eval_year={eval_year}) tiene solo {len(train_idx)} filas en train "
                f"(mínimo={min_train_rows})."
            )
        if len(test_idx) == 0:
            raise ValueError(f"Fold {fold_id} (eval_year={eval_year}) no tiene filas en test.")

        train_dates = dates.iloc[train_idx]
        test_dates = dates.iloc[test_idx]
        if train_dates.max() >= test_dates.min():
            raise ValueError(f"Fuga temporal detectada en fold {fold_id}: train_end >= test_start.")

        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                eval_year=eval_year,
                train_start=train_dates.min(),
                train_end=train_dates.max(),
                test_start=test_dates.min(),
                test_end=test_dates.max(),
                train_idx=train_idx,
                test_idx=test_idx,
            )
        )
    return folds


def ejecutar_boruta_train_inicial(
    df_gold: pd.DataFrame,
    feature_cols: list[str] | tuple[str, ...] | None = None,
    target_col: str = GOLD_TARGET_COLUMN,
    train_end_year: int = 2018,
    max_iter: int = 50,
    alpha: float = 0.05,
    n_estimators: int = 100,
    max_depth: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Ejecuta selección Boruta congelada exclusivamente en el periodo inicial (`<= train_end_year`).

    Implementa el contraste clásico de Kursa & Rudnicki (2010) con variables sombra permutadas,
    umbral MZSA (*Maximum Z-score among Shadow Attributes*) y prueba binomial a dos colas,
    usando únicamente `scikit-learn` y `scipy` para máxima estabilidad en Python 3.14+.

    Args:
        df_gold: Matriz Gold completa.
        feature_cols: Candidatas a evaluar (por defecto `FEATURES_HIBRIDO_PRODUCCION`).
        target_col: Columna objetivo (`target_overnight_gap`).
        train_end_year: Último año incluido en la selección (por defecto `2018`).
        max_iter: Iteraciones de contraste frente a variables sombra.
        alpha: Nivel de significancia binomial (con corrección de Bonferroni por feature).
        n_estimators: Árboles del Random Forest interno por iteración.
        max_depth: Profundidad máxima de cada árbol para controlar varianza.
        random_state: Semilla reproducible.

    Returns:
        Diccionario con listas `confirmed`, `tentative`, `rejected`, `hit_counts` y metadatos.
    """
    cols = list(feature_cols) if feature_cols is not None else list(FEATURES_HIBRIDO_PRODUCCION)
    dates = _normalize_date_series(df_gold["session_date"])
    train_mask = pd.Series([d.year <= train_end_year for d in dates], index=df_gold.index)
    df_train = df_gold.loc[train_mask].copy()
    if df_train.empty:
        raise ValueError(f"No hay filas con session_date <= {train_end_year} para ejecutar Boruta.")

    # Imputación a 0.0 solo para el Random Forest de contraste (sin mutar df_gold)
    X_real = df_train[cols].astype(float).fillna(0.0).to_numpy()
    y = df_train[target_col].astype(float).to_numpy()

    rng = np.random.default_rng(random_state)
    n_features = len(cols)
    # Estados: 0 = tentative, 1 = confirmed, -1 = rejected
    status = np.zeros(n_features, dtype=int)
    hits = np.zeros(n_features, dtype=int)
    alpha_bonf = alpha / max(n_features, 1)

    for iteration in range(1, max_iter + 1):
        active_idx = np.flatnonzero(status == 0)
        if len(active_idx) == 0:
            break

        X_active = X_real[:, active_idx]
        # Generar variables sombra permutando cada columna activa (mínimo 5 sombras para MZSA estable)
        n_shadows = max(len(active_idx), 5)
        shadow_cols = []
        for s_i in range(n_shadows):
            src_col = X_active[:, s_i % len(active_idx)]
            shadow_cols.append(rng.permutation(src_col))
        X_shadow = np.column_stack(shadow_cols)
        X_combined = np.hstack([X_active, X_shadow])

        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=random_state + iteration,
        )
        rf.fit(X_combined, y)
        importances = rf.feature_importances_
        real_imp = importances[: len(active_idx)]
        mzsa = float(np.max(importances[len(active_idx) :]))

        hits[active_idx] += (real_imp > mzsa).astype(int)

        # Contraste binomial iterativo tras al menos 5 rondas
        if iteration >= 5:
            for idx in active_idx:
                h = int(hits[idx])
                p_confirm = float(binomtest(h, iteration, 0.5, alternative="greater").pvalue)
                p_reject = float(binomtest(h, iteration, 0.5, alternative="less").pvalue)
                if p_confirm <= alpha_bonf:
                    status[idx] = 1
                elif p_reject <= alpha_bonf:
                    status[idx] = -1

    confirmed = [cols[i] for i in range(n_features) if status[i] == 1]
    tentative = [cols[i] for i in range(n_features) if status[i] == 0]
    rejected = [cols[i] for i in range(n_features) if status[i] == -1]

    logger.info(
        f"Boruta (<= {train_end_year}, n={len(df_train):,}) finalizado: "
        f"{len(confirmed)} confirmadas, {len(tentative)} tentativas, {len(rejected)} rechazadas."
    )
    return {
        "train_end_year": train_end_year,
        "n_train_rows": int(len(df_train)),
        "max_iter": max_iter,
        "alpha": alpha,
        "confirmed": confirmed,
        "tentative": tentative,
        "rejected": rejected,
        "hit_counts": {cols[i]: int(hits[i]) for i in range(n_features)},
    }
