"""Orquestador Walk-Forward y persistencia unificada de artefactos OOS en local y R2."""

from collections.abc import Callable
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

from dependencies.dependencies import get_compactor, get_storage_repository
from gold.etl_gold import GOLD_KEY_COLUMNS, GOLD_TARGET_COLUMN
from modelos.base import BaseQuantileModel
from modelos.dataset import DEFAULT_EVAL_YEARS, generar_splits_walk_forward
from modelos.metrics import evaluar_estratificado
from shared.logging import Logger
from shared.parquet_cache import guardar_parquet_local_y_r2

logger = Logger("ModelosRunner")

DEFAULT_MODELS_LOCAL_DIR: Path = Path("data/modelos")
DEFAULT_OOF_S3_PREFIX: str = "models/oof"
DEFAULT_METRICS_S3_PREFIX: str = "models/metrics"


def _df_to_parquet_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convierte un DataFrame OOS en registros planos serializables por `ParquetCompactor`."""
    out = df.copy()
    if "session_date" in out.columns:
        out["session_date"] = pd.to_datetime(out["session_date"]).dt.strftime("%Y-%m-%d")
    return out.to_dict(orient="records")


async def _guardar_artefactos_experimento(
    experiment_id: str,
    df_oof: pd.DataFrame,
    report: dict[str, Any],
    local_dir: Path,
    upload_r2: bool,
) -> None:
    """Guarda `oof_<id>.parquet` y `metrics_<id>.json` en disco local y opcionalmente en R2."""
    oof_local = local_dir / "oof" / f"{experiment_id}.parquet"
    metrics_local = local_dir / "metrics" / f"{experiment_id}.json"
    oof_s3_key = f"{DEFAULT_OOF_S3_PREFIX}/{experiment_id}.parquet"
    metrics_s3_key = f"{DEFAULT_METRICS_S3_PREFIX}/{experiment_id}.json"

    records = _df_to_parquet_records(df_oof)
    if upload_r2:
        await guardar_parquet_local_y_r2(
            rows=records,
            local_path=oof_local,
            s3_key=oof_s3_key,
            nombre=f"OOS {experiment_id}",
        )
    else:
        compact = get_compactor()
        parquet_bytes = compact.compact(records)
        oof_local.parent.mkdir(parents=True, exist_ok=True)
        oof_local.write_bytes(parquet_bytes)
        logger.info(f"OOS {experiment_id} guardado solo en local: [{oof_local}] ({len(parquet_bytes):,} bytes).")

    metrics_payload = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    metrics_local.parent.mkdir(parents=True, exist_ok=True)
    metrics_local.write_text(metrics_payload, encoding="utf-8")

    if upload_r2:
        repo = get_storage_repository()
        try:
            await repo.save(metrics_s3_key, metrics_payload.encode("utf-8"))
            logger.info(f"Métricas sincronizadas en R2 [{metrics_s3_key}].")
        finally:
            await repo.close()


async def ejecutar_walk_forward(
    model_factory: Callable[[], BaseQuantileModel],
    df_gold: pd.DataFrame,
    feature_cols: list[str] | tuple[str, ...],
    experiment_id: str,
    eval_years: tuple[int, ...] = DEFAULT_EVAL_YEARS,
    target_col: str = GOLD_TARGET_COLUMN,
    min_train_rows: int = 100,
    save_artifacts: bool = True,
    upload_r2: bool = True,
    local_dir: Path = DEFAULT_MODELS_LOCAL_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ejecuta validación *Walk-Forward* para cualquier `BaseQuantileModel` y persiste sus resultados.

    Args:
        model_factory: Función sin argumentos que devuelve una instancia nueva por fold.
        df_gold: Matriz Gold completa.
        feature_cols: Lista de features a utilizar en este experimento.
        experiment_id: Identificador único del experimento (p. ej. `'lgbm_hibrido_prod'`).
        eval_years: Años OOS a evaluar.
        target_col: Columna objetivo (`target_overnight_gap`).
        min_train_rows: Mínimo de filas exigidas en entrenamiento por fold.
        save_artifacts: Si `True`, guarda `oof` y `metrics`.
        upload_r2: Si `True` (y `save_artifacts=True`), sincroniza también con Cloudflare R2.
        local_dir: Directorio raíz local para artefactos de modelos.

    Returns:
        Tupla `(df_oof, report)` con todas las predicciones OOS y el reporte de métricas.
    """
    cols = list(feature_cols)
    folds = generar_splits_walk_forward(df_gold, eval_years=eval_years, min_train_rows=min_train_rows)

    oof_blocks: list[pd.DataFrame] = []
    total_fit_sec = 0.0
    total_predict_sec = 0.0
    model_name = ""
    model_family = ""

    for fold in folds:
        model = model_factory()
        model_name = model.name
        model_family = model.family

        df_train = df_gold.iloc[fold.train_idx]
        df_test = df_gold.iloc[fold.test_idx]

        X_train = df_train[cols]
        y_train = df_train[target_col].astype(float)
        meta_train = df_train[list(GOLD_KEY_COLUMNS)]

        X_test = df_test[cols]
        meta_test = df_test[list(GOLD_KEY_COLUMNS)]

        t0 = perf_counter()
        model.fit(X_train, y_train, meta_train=meta_train)
        total_fit_sec += perf_counter() - t0

        t1 = perf_counter()
        raw_preds = model.predict_quantiles(X_test, meta=meta_test)
        total_predict_sec += perf_counter() - t1

        preds = model.validate_predictions(raw_preds, n_rows=len(df_test))

        block = pd.DataFrame(
            {
                "session_date": df_test["session_date"].to_numpy(),
                "ticker": df_test["ticker"].to_numpy(),
                "fold": fold.fold_id,
                "eval_year": fold.eval_year,
                "y_true": df_test[target_col].astype(float).to_numpy(),
            }
        )
        for q_col in model.quantile_columns:
            block[q_col] = preds[q_col].to_numpy(dtype=float)
        oof_blocks.append(block)

    df_oof = pd.concat(oof_blocks, ignore_index=True)
    metricas = evaluar_estratificado(df_oof, df_context=df_gold)

    report: dict[str, Any] = {
        "experiment_id": experiment_id,
        "model_name": model_name,
        "model_family": model_family,
        "n_features": len(cols),
        "feature_cols": cols,
        "eval_years": list(eval_years),
        "fit_seconds": round(total_fit_sec, 4),
        "predict_seconds": round(total_predict_sec, 4),
        "metrics": metricas,
    }

    if save_artifacts:
        await _guardar_artefactos_experimento(
            experiment_id=experiment_id,
            df_oof=df_oof,
            report=report,
            local_dir=local_dir,
            upload_r2=upload_r2,
        )

    logger.info(
        f"Experimento [{experiment_id}] completado | "
        f"Winkler80={metricas['global'].get('winkler_80', float('nan')):.5f} | "
        f"PinballMean={metricas['global'].get('pinball_mean', float('nan')):.5f} | "
        f"Cov80={metricas['global'].get('coverage_80', float('nan')):.2%}"
    )
    return df_oof, report


def cargar_tabla_comparativa(local_dir: Path = DEFAULT_MODELS_LOCAL_DIR) -> pd.DataFrame:
    """Consolida todos los JSON en `local_dir/metrics/` en una tabla comparativa ordenada."""
    metrics_dir = local_dir / "metrics"
    if not metrics_dir.exists():
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for json_path in sorted(metrics_dir.glob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        g = payload.get("metrics", {}).get("global", {})
        ev = payload.get("metrics", {}).get("dias_evento", {})
        rows.append(
            {
                "experiment_id": payload.get("experiment_id", json_path.stem),
                "model_name": payload.get("model_name"),
                "model_family": payload.get("model_family"),
                "n_features": payload.get("n_features"),
                "winkler_80": g.get("winkler_80"),
                "pinball_mean": g.get("pinball_mean"),
                "pinball_q10": g.get("pinball_q10"),
                "pinball_q90": g.get("pinball_q90"),
                "coverage_80": g.get("coverage_80"),
                "mean_width": g.get("mean_width"),
                "crossing_rate": g.get("crossing_rate"),
                "event_winkler_80": ev.get("winkler_80"),
                "event_coverage_80": ev.get("coverage_80"),
                "fit_seconds": payload.get("fit_seconds"),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty and "winkler_80" in df.columns:
        df = df.sort_values("winkler_80", ascending=True).reset_index(drop=True)
    return df
