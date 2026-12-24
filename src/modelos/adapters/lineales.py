"""Adaptadores de Familia 4 (Regresión Cuantílica Lineal L1) y Benchmark HAR-RV Cuantílico."""

import argparse
import asyncio
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from modelos.base import DEFAULT_QUANTILES, BaseQuantileModel, EmpiricalQuantileBaseline, quantile_col_name
from modelos.dataset import FEATURES_HIBRIDO_PRODUCCION, cargar_gold
from modelos.metrics import bootstrap_ci_diferencia, winkler_score_per_obs
from modelos.runner import DEFAULT_MODELS_LOCAL_DIR, cargar_tabla_comparativa, ejecutar_walk_forward

HAR_RV_COLUMNS: tuple[str, ...] = (
    "rv_5d",
    "gk_vol_20d",
    "rv_60d",
    "overnight_vol_20d",
)


class QuantileLinearModel(BaseQuantileModel):
    """Regresión Cuantílica Lineal con regularización L1 (*Koenker & Bassett, 1978*).

    Encapsula dentro de cada cuantil un `Pipeline` independiente (`SimpleImputer` +
    `RobustScaler` + `QuantileRegressor(solver='highs')`) ajustado exclusivamente sobre
    el subconjunto de entrenamiento de cada fold para garantizar cero *data leakage*.
    """

    def __init__(
        self,
        l1_alpha: float = 1e-4,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
        impute_value: float = 0.0,
        solver: str = "highs-ipm",
        name: str = "quantile_linear_l1",
        family: str = "lineales",
    ) -> None:
        super().__init__(quantiles=quantiles)
        if l1_alpha < 0.0:
            raise ValueError(f"l1_alpha debe ser >= 0.0, recibido: {l1_alpha}")
        self.l1_alpha: float = float(l1_alpha)
        self.impute_value: float = float(impute_value)
        self.solver: str = solver
        self.name: str = name
        self.family: str = family
        self._pipelines: dict[str, Pipeline] = {}
        self._feature_names: list[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        meta_train: pd.DataFrame | None = None,
    ) -> "QuantileLinearModel":
        """Ajusta un pipeline lineal independiente por cada cuantil configurado."""
        if X_train.empty:
            raise ValueError("X_train está vacío.")

        self._feature_names = list(X_train.columns)
        X_arr = X_train.astype(float).to_numpy()
        y_arr = pd.Series(y_train).astype(float).to_numpy()

        self._pipelines = {}
        for q in self.quantiles:
            col_name = quantile_col_name(q)
            pipe = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="constant",
                            fill_value=self.impute_value,
                            keep_empty_features=True,
                        ),
                    ),
                    ("scaler", RobustScaler()),
                    (
                        "regressor",
                        QuantileRegressor(
                            quantile=q,
                            alpha=self.l1_alpha,
                            solver=self.solver,
                        ),
                    ),
                ]
            )
            pipe.fit(X_arr, y_arr)
            self._pipelines[col_name] = pipe

        return self

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        meta: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Predice los cuantiles configurados para cada observación de `X`."""
        if not self._pipelines:
            raise RuntimeError("El modelo debe entrenarse con fit() antes de predecir.")
        if list(X.columns) != self._feature_names:
            raise ValueError(
                f"Las columnas de entrada no coinciden con las de entrenamiento en {self.name}."
            )

        X_arr = X.astype(float).to_numpy()
        preds = {col: pipe.predict(X_arr) for col, pipe in self._pipelines.items()}
        return pd.DataFrame(preds, index=X.index)

    def get_coefficients(self) -> pd.DataFrame:
        """Devuelve una tabla con el intercepto y los coeficientes escalados por cuantil."""
        if not self._pipelines:
            raise RuntimeError("El modelo debe entrenarse con fit() antes de extraer coeficientes.")

        index = ["intercept", *self._feature_names]
        data: dict[str, list[float]] = {}
        for col, pipe in self._pipelines.items():
            reg: QuantileRegressor = pipe.named_steps["regressor"]
            data[col] = [float(reg.intercept_), *[float(c) for c in reg.coef_]]
        return pd.DataFrame(data, index=index)


def build_har_rv_model(quantiles: tuple[float, ...] = DEFAULT_QUANTILES) -> QuantileLinearModel:
    """Construye el Benchmark Econométrico HAR-RV Cuantílico (*Corsi, 2009*) sin penalización L1."""
    return QuantileLinearModel(
        l1_alpha=0.0,
        quantiles=quantiles,
        name="har_rv_quantile",
        family="econometria",
    )


async def _run_cli_benchmark(l1_alpha: float, upload_r2: bool, local_dir: Path) -> None:
    """Ejecuta en terminal los 3 escalones iniciales sobre la Capa Gold real."""
    df_gold = await cargar_gold()

    oof_emp, _ = await ejecutar_walk_forward(
        model_factory=EmpiricalQuantileBaseline,
        df_gold=df_gold,
        feature_cols=HAR_RV_COLUMNS,
        experiment_id="00_empirical_baseline",
        save_artifacts=True,
        upload_r2=upload_r2,
        local_dir=local_dir,
    )

    oof_har, _ = await ejecutar_walk_forward(
        model_factory=build_har_rv_model,
        df_gold=df_gold,
        feature_cols=HAR_RV_COLUMNS,
        experiment_id="01_har_rv_quantile",
        save_artifacts=True,
        upload_r2=upload_r2,
        local_dir=local_dir,
    )

    last_linear: list[QuantileLinearModel] = []

    def _linear_factory() -> QuantileLinearModel:
        m = QuantileLinearModel(l1_alpha=l1_alpha)
        last_linear.append(m)
        return m

    oof_lin, rep_lin = await ejecutar_walk_forward(
        model_factory=_linear_factory,
        df_gold=df_gold,
        feature_cols=FEATURES_HIBRIDO_PRODUCCION,
        experiment_id="02_quantile_linear_l1_prod",
        save_artifacts=True,
        upload_r2=upload_r2,
        local_dir=local_dir,
    )

    tabla = cargar_tabla_comparativa(local_dir=local_dir)
    cols_show = [
        "experiment_id",
        "n_features",
        "winkler_80",
        "pinball_mean",
        "coverage_80",
        "mean_width",
        "crossing_rate",
        "event_winkler_80",
        "event_coverage_80",
        "fit_seconds",
    ]
    print("\n=== TABLA COMPARATIVA WALK-FORWARD (2019-2023, N_OOS = " f"{len(oof_lin):,}) ===")
    print(tabla[cols_show].to_string(index=False))

    # Contraste bootstrap de Winkler Score: Lineal Híbrido vs Baseline Empírico y vs HAR-RV
    w_emp = winkler_score_per_obs(oof_emp["y_true"], oof_emp["q10"], oof_emp["q90"])
    w_har = winkler_score_per_obs(oof_har["y_true"], oof_har["q10"], oof_har["q90"])
    w_lin = winkler_score_per_obs(oof_lin["y_true"], oof_lin["q10"], oof_lin["q90"])

    ci_vs_emp = bootstrap_ci_diferencia(w_lin, w_emp)
    ci_vs_har = bootstrap_ci_diferencia(w_lin, w_har)
    print("\n=== CONTRASTE BOOTSTRAP IC 95% (WINKLER SCORE 80%) ===")
    print(
        f"Lineal L1 vs Baseline Empírico : diff={ci_vs_emp['mean_diff']:+.6f} "
        f"[{ci_vs_emp['ci_low']:+.6f}, {ci_vs_emp['ci_high']:+.6f}] | sig={ci_vs_emp['significant']}"
    )
    print(
        f"Lineal L1 vs HAR-RV (4 vars)   : diff={ci_vs_har['mean_diff']:+.6f} "
        f"[{ci_vs_har['ci_low']:+.6f}, {ci_vs_har['ci_high']:+.6f}] | sig={ci_vs_har['significant']}"
    )

    print("\n=== DESGLOSE ANUAL (QUANTILE LINEAR L1 - COBERTURA Y WINKLER) ===")
    rows_year = []
    for yr, m_yr in rep_lin["metrics"]["por_anio"].items():
        rows_year.append(
            {
                "year": yr,
                "n_obs": m_yr["n_obs"],
                "coverage_80": round(m_yr["coverage_80"], 4),
                "mean_width": round(m_yr["mean_width"], 5),
                "winkler_80": round(m_yr["winkler_80"], 5),
                "pinball_mean": round(m_yr["pinball_mean"], 6),
            }
        )
    print(pd.DataFrame(rows_year).to_string(index=False))

    if last_linear:
        coefs = last_linear[-1].get_coefficients().drop(index="intercept")
        coefs["tunnel_expansion"] = coefs["q90"] - coefs["q10"]
        non_zero = int(((coefs.abs() > 1e-8).any(axis=1)).sum())
        print(f"\n=== TOP 12 VARIABLES QUE ENSANCHAN/ESTRECHAN EL TÚNEL (FOLD FINAL, activas={non_zero}/48) ===")
        top_w = coefs.reindex(coefs["tunnel_expansion"].abs().sort_values(ascending=False).index).head(12)
        coef_cols = [*list(last_linear[-1].quantile_columns), "tunnel_expansion"]
        print(top_w[coef_cols].round(6).to_string())


def main() -> None:
    """Punto de entrada CLI para ejecutar los baselines lineales en terminal."""
    parser = argparse.ArgumentParser(description="Benchmark Walk-Forward inicial: Empírico vs HAR-RV vs Lineal L1.")
    parser.add_argument("--l1-alpha", type=float, default=1e-4, help="Penalización L1 de QuantileRegressor.")
    parser.add_argument("--upload-r2", action="store_true", help="Sincronizar artefactos OOS/métricas con R2.")
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_MODELS_LOCAL_DIR, help="Carpeta local de salida.")
    args = parser.parse_args()
    asyncio.run(_run_cli_benchmark(l1_alpha=args.l1_alpha, upload_r2=args.upload_r2, local_dir=args.local_dir))


if __name__ == "__main__":
    main()
