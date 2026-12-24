"""Contrato común para todos los modelos cuantílicos del Copiloto Pre-Mercado."""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

DEFAULT_QUANTILES: tuple[float, ...] = (0.10, 0.90)


def quantile_col_name(quantile: float) -> str:
    """Convierte un nivel de cuantil (p. ej. `0.10`) en nombre de columna canónico (`'q10'`)."""
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"El cuantil debe estar en (0, 1), recibido: {quantile}")
    return f"q{int(round(quantile * 100)):02d}"


class BaseQuantileModel(ABC):
    """Interfaz abstracta que deben implementar todas las familias de modelos cuantílicos.

    Garantiza que econometría, modelos lineales, GBDT, probabilísticos, bosques y redes
    neuronales expongan exactamente el mismo contrato de entrenamiento y predicción.
    """

    name: str = "base_quantile_model"
    family: str = "generic"

    def __init__(self, quantiles: tuple[float, ...] = DEFAULT_QUANTILES) -> None:
        self.quantiles: tuple[float, ...] = tuple(sorted(quantiles))
        self.quantile_columns: tuple[str, ...] = tuple(quantile_col_name(q) for q in self.quantiles)

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        meta_train: pd.DataFrame | None = None,
    ) -> "BaseQuantileModel":
        """Entrena el modelo sobre un fold temporal de entrenamiento.

        Args:
            X_train: Matriz de features de entrenamiento.
            y_train: Serie objetivo (`target_overnight_gap`).
            meta_train: Columnas auxiliares opcionales (`session_date`, `ticker`) para
                modelos econométricos o secuenciales que agrupan por banco/fecha.

        Returns:
            La propia instancia entrenada (`self`).
        """

    @abstractmethod
    def predict_quantiles(
        self,
        X: pd.DataFrame,
        meta: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Predice los cuantiles configurados para cada fila de `X`.

        Args:
            X: Matriz de features de evaluación o inferencia.
            meta: Columnas auxiliares opcionales (`session_date`, `ticker`).

        Returns:
            DataFrame alineado con `X.index` y columnas `self.quantile_columns` (p. ej. `q10`, `q90`).
        """

    def validate_predictions(self, preds: pd.DataFrame, n_rows: int) -> pd.DataFrame:
        """Valida que las predicciones cumplan estrictamente el contrato cuantílico."""
        missing = [c for c in self.quantile_columns if c not in preds.columns]
        if missing:
            raise ValueError(f"Faltan columnas cuantílicas en {self.name}: {missing}")
        if len(preds) != n_rows:
            raise ValueError(f"Longitud de predicción inválida en {self.name}: {len(preds)} != {n_rows}")

        out = preds.loc[:, list(self.quantile_columns)].astype(float).copy()
        if not np.isfinite(out.to_numpy()).all():
            raise ValueError(f"Se detectaron valores NaN o infinitos en las predicciones de {self.name}.")
        return out


class EmpiricalQuantileBaseline(BaseQuantileModel):
    """Baseline incondicional que predice los cuantiles empíricos constantes de `y_train`.

    Actúa como suelo trivial de referencia y como modelo ligero para pruebas unitarias.
    """

    name: str = "empirical_quantile_baseline"
    family: str = "baseline"

    def __init__(self, quantiles: tuple[float, ...] = DEFAULT_QUANTILES) -> None:
        super().__init__(quantiles=quantiles)
        self._empirical_values: dict[str, float] = {}

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        meta_train: pd.DataFrame | None = None,
    ) -> "EmpiricalQuantileBaseline":
        y_clean = pd.Series(y_train).dropna().to_numpy(dtype=float)
        if len(y_clean) == 0:
            raise ValueError("y_train está vacío; no se pueden calcular cuantiles empíricos.")
        self._empirical_values = {
            quantile_col_name(q): float(np.quantile(y_clean, q)) for q in self.quantiles
        }
        return self

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        meta: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if not self._empirical_values:
            raise RuntimeError("El modelo debe entrenarse con fit() antes de predecir.")
        data = {col: np.full(len(X), val, dtype=float) for col, val in self._empirical_values.items()}
        return pd.DataFrame(data, index=X.index)
