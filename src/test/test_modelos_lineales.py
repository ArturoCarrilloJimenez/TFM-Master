"""Tests unitarios para `QuantileLinearModel` y `build_har_rv_model`."""

import numpy as np
import pandas as pd
import pytest

from modelos.adapters.lineales import HAR_RV_COLUMNS, QuantileLinearModel, build_har_rv_model
from modelos.base import EmpiricalQuantileBaseline
from modelos.metrics import pinball_loss, winkler_score


def _make_heteroscedastic_dataset(n: int = 600, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Genera datos sintéticos donde la volatilidad de `y` crece con `gk_vol_20d` y hay NaNs."""
    rng = np.random.default_rng(seed)
    vol_driver = rng.uniform(0.5, 3.0, size=n)
    dir_driver = rng.normal(0.0, 1.0, size=n)
    noise_col = rng.normal(0.0, 1.0, size=n)
    all_nan_col = np.full(n, np.nan)

    # Insertar NaNs informativos parciales
    dir_with_nan = dir_driver.copy()
    dir_with_nan[rng.random(n) < 0.4] = np.nan

    y = 0.008 * np.nan_to_num(dir_with_nan, nan=0.0) + rng.normal(0.0, 0.01 * vol_driver)

    X = pd.DataFrame(
        {
            "rv_5d": vol_driver * 0.8 + rng.normal(0, 0.05, size=n),
            "gk_vol_20d": vol_driver,
            "rv_60d": vol_driver * 0.5 + rng.normal(0, 0.1, size=n),
            "overnight_vol_20d": vol_driver * 0.9 + rng.normal(0, 0.05, size=n),
            "news_sent_overnight_t0": dir_with_nan,
            "pure_noise": noise_col,
            "empty_feature": all_nan_col,
        }
    )
    return X, pd.Series(y, name="target_overnight_gap")


def test_quantile_linear_maneja_nans_y_supera_baseline_constante() -> None:
    """Verifica que `QuantileLinearModel` gestione NaNs (incluidas columnas 100% NaN) y adapte el túnel."""
    X, y = _make_heteroscedastic_dataset(n=700, seed=7)
    X_train, y_train = X.iloc[:500], y.iloc[:500]
    X_test, y_test = X.iloc[500:], y.iloc[500:]

    emp = EmpiricalQuantileBaseline().fit(X_train, y_train)
    lin = QuantileLinearModel(l1_alpha=1e-3).fit(X_train, y_train)

    preds_emp = emp.predict_quantiles(X_test)
    preds_lin = lin.validate_predictions(lin.predict_quantiles(X_test), n_rows=len(X_test))

    w_emp = winkler_score(y_test.to_numpy(), preds_emp["q10"].to_numpy(), preds_emp["q90"].to_numpy())
    w_lin = winkler_score(y_test.to_numpy(), preds_lin["q10"].to_numpy(), preds_lin["q90"].to_numpy())
    p10_emp = pinball_loss(y_test.to_numpy(), preds_emp["q10"].to_numpy(), 0.10)
    p10_lin = pinball_loss(y_test.to_numpy(), preds_lin["q10"].to_numpy(), 0.10)
    p90_emp = pinball_loss(y_test.to_numpy(), preds_emp["q90"].to_numpy(), 0.90)
    p90_lin = pinball_loss(y_test.to_numpy(), preds_lin["q90"].to_numpy(), 0.90)

    assert w_lin < w_emp
    assert (p10_lin + p90_lin) < (p10_emp + p90_emp)

    # El ancho del túnel debe correlacionar positivamente con gk_vol_20d
    widths = (preds_lin["q90"] - preds_lin["q10"]).to_numpy()
    corr = float(np.corrcoef(widths, X_test["gk_vol_20d"].to_numpy())[0, 1])
    assert corr > 0.7

    coefs = lin.get_coefficients()
    assert list(coefs.columns) == ["q10", "q90"]
    assert "empty_feature" in coefs.index
    assert (coefs.loc["empty_feature"].abs() < 1e-12).all()


def test_har_rv_builder_y_validacion_errores() -> None:
    """Verifica el constructor `build_har_rv_model` y validaciones de uso incorrecto."""
    with pytest.raises(ValueError):
        QuantileLinearModel(l1_alpha=-0.1)

    har = build_har_rv_model()
    assert har.family == "econometria"
    assert har.l1_alpha == 0.0
    with pytest.raises(RuntimeError):
        har.predict_quantiles(pd.DataFrame({"rv_5d": [0.1]}))

    X, y = _make_heteroscedastic_dataset(n=200, seed=99)
    har.fit(X[list(HAR_RV_COLUMNS)], y)
    preds = har.predict_quantiles(X[list(HAR_RV_COLUMNS)])
    assert preds.shape == (200, 2)

    with pytest.raises(ValueError):
        har.predict_quantiles(X[["rv_5d", "gk_vol_20d"]])
