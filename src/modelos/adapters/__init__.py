"""Adaptadores ligeros por familia de modelos (cada familia implementa `BaseQuantileModel`)."""

from modelos.adapters.lineales import HAR_RV_COLUMNS, QuantileLinearModel, build_har_rv_model

__all__ = [
    "HAR_RV_COLUMNS",
    "QuantileLinearModel",
    "build_har_rv_model",
]
