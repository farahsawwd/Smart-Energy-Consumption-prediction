"""Calculate prediction errors in Wh."""
import numpy as np
import pandas as pd


def evaluate_predictions(actual, predicted):
    """Calculate MAE and RMSE for matching timestamps with known actual values."""
    if not isinstance(actual, pd.Series) or not isinstance(predicted, pd.Series):
        raise ValueError("Actual and predicted values must be timestamp-indexed Series.")
    if actual.empty or not actual.index.equals(predicted.index):
        raise ValueError("Actual and predicted values must have identical nonempty indexes.")
    if not isinstance(actual.index, pd.DatetimeIndex) or actual.index.has_duplicates:
        raise ValueError("Evaluation requires unique target timestamps.")
    try:
        observed = actual.to_numpy(dtype=float)
        forecast = predicted.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Evaluation values must be numeric.") from exc
    if not np.isfinite(observed).all() or not np.isfinite(forecast).all():
        raise ValueError("Evaluation values must be finite and observed.")
    errors = observed - forecast
    return {"n": len(actual), "mae_wh": float(np.mean(np.abs(errors))),
            "rmse_wh": float(np.sqrt(np.mean(errors ** 2)))}
