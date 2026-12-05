"""Train and use ten-minute energy forecasts."""
from dataclasses import dataclass
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.evaluation import evaluate_predictions
from app.features import prepare_features

logger = logging.getLogger(__name__)
BUNDLE_VERSION = 1


@dataclass
class ModelBundle:
    """The trained model, feature names, and settings."""
    name: str
    estimator: object
    feature_columns: tuple
    metadata: dict


def _validate_X(X):
    if not isinstance(X, pd.DataFrame) or X.empty or X.columns.has_duplicates:
        raise ValueError("Provide a nonempty feature DataFrame with unique columns.")
    if not isinstance(X.index, pd.DatetimeIndex) or X.index.hasnans:
        raise ValueError("Features must have valid target timestamps.")
    if X.index.has_duplicates or not X.index.is_monotonic_increasing:
        raise ValueError("Feature timestamps must be unique and chronological.")
    try:
        finite = np.isfinite(X.to_numpy(dtype=float)).all()
    except (TypeError, ValueError) as exc:
        raise ValueError("Features must be numeric.") from exc
    if not finite:
        raise ValueError("Features must be finite; check missing history.")


def train_predictor(X, y, *, name, kind, parameters=None, seed=42):
    """Fit the model and any scaling on training data only."""
    _validate_X(X)
    if not isinstance(y, pd.Series) or not X.index.equals(y.index):
        raise ValueError("Training features and targets must be timestamp-aligned.")
    try:
        values = y.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Training targets must be numeric.") from exc
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Training targets must be observed, finite, and nonnegative.")
    parameters = dict(parameters or {})
    if kind == "ridge":
        estimator = Pipeline([("scaler", StandardScaler()), ("model", Ridge(**parameters))])
    elif kind == "random_forest":
        estimator = RandomForestRegressor(random_state=seed, n_jobs=1, **parameters)
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    logger.info("Training %s on %d examples", name, len(X))
    estimator.fit(X, y)
    metadata = {
        "bundle_version": BUNDLE_VERSION, "kind": kind, "parameters": parameters,
        "random_seed": seed, "target": "Appliances", "units": "Wh",
        "horizon_minutes": 10, "required_history_minutes": 1440,
        "feature_schema_version": 1, "prediction_floor_wh": 0.0,
        "train_start": str(X.index.min()), "train_end": str(X.index.max()),
        "train_rows": len(X), "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "joblib_version": joblib.__version__,
    }
    return ModelBundle(name, estimator, tuple(X.columns), metadata)


def predict_features(bundle, X):
    """Predict consumption in Wh using the saved feature order; clip negatives to zero."""
    _validate_X(X)
    if set(X.columns) != set(bundle.feature_columns):
        raise ValueError("Feature columns differ from the saved model schema.")
    predicted = np.maximum(bundle.estimator.predict(X.loc[:, list(bundle.feature_columns)]), 0.0)
    if not np.isfinite(predicted).all():
        raise ValueError("Model returned nonfinite predictions.")
    return pd.Series(predicted, index=X.index, name="predicted_wh")


def baseline_predictions(X):
    """Predict the latest reading and the same reading from yesterday."""
    _validate_X(X)
    if not {"lag_10m", "lag_24h"}.issubset(X.columns):
        raise ValueError("Baselines require lag_10m and lag_24h.")
    return {"persistence": X["lag_10m"].rename("predicted_wh"),
            "daily_seasonal": X["lag_24h"].rename("predicted_wh")}


def compare_models(train, validation, config):
    """Compare models on validation MAE, using RMSE to break ties.

    Return the best trained model and a table that also includes the baselines."""
    _validate_X(train.X)
    _validate_X(validation.X)
    if train.X.index.max() >= validation.X.index.min():
        raise ValueError("Training targets must strictly precede validation targets.")
    if not validation.X.index.equals(validation.y.index):
        raise ValueError("Validation targets must match feature timestamps.")
    if list(train.X.columns) != list(validation.X.columns):
        raise ValueError("Training and validation feature schemas differ.")
    candidates = []
    for alpha in config["ridge_alphas"]:
        candidates.append((f"ridge_alpha_{alpha:g}", "ridge", {"alpha": alpha}))
    for depth in config["forest_max_depths"]:
        for leaf in config["forest_min_samples_leaf"]:
            candidates.append((f"forest_depth_{depth}_leaf_{leaf}", "random_forest", {
                "n_estimators": config["forest_n_estimators"],
                "max_depth": depth, "min_samples_leaf": leaf}))
    if not candidates:
        raise ValueError("Configure at least one learned model candidate.")
    rows = []
    for name, predictions in baseline_predictions(validation.X).items():
        rows.append({"model": name, "kind": "baseline",
                     **evaluate_predictions(validation.y, predictions)})
    best_bundle, best_key = None, None
    for name, kind, parameters in candidates:
        bundle = train_predictor(train.X, train.y, name=name, kind=kind,
                                 parameters=parameters, seed=config["random_seed"])
        metrics = evaluate_predictions(validation.y, predict_features(bundle, validation.X))
        rows.append({"model": name, "kind": kind, **metrics})
        key = (metrics["mae_wh"], metrics["rmse_wh"], name)
        if best_key is None or key < best_key:
            best_key, best_bundle = key, bundle
    table = pd.DataFrame(rows).sort_values(["mae_wh", "rmse_wh", "model"]).reset_index(drop=True)
    best_bundle.metadata.update({
        "selection_metric": "validation MAE; RMSE then name break ties",
        "validation_start": str(validation.X.index.min()),
        "validation_end": str(validation.X.index.max()),
        "validation_rows": len(validation.X),
        "validation_mae_wh": best_key[0], "validation_rmse_wh": best_key[1],
        "best_overall_validation_model": table.iloc[0]["model"],
        "final_test_evaluated": False, "anomaly_calibrated": False,
    })
    return best_bundle, table


def predict_history(bundle, processed_df):
    """Return historical predictions and rows excluded for missing history."""
    features = prepare_features(processed_df)
    result = features.metadata.copy()
    result["actual_wh"] = features.y
    if features.X.empty:
        result["predicted_wh"] = pd.Series(index=result.index, dtype=float)
    else:
        result["predicted_wh"] = predict_features(bundle, features.X)
    result["residual_wh"] = result.actual_wh - result.predicted_wh
    result["evaluation_scope"] = np.where(
        result.index <= pd.Timestamp(bundle.metadata["train_end"]),
        "training_period_or_earlier", "after_training")
    result["model"] = bundle.name
    return result, features.exclusions


def forecast_next(bundle, processed_df):
    """Predict the next reading from a complete day of recent history."""
    features = prepare_features(processed_df, include_next=True)
    future = features.metadata.status == "awaiting_actual"
    if not future.any():
        raise ValueError("The next forecast requires a complete preceding 24 hours of history.")
    result = features.metadata.loc[future].copy()
    result["predicted_wh"] = predict_features(bundle, features.X.loc[future])
    result["actual_wh"] = np.nan
    result["model"] = bundle.name
    return result


def save_model(bundle, destination):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def load_model(source):
    """Load a trusted model file created by this project."""
    bundle = joblib.load(source)
    if not isinstance(bundle, ModelBundle) or bundle.metadata.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError("Unsupported model bundle.")
    if bundle.metadata.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Use the scikit-learn version recorded in the model metadata.")
    return bundle
