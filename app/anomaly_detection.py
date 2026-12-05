"""Flag unusually large prediction errors."""
from dataclasses import asdict, dataclass
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from app.evaluation import evaluate_predictions


@dataclass(frozen=True)
class ResidualDetector:
    threshold_wh: float
    quantile: float
    calibration_start: str
    calibration_end: str
    calibration_rows: int
    model_fingerprint: str
    version: int = 1
    comparison: str = "strictly_greater"
    quantile_method: str = "linear"

    def __post_init__(self):
        if not np.isfinite(self.threshold_wh) or self.threshold_wh < 0:
            raise ValueError("The anomaly threshold must be finite and nonnegative.")
        if not 0 < self.quantile < 1 or self.calibration_rows < 1:
            raise ValueError("Invalid anomaly calibration settings.")
        if self.version != 1 or self.comparison != "strictly_greater" or self.quantile_method != "linear":
            raise ValueError("Unsupported anomaly detector format.")


def model_fingerprint(bundle):
    """Identify the model from its settings and learned values.

    Hash tree fields separately to avoid padding bytes that can change on save."""
    digest = hashlib.sha256()
    digest.update(json.dumps(list(bundle.feature_columns)).encode())

    def array(value):
        value = np.asarray(value)
        digest.update(str(value.shape).encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.ascontiguousarray(value).tobytes())

    estimator = bundle.estimator
    if hasattr(estimator, "estimators_"):
        digest.update(json.dumps(estimator.get_params(), sort_keys=True).encode())
        for tree in estimator.estimators_:
            state = tree.tree_.__getstate__()
            for field in state["nodes"].dtype.names:
                array(state["nodes"][field])
            array(state["values"])
    elif hasattr(estimator, "named_steps"):
        scaler, model = estimator.named_steps["scaler"], estimator.named_steps["model"]
        digest.update(json.dumps(model.get_params(), sort_keys=True).encode())
        for value in (scaler.mean_, scaler.scale_, model.coef_, model.intercept_):
            array(value)
    else:
        raise ValueError("Unsupported model type for anomaly calibration.")
    return digest.hexdigest()


def calibrate_anomalies(bundle, actual, predicted, *, quantile=0.99):
    """Set the error threshold using the reserved calibration data."""
    evaluate_predictions(actual, predicted)  # Checks alignment and finite observations.
    if not 0 < quantile < 1:
        raise ValueError("Quantile must be strictly between zero and one.")
    if not actual.index.is_monotonic_increasing:
        raise ValueError("Calibration timestamps must be chronological.")
    latest_used = pd.Timestamp(bundle.metadata.get("validation_end", bundle.metadata["train_end"]))
    if actual.index.min() <= latest_used:
        raise ValueError("Calibration must follow training and model selection.")
    boundaries = bundle.metadata.get("split_boundaries")
    if boundaries and (actual.index.min() < pd.Timestamp(boundaries["calibration_start"])
                       or actual.index.max() >= pd.Timestamp(boundaries["test_start"])):
        raise ValueError("Calibration must stay within its reserved time boundaries.")
    errors = np.abs(actual.to_numpy() - predicted.to_numpy())
    threshold = float(np.quantile(errors, quantile, method="linear"))
    return ResidualDetector(threshold, quantile, str(actual.index.min()),
                            str(actual.index.max()), len(actual), model_fingerprint(bundle))


def detect_anomalies(bundle, detector, results):
    """Add error scores and anomaly flags. Missing values stay unscored."""
    if detector.model_fingerprint != model_fingerprint(bundle):
        raise ValueError("Detector belongs to a different prediction model; recalibrate it.")
    if not {"actual_wh", "predicted_wh"}.issubset(results.columns):
        raise ValueError("Anomaly scoring requires actual_wh and predicted_wh.")
    out = results.copy()
    for name in ("actual_wh", "predicted_wh"):
        try:
            out[name] = pd.to_numeric(out[name], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("Anomaly values must be numeric or missing.") from exc
        known = out[name].dropna()
        if not np.isfinite(known.to_numpy()).all() or (known < 0).any():
            raise ValueError("Observed consumption and forecasts must be finite and nonnegative.")
    eligible = out[["actual_wh", "predicted_wh"]].notna().all(axis=1)
    out["residual_wh"] = out.actual_wh - out.predicted_wh
    out["anomaly_score"] = out.residual_wh.abs()
    out["anomaly_threshold_wh"] = detector.threshold_wh
    out["is_anomaly"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out.loc[eligible, "is_anomaly"] = out.loc[eligible, "anomaly_score"] > detector.threshold_wh
    out["anomaly_direction"] = "not_scored"
    out.loc[eligible, "anomaly_direction"] = "within_threshold"
    flagged = out.is_anomaly.fillna(False)
    out.loc[flagged & (out.residual_wh > 0), "anomaly_direction"] = "unexpectedly_high"
    out.loc[flagged & (out.residual_wh < 0), "anomaly_direction"] = "unexpectedly_low"
    return out


def save_detector(detector, destination):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(detector), indent=2) + "\n")


def load_detector(source):
    return ResidualDetector(**json.loads(Path(source).read_text()))
