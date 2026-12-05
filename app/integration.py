"""Connect CSV processing, prediction, and anomaly detection."""
from pathlib import Path

import numpy as np
import pandas as pd

from app.anomaly_detection import detect_anomalies, load_detector
from app.data_processing import process_data
from app.prediction import forecast_next, load_model, predict_history


def load_artifacts(project_root=None):
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    return (load_model(root / "models/prediction.joblib"),
            load_detector(root / "models/anomaly_detector.json"))


def label_reference_periods(results, bundle):
    """Label dates against the original experiment, including uploaded readings."""
    out = results.copy()
    out["reference_period"] = "outside_reference_dates"
    bounds = bundle.metadata.get("split_boundaries")
    if bounds:
        dates = pd.to_datetime(out.target_timestamp)
        training_start = pd.Timestamp(bundle.metadata["train_start"])
        validation = pd.Timestamp(bounds["validation_start"])
        calibration = pd.Timestamp(bounds["calibration_start"])
        test = pd.Timestamp(bounds["test_start"])
        end = pd.Timestamp(bundle.metadata.get("test_end", "2016-05-27 18:00:00"))
        for label, mask in (
            ("training", (dates >= training_start) & (dates < validation)),
            ("model_selection", (dates >= validation) & (dates < calibration)),
            ("anomaly_calibration", (dates >= calibration) & (dates < test)),
            ("test_dates", (dates >= test) & (dates <= end)),
        ):
            out.loc[mask, "reference_period"] = label
    return out


def run_workflow(source, bundle, detector):
    """Process a CSV and return results, a forecast, and summaries.

    Invalid input raises ValueError; missing history is reported in the results."""
    processed, processing = process_data(source)
    scored, exclusions = predict_history(bundle, processed)
    scored = detect_anomalies(bundle, detector, scored)
    skipped = pd.DataFrame(index=exclusions.index)
    skipped["target_timestamp"] = skipped.index
    skipped["forecast_origin"] = skipped.index - pd.Timedelta(minutes=10)
    skipped["actual_wh"] = processed.set_index("date").Appliances.reindex(skipped.index)
    skipped["predicted_wh"] = np.nan
    skipped["status"] = exclusions.reason
    skipped["evaluation_scope"] = "not_scored"
    skipped["model"] = bundle.name
    skipped = detect_anomalies(bundle, detector, skipped)
    results = pd.concat([scored, skipped]).sort_index()
    results["is_anomaly"] = results.is_anomaly.astype("boolean")
    results = label_reference_periods(results, bundle)
    forecast_error = None
    try:
        future = detect_anomalies(bundle, detector, forecast_next(bundle, processed))
    except ValueError as exc:
        future = pd.DataFrame()
        forecast_error = str(exc)
    known = results.is_anomaly.notna()
    flags = int(results.is_anomaly.fillna(False).sum())
    summary = {"processed_rows": len(processed), "scored_rows": int(known.sum()),
               "excluded_rows": int((~known).sum()), "candidate_anomalies": flags,
               "alert_rate": float(flags / known.sum()) if known.any() else None,
               "threshold_wh": detector.threshold_wh,
               "interpretation": "Candidate unusual readings, not confirmed faults or energy waste."}
    return {"results": results.reset_index(drop=True), "forecast": future.reset_index(drop=True),
            "summary": summary, "processing": processing,
            "exclusions": exclusions.reset_index(), "forecast_error": forecast_error}
