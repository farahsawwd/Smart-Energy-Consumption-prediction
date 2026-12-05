"""Calibrate the detector and evaluate the fixed model: python -m notebooks.06_final_evaluation"""
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.anomaly_detection import calibrate_anomalies, detect_anomalies, save_detector
from app.anomaly_evaluation import synthetic_evaluation
from app.data_processing import process_data
from app.evaluation import evaluate_predictions
from app.features import SplitConfig, chronological_split, prepare_features
from app.prediction import baseline_predictions, load_model, predict_features, save_model


def main():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config/anomaly_config.json").read_text())
    if config["quantile_method"] != "linear" or config["comparison"] != "strictly_greater":
        raise ValueError("This implementation uses linear quantiles and a strict greater-than threshold.")
    bundle = load_model(root / "models/prediction.joblib")
    source = root / "data/energydata_complete.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != bundle.metadata["data_sha256"]:
        raise ValueError("Dataset differs from the one used for model selection.")
    processed, _ = process_data(source)
    parts = chronological_split(prepare_features(processed), SplitConfig(**bundle.metadata["split_boundaries"]))
    calibration, test = parts["calibration"], parts["test"]
    detector = calibrate_anomalies(bundle, calibration.y, predict_features(bundle, calibration.X),
                                    quantile=config["residual_quantile"])
    save_detector(detector, root / "models/anomaly_detector.json")
    result = test.metadata.copy()
    result["actual_wh"] = test.y
    result["predicted_wh"] = predict_features(bundle, test.X)
    result = detect_anomalies(bundle, detector, result)
    result["evaluation_scope"] = "final_test"
    result["model"] = bundle.name
    metrics = [{"model": bundle.name, **evaluate_predictions(test.y, result.predicted_wh)}]
    for name, predicted in baseline_predictions(test.X).items():
        metrics.append({"model": name, **evaluate_predictions(test.y, predicted)})
        result[name + "_wh"] = predicted
    metrics = pd.DataFrame(metrics)
    destination = root / "report/results"
    destination.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(destination / "test_metrics.csv", index=False)
    result.to_csv(destination / "test_predictions.csv", index=False)
    daily = result.groupby(result.index.date).agg(readings=("is_anomaly", "count"),
                                                 alerts=("is_anomaly", "sum"))
    daily["alert_rate"] = daily.alerts / daily.readings

    # Use the training cutoff to keep the test groups fixed.
    peak_cutoff = float(parts["train"].y.quantile(0.95))
    synthetic, events = synthetic_evaluation(processed, test.X.index, bundle, detector, config)
    synthetic.to_csv(destination / "synthetic_metrics.csv", index=False)

    forest = metrics.iloc[0]
    baseline = metrics.loc[metrics.model == "persistence"].iloc[0]
    summary = {
        "evaluation_protocol": "rolling one-step; parameters and threshold frozen before test",
        "test_start": str(test.X.index.min()), "test_end": str(test.X.index.max()),
        "test_readings": len(result), "selected_model": bundle.name,
        "mae_wh": float(forest.mae_wh), "rmse_wh": float(forest.rmse_wh),
        "mae_improvement_vs_persistence_percent": float(100 * (baseline.mae_wh - forest.mae_wh) / baseline.mae_wh),
        "rmse_improvement_vs_persistence_percent": float(100 * (baseline.rmse_wh - forest.rmse_wh) / baseline.rmse_wh),
        "training_p95_wh": peak_cutoff, "anomaly_threshold_wh": detector.threshold_wh,
        "candidate_anomalies": int(result.is_anomaly.sum()),
        "alert_rate": float(result.is_anomaly.mean()),
        "high_flags": int((result.anomaly_direction == "unexpectedly_high").sum()),
        "low_flags": int((result.anomaly_direction == "unexpectedly_low").sum()),
        "anomaly_ground_truth_available": False,
        "synthetic_scenarios": len(synthetic), "synthetic_events": len(events),
        "calibration": asdict(detector), "synthetic_config": config,
        "caveats": ["Alert rate is not a false-positive rate.",
                    "Synthetic precision/recall/F1 describe injected interventions only.",
                    "Follow-on 24-hour windows are excluded from synthetic point precision and reported separately.",
                    "Unchanged background is not verified normal; flatline interventions can include unchanged values.",
                    "No refitting or tuning was performed after test results were observed."]}
    (destination / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    bundle.metadata.update({"final_test_evaluated": True, "anomaly_calibrated": True,
                            "test_end": summary["test_end"], "anomaly_threshold_wh": detector.threshold_wh})
    save_model(bundle, root / "models/prediction.joblib")
    (root / "models/prediction_metadata.json").write_text(json.dumps(bundle.metadata, indent=2) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    first = result.iloc[:432]
    axes[0, 0].plot(first.target_timestamp, first.actual_wh, label="Actual", linewidth=1)
    axes[0, 0].plot(first.target_timestamp, first.predicted_wh, label="Forecast", linewidth=1)
    flagged = first[first.is_anomaly]
    axes[0, 0].scatter(flagged.target_timestamp, flagged.actual_wh, color="red", s=18, label="Candidate anomaly", zorder=3)
    axes[0, 0].set(title="Final test: first 72 hours", ylabel="Wh")
    axes[0, 0].tick_params(axis="x", rotation=25)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].scatter(result.actual_wh, result.predicted_wh, alpha=0.25, s=8)
    limit = max(result.actual_wh.max(), result.predicted_wh.max())
    axes[0, 1].plot([0, limit], [0, limit], "k--")
    axes[0, 1].set(title="All final-test readings", xlabel="Actual Wh", ylabel="Predicted Wh")
    axes[1, 0].hist(result.residual_wh, bins=50, color="#386a93")
    axes[1, 0].axvline(detector.threshold_wh, color="red", linestyle="--")
    axes[1, 0].axvline(-detector.threshold_wh, color="red", linestyle="--")
    axes[1, 0].set(title="Residuals and fixed anomaly threshold", xlabel="Actual - predicted (Wh)", ylabel="Count")
    axes[1, 1].bar(np.arange(len(daily)), daily.alerts, color="#386a93")
    axes[1, 1].set(title="Candidate alerts per day", xlabel="Day of test period (starting 7 May)", ylabel="Alerts")
    fig.savefig(root / "report/figures/prediction_results.png", dpi=150)
    plt.close(fig)
    print(metrics.to_string(index=False))
    print(json.dumps({key: summary[key] for key in ["anomaly_threshold_wh", "candidate_anomalies", "alert_rate",
                                                   "mae_improvement_vs_persistence_percent"]}, indent=2))
    print(synthetic.to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
