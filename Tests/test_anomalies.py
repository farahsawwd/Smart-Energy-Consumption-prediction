from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from app.anomaly_detection import (calibrate_anomalies, detect_anomalies,
                                   load_detector, model_fingerprint, save_detector)
from app.anomaly_evaluation import summarize_injections
from app.data_processing import REQUIRED
from app.features import SplitConfig, chronological_split, prepare_features
from app.integration import run_workflow
from app.prediction import load_model, predict_features, save_model, train_predictor


class AnomalyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.DataFrame({c: np.repeat(10., 900) for c in REQUIRED})
        cls.df["date"] = pd.date_range("2016-01-01", periods=900, freq="10min")
        cls.df["Appliances"] = 100 + 25 * np.sin(np.arange(900) / 10)
        config = SplitConfig(*(str(cls.df.date.iloc[i]) for i in (400, 500, 600)))
        cls.parts = chronological_split(prepare_features(cls.df), config)
        train = cls.parts["train"]
        cls.bundle = train_predictor(train.X, train.y, name="test_ridge", kind="ridge")
        cls.bundle.metadata["validation_end"] = str(cls.df.date.iloc[499])
        cls.bundle.metadata["split_boundaries"] = vars(config)
        calibration = cls.parts["calibration"]
        cls.detector = calibrate_anomalies(cls.bundle, calibration.y,
                                           predict_features(cls.bundle, calibration.X))

    def test_calibration_quantile_and_boundaries(self):
        part = self.parts["calibration"]
        predictions = predict_features(self.bundle, part.X)
        expected = np.quantile(np.abs(part.y - predictions), .99, method="linear")
        self.assertAlmostEqual(self.detector.threshold_wh, expected)
        for name in ("train", "validation", "test"):
            part = self.parts[name]
            with self.assertRaises(ValueError):
                calibrate_anomalies(self.bundle, part.y, predict_features(self.bundle, part.X))

    def test_strict_threshold_direction_and_missing_values(self):
        detector = replace(self.detector, threshold_wh=50)
        result = detect_anomalies(self.bundle, detector, pd.DataFrame({
            "actual_wh": [150., 151., 49., np.nan, 10.],
            "predicted_wh": [100., 100., 100., 100., np.nan]}))
        self.assertEqual(result.is_anomaly.iloc[:3].tolist(), [False, True, True])
        self.assertTrue(result.is_anomaly.iloc[3:].isna().all())
        self.assertEqual(result.anomaly_direction.iloc[1], "unexpectedly_high")
        self.assertEqual(result.anomaly_direction.iloc[2], "unexpectedly_low")
        self.assertEqual(detector.threshold_wh, 50)
        with self.assertRaises(ValueError):
            detect_anomalies(self.bundle, detector, pd.DataFrame({"actual_wh": [np.inf], "predicted_wh": [1]}))

    def test_detector_persistence_and_model_binding(self):
        with TemporaryDirectory() as folder:
            save_detector(self.detector, Path(folder) / "detector.json")
            save_model(self.bundle, Path(folder) / "model.joblib")
            restored = load_model(Path(folder) / "model.joblib")
            self.assertEqual(load_detector(Path(folder) / "detector.json"), self.detector)
            self.assertEqual(model_fingerprint(restored), self.detector.model_fingerprint)
        with self.assertRaises(ValueError):
            detect_anomalies(self.bundle, replace(self.detector, model_fingerprint="other"),
                             pd.DataFrame({"actual_wh": [1], "predicted_wh": [1]}))

    def test_synthetic_metrics_separate_follow_on_alerts(self):
        summary = summarize_injections([0, 1, 0, 1, 0, 1, 0, 0],
                                       [0, 1, 1, 0, 0, 0, 0, 0],
                                       [0, 0, 0, 1, 1, 0, 0, 0], [(1, 3)])
        self.assertEqual(summary["tp"], 1)
        self.assertEqual(summary["fn"], 1)
        self.assertEqual(summary["background_alerts"], 1)
        self.assertEqual(summary["follow_on_alerts"], 1)
        self.assertEqual(summary["synthetic_f1"], .5)
        self.assertEqual(summary["event_recall"], 1)

    def test_forest_fingerprint_survives_repeated_saves(self):
        train = self.parts["train"]
        bundle = train_predictor(train.X, train.y, name="forest", kind="random_forest",
                                 parameters={"n_estimators": 3, "max_depth": 3})
        fingerprint = model_fingerprint(bundle)
        with TemporaryDirectory() as folder:
            for i in range(3):
                path = Path(folder) / f"model{i}.joblib"
                save_model(bundle, path)
                bundle = load_model(path)
                self.assertEqual(model_fingerprint(bundle), fingerprint)

    def test_complete_csv_workflow_and_nullable_exports(self):
        response = run_workflow(StringIO(self.df.to_csv(index=False)), self.bundle, self.detector)
        self.assertEqual(response["summary"]["scored_rows"], 756)
        self.assertEqual(response["summary"]["excluded_rows"], 144)
        self.assertEqual(len(response["results"]), 900)
        self.assertTrue(response["results"].is_anomaly.iloc[:144].isna().all())
        self.assertTrue(response["forecast"].is_anomaly.isna().all())
        exported = pd.read_csv(StringIO(response["results"].to_csv(index=False)))
        self.assertEqual(len(exported), 900)
        self.assertTrue(exported.is_anomaly.iloc[:144].isna().all())

    def test_short_gapped_and_invalid_uploads(self):
        for df in (self.df.iloc[-100:], self.df.drop(index=898)):
            response = run_workflow(StringIO(df.to_csv(index=False)), self.bundle, self.detector)
            self.assertTrue(response["forecast"].empty)
            self.assertIn("24 hours", response["forecast_error"])
        with self.assertRaises(ValueError):
            run_workflow(StringIO(self.df.drop(columns="Appliances").to_csv(index=False)),
                         self.bundle, self.detector)


if __name__ == "__main__":
    unittest.main()
