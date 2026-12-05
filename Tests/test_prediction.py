"""Check training, prediction, metrics, and saved models."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_series_equal

from app.evaluation import evaluate_predictions
from app.features import SplitConfig, chronological_split, prepare_features
from app.prediction import (baseline_predictions, compare_models, forecast_next,
                            load_model, predict_features, predict_history,
                            save_model, train_predictor)


def sample():
    return pd.DataFrame({"date": pd.date_range("2016-01-01", periods=800, freq="10min"),
                         "Appliances": 50 + 20 * np.sin(np.arange(800) / 10)})


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = sample()
        cls.features = prepare_features(cls.df)
        config = SplitConfig(*(str(cls.df.date.iloc[i]) for i in (400, 500, 600)))
        cls.parts = chronological_split(cls.features, config)

    def train(self, kind="ridge", **parameters):
        part = self.parts["train"]
        return train_predictor(part.X, part.y, name="test", kind=kind, parameters=parameters)

    def test_metrics_hand_calculation_and_alignment(self):
        index = pd.date_range("2016-01-01", periods=2, freq="10min")
        actual = pd.Series([10., 20.], index=index)
        prediction = pd.Series([13., 16.], index=index)
        metrics = evaluate_predictions(actual, prediction)
        self.assertEqual(metrics["mae_wh"], 3.5)
        self.assertAlmostEqual(metrics["rmse_wh"], np.sqrt(12.5))
        self.assertEqual(metrics["n"], 2)
        for bad in [prediction.iloc[::-1], prediction.iloc[:0], prediction * np.nan]:
            with self.assertRaises(ValueError):
                evaluate_predictions(actual, bad)

    def test_baselines_use_exact_lags(self):
        X = self.parts["validation"].X
        predictions = baseline_predictions(X)
        assert_series_equal(predictions["persistence"], X.lag_10m.rename("predicted_wh"))
        assert_series_equal(predictions["daily_seasonal"], X.lag_24h.rename("predicted_wh"))

    def test_scaling_uses_training_only_and_prediction_does_not_refit(self):
        bundle = self.train(alpha=1)
        scaler = bundle.estimator.named_steps["scaler"]
        np.testing.assert_allclose(scaler.mean_, self.parts["train"].X.mean().to_numpy())
        original_mean = scaler.mean_.copy()
        shifted = self.parts["validation"].X + 1000
        predict_features(bundle, shifted)
        np.testing.assert_array_equal(original_mean, scaler.mean_)
        self.assertEqual(scaler.n_samples_seen_, len(self.parts["train"].X))

    def test_saved_model_and_reordered_columns(self):
        bundle = self.train()
        X = self.parts["validation"].X
        expected = predict_features(bundle, X)
        with TemporaryDirectory() as folder:
            destination = Path(folder) / "model.joblib"
            save_model(bundle, destination)
            assert_series_equal(expected, predict_features(load_model(destination), X))
        assert_series_equal(expected, predict_features(bundle, X[X.columns[::-1]]))
        with self.assertRaises(ValueError):
            predict_features(bundle, X.drop(columns="lag_10m"))
        with self.assertRaises(ValueError):
            predict_features(bundle, X * np.nan)

    def test_forest_reproducible_with_fixed_seed(self):
        first = self.train("random_forest", n_estimators=5, max_depth=3)
        second = self.train("random_forest", n_estimators=5, max_depth=3)
        X = self.parts["validation"].X
        assert_series_equal(predict_features(first, X), predict_features(second, X))

    def test_selection_and_chronology_guards(self):
        config = {"ridge_alphas": [1, 10], "forest_max_depths": [3],
                  "forest_min_samples_leaf": [3], "forest_n_estimators": 5, "random_seed": 42}
        bundle, table = compare_models(self.parts["train"], self.parts["validation"], config)
        self.assertEqual(len(table), 5)
        self.assertTrue((table.n == 100).all())
        self.assertEqual(bundle.name, table[table.kind != "baseline"].iloc[0].model)
        self.assertFalse(bundle.metadata["final_test_evaluated"])
        with self.assertRaises(ValueError):
            compare_models(self.parts["validation"], self.parts["train"], config)
        with self.assertRaises(ValueError):
            train_predictor(self.parts["train"].X, self.parts["train"].y.iloc[::-1],
                            name="bad", kind="ridge")

    def test_history_and_future_interfaces(self):
        bundle = self.train()
        result, excluded = predict_history(bundle, self.df)
        self.assertEqual(len(result), 656)
        self.assertEqual(len(excluded), 144)
        self.assertEqual(result.iloc[0].evaluation_scope, "training_period_or_earlier")
        self.assertEqual(result.iloc[-1].evaluation_scope, "after_training")
        next_result = forecast_next(bundle, self.df)
        self.assertEqual(next_result.iloc[0].target_timestamp, self.df.date.iloc[-1] + pd.Timedelta(minutes=10))
        self.assertTrue(next_result.actual_wh.isna().all())
        with self.assertRaisesRegex(ValueError, "24 hours"):
            forecast_next(bundle, self.df.iloc[-100:])


if __name__ == "__main__":
    unittest.main()
