"""Check feature values, history gaps, and time splits."""
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from app.features import INTERVAL, SplitConfig, chronological_split, prepare_features


def sample(n=800):
    return pd.DataFrame({"date": pd.date_range("2016-01-01", periods=n, freq="10min"),
                         "Appliances": np.arange(n, dtype=float) + 10})


class FeatureTests(unittest.TestCase):
    def test_known_values_and_warm_up(self):
        df = sample()
        original = df.copy(deep=True)
        out = prepare_features(df)
        first = out.X.iloc[0]
        self.assertEqual(out.X.index[0], df.date.iloc[144])
        self.assertEqual(first.lag_10m, 153)
        self.assertEqual(first.lag_24h, 10)
        self.assertEqual(first.mean_1h, np.mean(np.arange(148, 154)))
        self.assertEqual(first.mean_24h, np.mean(np.arange(10, 154)))
        self.assertEqual(out.y.iloc[0], 154)
        self.assertEqual(len(out.exclusions), 144)
        self.assertTrue((out.exclusions.reason == "warm_up").all())
        self.assertTrue((out.metadata.target_timestamp - out.metadata.forecast_origin == INTERVAL).all())
        assert_frame_equal(df, original)

    def test_current_target_and_future_cannot_change_features(self):
        df = sample()
        before = prepare_features(df)
        cutoff = df.date.iloc[400]
        df.loc[df.date >= cutoff, "Appliances"] += 10000
        after = prepare_features(df)
        assert_frame_equal(before.X.loc[:cutoff], after.X.loc[:cutoff])
        self.assertNotEqual(before.y.loc[cutoff], after.y.loc[cutoff])

    def test_gaps_require_a_new_complete_day(self):
        df = sample()
        missing = df.date.iloc[200]
        out = prepare_features(df.drop(index=200))
        self.assertNotIn(missing + INTERVAL, out.X.index)
        self.assertNotIn(missing + pd.Timedelta(days=1), out.X.index)
        recovered = missing + pd.Timedelta(days=1) + INTERVAL
        self.assertIn(recovered, out.X.index)
        self.assertEqual(out.X.loc[recovered, "lag_24h"], 211)
        self.assertEqual(out.exclusions.loc[missing + INTERVAL, "reason"], "missing_history")

    def test_next_forecast_matches_last_known_history(self):
        df = sample()
        out = prepare_features(df, include_next=True)
        self.assertEqual(out.X.index[-1], df.date.iloc[-1] + INTERVAL)
        self.assertEqual(out.X.iloc[-1].lag_10m, df.Appliances.iloc[-1])
        self.assertTrue(pd.isna(out.y.iloc[-1]))
        self.assertEqual(out.metadata.iloc[-1].status, "awaiting_actual")
        with self.assertRaisesRegex(ValueError, "observed targets"):
            chronological_split(out)

    def test_invalid_inputs(self):
        df = sample()
        cases = [df.iloc[:0], df.drop(columns="Appliances"),
                 pd.concat([df, df.iloc[:1]])]
        for column, value in [("date", "bad"), ("date", None),
                              ("Appliances", np.inf), ("Appliances", -1),
                              ("Appliances", np.nan)]:
            bad = df.copy()
            bad[column] = bad[column].astype(object)
            bad.loc[0, column] = value
            cases.append(bad)
        irregular = df.copy()
        irregular.loc[1, "date"] += pd.Timedelta(minutes=1)
        cases.append(irregular)
        for bad in cases:
            with self.subTest(case=str(bad.head(1))):
                with self.assertRaises(ValueError):
                    prepare_features(bad)

    def test_short_history_and_unsorted_input(self):
        out = prepare_features(sample(100), include_next=True)
        self.assertTrue(out.X.empty)
        self.assertEqual(len(out.exclusions), 101)
        assert_frame_equal(prepare_features(sample()).X,
                           prepare_features(sample().iloc[::-1]).X)

    def test_splits_cover_all_targets_without_overlap(self):
        df = sample()
        out = prepare_features(df)
        config = SplitConfig(*(str(df.date.iloc[i]) for i in (400, 500, 600)))
        splits = chronological_split(out, config)
        self.assertEqual([len(part.X) for part in splits.values()], [256, 100, 100, 200])
        assert_series_equal(pd.concat([p.y for p in splits.values()]), out.y)
        self.assertEqual(splits["validation"].X.index[0], df.date.iloc[400])
        self.assertEqual(splits["validation"].X.iloc[0].lag_10m, 409)
        for left, right in zip(list(splits.values()), list(splits.values())[1:]):
            self.assertLess(left.y.index.max(), right.y.index.min())
        # Test changes must not affect earlier features.
        df.loc[600:, "Appliances"] += 10000
        changed = chronological_split(prepare_features(df), config)
        for name in ("train", "validation", "calibration"):
            assert_frame_equal(splits[name].X, changed[name].X)

    def test_bad_or_empty_splits(self):
        out = prepare_features(sample())
        for config in (SplitConfig(), SplitConfig("bad", "2016-01-03", "2016-01-04"),
                       SplitConfig("2016-01-04", "2016-01-03", "2016-01-05")):
            with self.assertRaises(ValueError):
                chronological_split(out, config)


if __name__ == "__main__":
    unittest.main()
