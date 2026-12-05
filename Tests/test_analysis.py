import unittest
import numpy as np
import pandas as pd
from app import analysis as an, visualization as viz

def sample():
    dates = pd.date_range('2016-01-11', periods=24 * 14, freq='h')
    df = pd.DataFrame({'date': dates, 'Appliances': np.arange(len(dates)) % 100 + 10,
                       'lights': 0, 'T_out': 5.0, 'RH_out': 80.0, 'Windspeed': 2.0})
    df['hour'], df['day_of_week'], df['month'] = dates.hour, dates.dayofweek, dates.month
    return df


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.df = sample()

    def test_profiles_shape(self):
        self.assertEqual(len(an.hourly_profile(self.df)), 24)
        self.assertEqual(list(an.daily_profile(self.df).index), an.DAY_NAMES)

    def test_peaks(self):
        info = an.peak_periods(self.df, 0.9)
        self.assertGreaterEqual(info['peak_rows'], 1)
        self.assertTrue((self.df[self.df['Appliances'] >= info['threshold']].shape[0]) == info['peak_rows'])

    def test_missing_column_and_empty(self):
        with self.assertRaises(ValueError):
            an.hourly_profile(self.df.drop(columns='hour'))
        with self.assertRaises(ValueError):
            an.data_summary(self.df.iloc[0:0])

    def test_plots_return_figures(self):
        for fn in (viz.plot_hourly, viz.plot_daily, viz.plot_heatmap, viz.plot_peaks, viz.plot_distribution):
            self.assertTrue(hasattr(fn(self.df), 'savefig'))


if __name__ == '__main__':
    unittest.main()
