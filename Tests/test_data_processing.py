import unittest
from io import StringIO
import pandas as pd
from app.data_processing import REQUIRED, clean_data, transform_data, process_data, export_data

class ProcessingTests(unittest.TestCase):
    def setUp(self):
        row = dict.fromkeys(REQUIRED, 10)
        row['date'] = '2016-01-11 17:00:00'
        self.df = pd.DataFrame([row])

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            clean_data(self.df.drop(columns='Appliances'))

    def test_duplicate(self):
        clean, counts = clean_data(pd.concat([self.df, self.df]))
        self.assertEqual(len(clean), 1)
        self.assertEqual(counts['duplicates_removed'], 1)

    def test_invalid_rows(self):
        for col, val in [('date', 'invalid'), ('Appliances', -1), ('RH_1', 101), ('T1', None), ('lights', 'bad')]:
            bad = self.df.copy()
            bad[col] = val
            clean, counts = clean_data(pd.concat([self.df, bad]))
            self.assertEqual(len(clean), 1)
            self.assertEqual(counts['invalid_rows_removed'], 1)

    def test_high_reading_preserved(self):
        self.df['Appliances'] = 1080
        clean, _ = clean_data(self.df)
        self.assertEqual(clean.iloc[0]['Appliances'], 1080)

    def test_conflicting_timestamp(self):
        other = self.df.copy()
        other['Appliances'] = 20
        with self.assertRaises(ValueError):
            clean_data(pd.concat([self.df, other]))

    def test_transform_and_export(self):
        result, summary = process_data(StringIO(self.df.to_csv(index=False)))
        self.assertEqual(result.iloc[0]['hour'], 17)
        self.assertEqual(result.iloc[0]['day_of_week'], 0)
        self.assertEqual(result.iloc[0]['month'], 1)
        self.assertEqual(summary['processed_rows'], 1)
        self.assertIn('day_of_week', export_data(result))

if __name__ == '__main__':
    unittest.main()
