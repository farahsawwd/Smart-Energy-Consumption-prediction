"""Run from the repository root: python -m notebooks.02_data_processing"""
import json
import logging
from pathlib import Path
from app.data_processing import process_data, export_data

BASE = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    df, summary = process_data(BASE / 'data/energydata_complete.csv')
    export_data(df, BASE / 'data/cleaned_energy_data.csv')
    print(json.dumps(summary, indent=2))
    print(df[['date', 'Appliances', 'hour', 'day_of_week', 'month']].head().to_string(index=False))
