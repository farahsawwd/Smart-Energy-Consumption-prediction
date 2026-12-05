"""Reusable data preparation for the smart energy application."""
import logging
from pathlib import Path
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)
NUMERIC = ['Appliances', 'lights'] + [c for i in range(1, 10) for c in (f'T{i}', f'RH_{i}')] + ['T_out', 'Press_mm_hg', 'RH_out', 'Windspeed', 'Visibility', 'Tdewpoint', 'rv1', 'rv2']
REQUIRED = ['date'] + NUMERIC


def load_data(source):
    """Load a CSV path or uploaded file."""
    try:
        return pd.read_csv(source)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.error('CSV loading failed: %s', exc)
        raise ValueError('Unable to read the CSV file.') from exc


def validate_data(df):
    """Reject empty inputs and missing required columns."""
    if df.empty:
        raise ValueError('The dataset is empty.')
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')


def clean_data(df):
    """Remove unusable rows and exact duplicates; preserve high energy readings."""
    validate_data(df)
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df[NUMERIC] = df[NUMERIC].replace([np.inf, -np.inf], np.nan)
    invalid = df[REQUIRED].isna().any(axis=1)
    for col in ['Appliances', 'lights', 'Windspeed', 'Visibility']:
        invalid |= df[col] < 0
    for col in [f'RH_{i}' for i in range(1, 10)] + ['RH_out']:
        invalid |= ~df[col].between(0, 100)
    invalid |= df['Press_mm_hg'] <= 0
    invalid_count = int(invalid.sum())
    df = df.loc[~invalid].copy()
    duplicates = int(df.duplicated(subset=REQUIRED).sum())
    df = df.drop_duplicates(subset=REQUIRED)
    if df['date'].duplicated().any():
        raise ValueError('Conflicting readings share a timestamp; review the source data.')
    if df.empty:
        raise ValueError('No valid rows remain after cleaning.')
    df = df.sort_values('date').reset_index(drop=True)
    logger.info('Removed %d invalid rows and %d duplicate rows.', invalid_count, duplicates)
    return df, {'invalid_rows_removed': invalid_count, 'duplicates_removed': duplicates}


def transform_data(df):
    """Add calendar features without fitting any model or scaling the data."""
    df = df.copy()
    df['hour'] = df['date'].dt.hour
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    return df


def export_data(df, destination=None):
    """Return CSV text for downloads, or write to a specified path."""
    return df.to_csv(destination, index=False)


def process_data(source):
    """Return processed DataFrame and a dictionary of processing results."""
    try:
        raw = load_data(source)
        cleaned, counts = clean_data(raw)
        result = transform_data(cleaned)
        summary = {'original_rows': len(raw), 'original_columns': len(raw.columns),
                   'original_missing_values': int(raw.isna().sum().sum()),
                   **counts, 'processed_rows': len(result), 'processed_columns': len(result.columns),
                   'remaining_missing_required_values': int(result[REQUIRED].isna().sum().sum()),
                   'non_10_minute_intervals': int(result['date'].diff().dropna().ne(pd.Timedelta(minutes=10)).sum())}
        logger.info('Processing summary: %s', summary)
        return result, summary
    except ValueError as exc:
        logger.error('Processing failed: %s', exc)
        raise
