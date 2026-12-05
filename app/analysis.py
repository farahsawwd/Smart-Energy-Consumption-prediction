"""Reusable analysis functions for the smart energy application (Student 3).

All functions take the processed DataFrame from app.data_processing.process_data
and return pandas objects, so the Streamlit app and notebooks can reuse them.
"""
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
DAY_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
TARGET = 'Appliances'


def _check(df, cols=(TARGET, 'date')):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f'Missing columns for analysis: {missing}')
    if df.empty:
        raise ValueError('Cannot analyse an empty dataset.')


def descriptive_stats(df, columns=None):
    """Describe numeric columns (count, mean, std, quartiles, skew)."""
    _check(df)
    columns = columns or [TARGET, 'lights', 'T_out', 'RH_out', 'Windspeed']
    columns = [c for c in columns if c in df.columns]
    stats = df[columns].describe().T
    stats['skew'] = df[columns].skew()
    return stats.round(2)


def hourly_profile(df):
    """Mean / median consumption for each hour of the day."""
    _check(df, (TARGET, 'hour'))
    return df.groupby('hour')[TARGET].agg(['mean', 'median', 'max']).round(2)


def daily_profile(df):
    """Mean consumption per day of week (Mon..Sun)."""
    _check(df, (TARGET, 'day_of_week'))
    out = df.groupby('day_of_week')[TARGET].mean().round(2)
    out.index = [DAY_NAMES[i] for i in out.index]
    return out


def monthly_profile(df):
    """Mean consumption per month (seasonal pattern; dataset spans Jan-May)."""
    _check(df, (TARGET, 'month'))
    return df.groupby('month')[TARGET].agg(['mean', 'count']).round(2)


def weekday_weekend(df):
    """Compare mean consumption per hour on weekdays vs weekends."""
    _check(df, (TARGET, 'hour', 'day_of_week'))
    kind = np.where(df['day_of_week'] >= 5, 'Weekend', 'Weekday')
    return df.groupby([kind, 'hour'])[TARGET].mean().unstack(0).round(2)


def heatmap_table(df):
    """Hour x day-of-week table of mean consumption (for a heatmap)."""
    _check(df, (TARGET, 'hour', 'day_of_week'))
    table = df.pivot_table(index='day_of_week', columns='hour', values=TARGET, aggfunc='mean')
    table.index = [DAY_NAMES[i] for i in table.index]
    return table.round(1)


def peak_periods(df, quantile=0.95):
    """Return peak threshold, share of peak readings, and peak count per hour."""
    _check(df, (TARGET, 'hour'))
    threshold = float(df[TARGET].quantile(quantile))
    peaks = df[df[TARGET] >= threshold]
    return {
        'threshold': threshold,
        'peak_rows': len(peaks),
        'peak_hours': peaks['hour'].value_counts().sort_index(),
        'top_hour': int(peaks['hour'].value_counts().idxmax()),
        'top_readings': df.nlargest(10, TARGET)[['date', TARGET]],
    }


def correlations(df, top=10):
    """Correlation of every numeric column with the target (strongest first)."""
    _check(df)
    corr = df.select_dtypes('number').corr()[TARGET].drop(TARGET)
    return corr.reindex(corr.abs().sort_values(ascending=False).index).head(top).round(3)


def data_summary(df):
    """One-glance dictionary for the app's summary panel."""
    _check(df)
    return {
        'rows': len(df),
        'start': df['date'].min(),
        'end': df['date'].max(),
        'mean_wh': round(float(df[TARGET].mean()), 2),
        'median_wh': round(float(df[TARGET].median()), 2),
        'max_wh': float(df[TARGET].max()),
        'total_kwh': round(float(df[TARGET].sum()) / 1000, 1),
    }
