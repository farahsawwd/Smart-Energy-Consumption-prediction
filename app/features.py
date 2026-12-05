"""Prepare historical features and chronological data splits."""
from dataclasses import dataclass
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
INTERVAL = pd.Timedelta(minutes=10)
HISTORY_ROWS = 144  # A complete preceding day at ten-minute intervals.
LAGS = {"lag_10m": 10, "lag_20m": 20, "lag_30m": 30,
        "lag_1h": 60, "lag_24h": 1440}


@dataclass
class FeatureSet:
    """Features, targets, timestamps, and rows with missing history."""
    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame
    exclusions: pd.DataFrame


@dataclass(frozen=True)
class SplitConfig:
    """Date boundaries for training, validation, calibration, and testing."""
    validation_start: str = "2016-04-16 15:20:00"
    calibration_start: str = "2016-04-26 22:00:00"
    test_start: str = "2016-05-07 04:40:00"


def _consumption_series(df):
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Provide a nonempty processed DataFrame.")
    missing = {"date", "Appliances"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing model input columns: {sorted(missing)}")
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(df["date"], errors="raise"))
        values = pd.to_numeric(df["Appliances"], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Dates and consumption must be valid numeric/time values.") from exc
    if dates.hasnans or dates.tz is not None:
        raise ValueError("Use valid timezone-naive timestamps matching the source data.")
    if dates.has_duplicates:
        raise ValueError("Duplicate timestamps must be resolved before feature preparation.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Consumption must be finite and nonnegative.")
    series = pd.Series(values, index=dates, name="actual_wh").sort_index()
    # Gaps are allowed, but every observation must be on the same ten-minute grid.
    if ((series.index - series.index[0]) % INTERVAL != pd.Timedelta(0)).any():
        raise ValueError("Readings must follow a consistent ten-minute timestamp grid.")
    series.index.name = "target_timestamp"
    return series


def prepare_features(df, *, include_next=False):
    """Build features from earlier readings. A complete day of history is required.

    include_next adds a future target whose actual value is unknown."""
    observed = _consumption_series(df)
    series = observed.copy()
    if include_next:
        series.loc[observed.index[-1] + INTERVAL] = np.nan
    index = series.index
    X = pd.DataFrame(index=index)
    for name, minutes in LAGS.items():
        # Timestamp lookup avoids mistaking the previous row across a gap for a lag.
        X[name] = observed.reindex(index - pd.Timedelta(minutes=minutes)).to_numpy()
    for label, window, count in (("1h", "1h", 6), ("24h", "24h", HISTORY_ROWS)):
        history = series.rolling(window, closed="left", min_periods=count)
        X[f"mean_{label}"] = history.mean()
        X[f"std_{label}"] = history.std(ddof=0)
    minute_of_day = index.hour * 60 + index.minute
    X["time_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    X["time_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    X["day_of_week"] = index.dayofweek
    X["is_weekend"] = (index.dayofweek >= 5).astype(int)
    eligible = X.notna().all(axis=1)
    reasons = pd.Series("missing_history", index=index, name="reason")
    reasons.loc[index < observed.index[0] + pd.Timedelta(days=1)] = "warm_up"
    exclusions = reasons.loc[~eligible].to_frame()
    metadata = pd.DataFrame({
        "forecast_origin": index - INTERVAL,
        "target_timestamp": index,
        "status": np.where(series.notna(), "observed", "awaiting_actual"),
    }, index=index)
    logger.info("Feature preparation: %d eligible, %d excluded", eligible.sum(), (~eligible).sum())
    return FeatureSet(X.loc[eligible].copy(), series.loc[eligible].copy(),
                      metadata.loc[eligible].copy(), exclusions)


def chronological_split(features, config=None):
    """Split by target time. Earlier observations can supply history across a boundary."""
    config = config or SplitConfig()
    try:
        start, calibration, test = map(pd.Timestamp, (
            config.validation_start, config.calibration_start, config.test_start))
        if any(pd.isna(t) or t.tzinfo is not None for t in (start, calibration, test)):
            raise ValueError
        if not start < calibration < test:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("Split boundaries must be valid, increasing, timezone-naive timestamps.") from exc
    if not (features.X.index.equals(features.y.index)
            and features.X.index.equals(features.metadata.index)):
        raise ValueError("Features, targets, and metadata must be timestamp-aligned.")
    index = features.X.index
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("Feature timestamps must be sorted and unique.")
    if features.y.isna().any():
        raise ValueError("Splitting requires observed targets; prepare without include_next.")

    def masks(times):
        return {"train": times < start,
                "validation": (times >= start) & (times < calibration),
                "calibration": (times >= calibration) & (times < test),
                "test": times >= test}

    excluded_masks = masks(features.exclusions.index)
    result = {}
    for name, mask in masks(index).items():
        if not mask.any():
            raise ValueError(f"No eligible rows in {name}; check history and split boundaries.")
        result[name] = FeatureSet(features.X.loc[mask].copy(), features.y.loc[mask].copy(),
                                 features.metadata.loc[mask].copy(),
                                 features.exclusions.loc[excluded_masks[name]].copy())
        logger.info("%s: %d targets, %s to %s", name, mask.sum(),
                    index[mask][0], index[mask][-1])
    return result
