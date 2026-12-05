"""Inspect features and splits: python -m notebooks.04_feature_preparation"""
import logging
from pathlib import Path

from app.data_processing import process_data
from app.features import chronological_split, prepare_features


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    root = Path(__file__).resolve().parents[1]
    df, summary = process_data(root / "data" / "energydata_complete.csv")
    features = prepare_features(df)
    partitions = chronological_split(features)
    print("Processing summary:", summary)
    print("Feature columns:", list(features.X.columns))
    print("Exclusions:", features.exclusions.reason.value_counts().to_dict())
    for name, part in partitions.items():
        print(f"{name}: {len(part.X)} targets; {part.X.index.min()} to {part.X.index.max()}")
    print("First eligible features:")
    print(features.X.head(3).to_string())
    next_row = prepare_features(df, include_next=True)
    print("Next forecast target:", next_row.X.index[-1])
