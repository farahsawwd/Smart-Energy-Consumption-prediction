"""Train and compare models: python -m notebooks.05_model_training"""
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from app.data_processing import process_data
from app.features import SplitConfig, chronological_split, prepare_features
from app.prediction import (compare_models, load_model,
                            predict_features, save_model)


def main():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config/model_config.json").read_text())
    split_config = SplitConfig(**{key: config[key] for key in asdict(SplitConfig())})
    raw_path = root / "data/energydata_complete.csv"
    processed, summary = process_data(raw_path)
    partitions = chronological_split(prepare_features(processed), split_config)
    train, validation = partitions["train"], partitions["validation"]
    bundle, comparison = compare_models(train, validation, config)
    bundle.metadata.update({"split_boundaries": asdict(split_config),
                            "data_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                            "feature_columns": list(bundle.feature_columns),
                            "configuration": config})

    destination = root / "report/results"
    destination.mkdir(parents=True, exist_ok=True)
    model_path = root / "models/prediction.joblib"
    save_model(bundle, model_path)
    predictions = predict_features(bundle, validation.X)
    restored_predictions = predict_features(load_model(model_path), validation.X)
    np.testing.assert_allclose(predictions, restored_predictions, rtol=0, atol=0)
    comparison.to_csv(destination / "validation_comparison.csv", index=False)
    best_baseline = comparison[comparison.kind == "baseline"].iloc[0]
    improvement = 100 * (best_baseline.mae_wh - bundle.metadata["validation_mae_wh"]) / best_baseline.mae_wh
    (root / "models/prediction_metadata.json").write_text(json.dumps(bundle.metadata, indent=2) + "\n")

    print(comparison.to_string(index=False))
    print("Selected learned model:", bundle.name)
    print("Best overall validation model:", comparison.iloc[0].model)
    print(f"MAE improvement over best baseline: {improvement:.2f}%")
    print("Saved and reloaded model: predictions match exactly.")
    print("Anomaly calibration and final test metrics have not been calculated.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
