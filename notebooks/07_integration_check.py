"""Create sample inputs and check the saved-model workflow."""
from io import StringIO
import json
from pathlib import Path

import pandas as pd

from app.integration import load_artifacts, run_workflow


def main():
    root = Path(__file__).resolve().parents[1]
    examples = root / "data/examples"
    examples.mkdir(exist_ok=True)
    raw = pd.read_csv(root / "data/energydata_complete.csv")
    sample = raw.tail(432).copy()
    sample.to_csv(examples / "sample_history.csv", index=False)
    sample.tail(100).to_csv(examples / "short_history.csv", index=False)
    sample.drop(index=sample.index[-2]).to_csv(examples / "gapped_history.csv", index=False)
    sample.head(10).drop(columns="Appliances").to_csv(examples / "invalid_missing_appliances.csv", index=False)
    bundle, detector = load_artifacts(root)
    output = run_workflow(examples / "sample_history.csv", bundle, detector)
    assert output["summary"]["scored_rows"] == 288
    assert output["summary"]["excluded_rows"] == 144
    assert len(output["results"]) == 432
    assert output["results"].is_anomaly.iloc[:144].isna().all()
    assert len(output["forecast"]) == 1 and output["forecast"].is_anomaly.isna().all()
    # Check uploads as well as file paths.
    uploaded = run_workflow(StringIO(sample.to_csv(index=False)), bundle, detector)
    pd.testing.assert_frame_equal(output["results"], uploaded["results"])
    outcomes = {"sample_history.csv": output["summary"]}
    for name in ("short_history.csv", "gapped_history.csv"):
        response = run_workflow(examples / name, bundle, detector)
        assert response["forecast"].empty
        assert response["forecast_error"]
        outcomes[name] = {**response["summary"], "forecast_error": response["forecast_error"]}
    try:
        run_workflow(examples / "invalid_missing_appliances.csv", bundle, detector)
    except ValueError as exc:
        outcomes["invalid_missing_appliances.csv"] = {"expected_error": str(exc)}
    else:
        raise AssertionError("Invalid upload should have been rejected.")
    (examples / "expected_behavior.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    print(json.dumps(outcomes, indent=2))
    print("Saved-artifact integration checks passed.")


if __name__ == "__main__":
    main()
