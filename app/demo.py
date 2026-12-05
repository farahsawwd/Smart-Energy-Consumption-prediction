"""Run with: streamlit run app/demo.py"""
from pathlib import Path
import sys

# Streamlit runs this file directly; make the project package importable.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.integration import load_artifacts, run_workflow

st.set_page_config(page_title="Energy forecast and review", page_icon="⚡", layout="wide")
st.title("Energy forecast and review")
st.write("Predict the next ten-minute reading and review unexpectedly high or low consumption.")
st.caption("Demonstration trained on one household, January–April 2016. Candidate alerts are not confirmed faults or energy waste.")


@st.cache_resource
def saved_artifacts(model_modified, detector_modified):
    return load_artifacts(ROOT)


try:
    bundle, detector = saved_artifacts((ROOT / "models/prediction.joblib").stat().st_mtime_ns,
                                        (ROOT / "models/anomaly_detector.json").stat().st_mtime_ns)
except (OSError, ValueError) as exc:
    st.error(f"The saved prediction model and detector could not be loaded: {exc}")
    st.stop()

choice = st.sidebar.selectbox("Readings to explore", ["Example: three days", "Full reference dataset", "Upload CSV"])
if choice == "Upload CSV":
    source = st.sidebar.file_uploader("Energy readings CSV", type=["csv"])
    st.sidebar.caption("Use the reference CSV column format. Forecasting requires 24 hours of complete ten-minute history.")
    if source is None:
        st.info("Choose a CSV file to see predictions and candidate anomalies.")
        st.stop()
else:
    source = ROOT / ("data/examples/sample_history.csv" if choice.startswith("Example")
                     else "data/energydata_complete.csv")

try:
    output = run_workflow(source, bundle, detector)
except (ValueError, OSError) as exc:
    st.error(str(exc))
    st.stop()

summary = output["summary"]
columns = st.columns(3)
columns[0].metric("Scored readings", f"{summary['scored_rows']:,}")
columns[1].metric("Candidate unusual readings", summary["candidate_anomalies"])
columns[2].metric("Unscored readings", summary["excluded_rows"])
if not output["forecast"].empty:
    forecast = output["forecast"].iloc[0]
    st.metric(f"Forecast for {forecast.target_timestamp:%d %b %Y, %H:%M}", f"{forecast.predicted_wh:.1f} Wh")
    st.caption("An anomaly decision for this future reading becomes available only after its actual value arrives.")
else:
    st.info(output["forecast_error"])

explore, evaluation = st.tabs(["Explore readings", "Recorded final evaluation"])
with explore:
    results = output["results"]
    scored = results[results.predicted_wh.notna()]
    if not scored.empty:
        st.subheader("Actual and predicted consumption")
        st.caption("Most recent 48 hours of scored readings. Earlier observed readings supply history for each next forecast.")
        st.line_chart(scored.tail(288).set_index("target_timestamp")[["actual_wh", "predicted_wh"]])
        st.subheader("Candidate unusual readings")
        flagged = results[results.is_anomaly.fillna(False)]
        if flagged.empty:
            st.info("No scored readings exceeded the fixed anomaly threshold.")
        else:
            st.dataframe(flagged[["target_timestamp", "actual_wh", "predicted_wh", "anomaly_score",
                                  "anomaly_direction", "reference_period"]], hide_index=True)
    else:
        st.info("More complete historical readings are needed before observations can be scored.")
    st.caption("Blank anomaly flags mean unscored, not normal. Reference-period labels describe dates and do not certify uploaded data as an independent test.")
    st.download_button("Download all results", results.to_csv(index=False), "energy_results.csv", "text/csv")
    if not output["forecast"].empty:
        st.download_button("Download next forecast", output["forecast"].to_csv(index=False), "next_forecast.csv", "text/csv")
    with st.expander("Processing summary"):
        st.json(output["processing"])

with evaluation:
    st.write("These fixed results come from the original held-out period: 7–27 May 2016. They do not measure an uploaded file.")
    metrics_path = ROOT / "report/results/test_metrics.csv"
    if metrics_path.exists():
        st.dataframe(pd.read_csv(metrics_path).round(2), hide_index=True)
        st.image(str(ROOT / "report/figures/prediction_results.png"))
    st.write("The dataset has no confirmed anomaly labels. Injected-event tests are documented separately and do not establish real fault-detection accuracy.")
