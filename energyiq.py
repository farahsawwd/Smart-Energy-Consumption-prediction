"""EnergyIQ - Smart Energy Consumption Prediction and Anomaly Detection."""
from pathlib import Path
from io import BytesIO
from html import escape
from xml.sax.saxutils import escape as xml_escape
import hashlib
import zipfile
import pandas as pd
import streamlit as st
import altair as alt
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)
from app import analysis as an, visualization as viz
from app.data_processing import (
    load_data,
    process_data,
    validate_data,
    export_data
)
from app.integration import load_artifacts, run_workflow
# ==========================================================
# APPLICATION CONFIGURATION
# ==========================================================
ROOT = Path(__file__).resolve().parent
st.set_page_config(
    page_title="EnergyIQ",
    page_icon="⚡",
    layout="wide"
)
TEAL = "#0891B2"
BLUE = "#2563EB"
GREEN = "#16A34A"
ORANGE = "#F59E0B"
RED = "#EF4444"
GRAY = "#64748B"
NAVY = "#11253D"
# ==========================================================
# DESIGN SYSTEM
# ==========================================================
st.markdown("""
<style>

.stApp {
    background: #F4F7FB;
    color: #11253D;
}

.block-container {
    padding-top: 2.5rem;
    max-width: 1400px;
}

[data-testid="stSidebar"] {
    background: #11253D;
}

[data-testid="stSidebar"] * {
    color: #E1EDF7 !important;
}

[data-testid="stSidebar"] button {
    background: #204766;
    border: 0;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 9px;
    border-radius: 9px;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #204766;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 14px;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #DCE6EF;
    border-top: 3px solid #0891B2;
    border-radius: 14px;
    padding: 18px;
}

[data-testid="stMetricValue"] {
    font-size: 1.7rem;
}

.stButton button[kind="primary"] {
    background: #1769A5;
    color: white;
    border: 0;
}

.eq-kpi-grid {
    display: grid;
    grid-template-columns: repeat(5,minmax(0,1fr));
    gap: 14px;
    margin: 8px 0 24px;
    container-type: inline-size;
}

.eq-kpi-grid.three {
    grid-template-columns: repeat(3,minmax(0,1fr));
}

.eq-kpi {
    background: white;
    border: 1px solid #DCE6EF;
    border-top: 3px solid var(--accent);
    border-radius: 14px;
    padding: 14px;
    min-height: 140px;
    box-shadow: 0 4px 14px #14263D08;
    display: flex;
    flex-direction: column;
    box-sizing: border-box;
}

.eq-kpi .label {
    font-size: 13px;
    color: #526477;
    font-weight: 600;
    min-height: 40px;
}

.eq-kpi .value {
    font-size: clamp(17px,2cqw,25px);
    font-weight: 750;
    color: #0F172A;
    margin: 8px 0;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}

.eq-kpi-grid.three .eq-kpi { min-height: 115px; }
.eq-kpi-grid.three .eq-kpi .value {
    white-space: normal;
    overflow-wrap: anywhere;
}

.eq-kpi .note {
    font-size: 12px;
    color: #64748B;
    margin-top: auto;
}

.eq-ready {
    display: inline-block;
    background: #DCFCE7;
    color: #166534;
    border-radius: 20px;
    padding: 7px 15px;
    font-size: 13px;
    font-weight: 600;
}

.eq-banner {
    background: linear-gradient(110deg,#11253D,#176B87);
    border-radius: 15px;
    padding: 23px;
    color: white;
    margin: 12px 0 22px;
}

.eq-banner h3 {
    color: white;
    margin: 0 0 8px;
    font-size: 23px;
}

.eq-banner p {
    color: #DCECF4;
    margin: 0;
    font-size: 14px;
}

.eq-active {
    background: #E8F5F3;
    border: 1px solid #B6DED6;
    border-left: 4px solid #059669;
    border-radius: 12px;
    padding: 18px;
    margin: 18px 0;
}

.eq-active .small-label {
    color: #047857;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.eq-active .filename {
    color: #11253D;
    font-size: 20px;
    font-weight: 700;
    margin: 6px 0;
    overflow-wrap: anywhere;
}

.eq-active .details {
    color: #526477;
    font-size: 13px;
}

@media(max-width:1100px) {

    .eq-kpi-grid {
        grid-template-columns: repeat(3,minmax(0,1fr));
    }

    .eq-kpi .value {
        font-size: 21px;
    }

}

@media(max-width:650px) {

    .eq-kpi-grid,
    .eq-kpi-grid.three {
        grid-template-columns: repeat(2,minmax(0,1fr));
    }

    .eq-kpi .value {
        font-size: 17px;
    }

}

@media(max-width:380px) {

    .eq-kpi-grid,
    .eq-kpi-grid.three {
        grid-template-columns: 1fr;
    }

}

</style>
""", unsafe_allow_html=True)
# ==========================================================
# NAVIGATION
# ==========================================================
PAGES = [
    "Overview Dashboard",
    "Upload Dataset",
    "Data Analysis",
    "Energy Prediction",
    "Anomaly Detection",
    "Export & Reports"
]
ICONS = [
    "▦",
    "↑",
    "▥",
    "↗",
    "⚠",
    "↓"
]
with st.sidebar:
    st.title("⚡ EnergyIQ")
    st.caption("SMART ENERGY ANALYTICS")
    st.divider()
    page = st.radio(
        "WORKSPACE",
        PAGES,
        format_func=lambda p: (
            f"{ICONS[PAGES.index(p)]}  {p}"
        )
    )
    st.divider()
    st.caption("ARTI303 · University Project")
    st.caption("Python / Streamlit")
# ==========================================================
# DATA AND MODEL INTEGRATION
# ==========================================================
@st.cache_resource
def artifacts(model_stamp, detector_stamp):
    return load_artifacts(ROOT)
@st.cache_data(show_spinner=False)
def prepare(blob):
    return process_data(BytesIO(blob))
@st.cache_data(show_spinner=False)
def score(blob, model_stamp, detector_stamp):
    bundle, detector = artifacts(
        model_stamp,
        detector_stamp
    )
    return run_workflow(
        BytesIO(blob),
        bundle,
        detector
    )
def activate(blob, name):
    processed, info = prepare(blob)
    if processed.empty:
        raise ValueError(
            "No valid readings remain after processing."
        )
    st.session_state.update(
        blob=blob,
        filename=name,
        processed=processed,
        processing=info,
        dataset_id=hashlib.sha256(blob).hexdigest(),
        output=None,
        pdf_report=None,
        pdf_signature=None
    )
def run_models():
    try:
        st.session_state.output = None
        st.session_state.pdf_report = None
        st.session_state.pdf_signature = None
        with st.spinner(
            "Running prediction and anomaly detection models..."
        ):
            result = score(
                st.session_state.blob,
                (
                    ROOT / "models/prediction.joblib"
                ).stat().st_mtime_ns,
                (
                    ROOT / "models/anomaly_detector.json"
                ).stat().st_mtime_ns
            )
            st.session_state.output = result
        return True
    except Exception as exc:
        st.error(f"Model execution failed: {exc}")
        return False
# ==========================================================
# REUSABLE UI COMPONENTS
# ==========================================================
def banner(title, description):
    st.markdown(
        f"""
        <div class="eq-banner">
            <h3>{escape(title)}</h3>
            <p>{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True
    )
def kpi_cards(items, columns=5):
    card_html = "".join(
        f'<div class="eq-kpi" style="--accent:{color}">'
        f'<div class="label">{escape(str(label))}</div>'
        f'<div class="value">{escape(str(value))}</div>'
        f'<div class="note">{escape(str(note))}</div>'
        f'</div>'
        for label, value, note, color in items
    )
    grid_class = (
        "eq-kpi-grid three"
        if columns == 3
        else "eq-kpi-grid"
    )
    st.markdown(
        f'<div class="{grid_class}">{card_html}</div>',
        unsafe_allow_html=True
    )
def processing_summary(info):
    items = []
    for key, value in info.items():
        label = key.replace("_", " ").capitalize()
        lower = key.lower()
        color = TEAL
        if any(
            word in lower
            for word in ["missing", "invalid", "duplicate", "interval"]
        ):
            try:
                color = (
                    GREEN
                    if float(value) == 0
                    else ORANGE
                )
            except (TypeError, ValueError):
                color = GRAY
        elif "column" in lower:
            color = BLUE
        if isinstance(value, int):
            value = f"{value:,}"
        items.append(
            (label, value, "", color)
        )
    kpi_cards(items, columns=3)
def model_status(out):
    if out is None:
        return "Models not run", "#E2E8F0", NAVY
    scored = out["summary"]["scored_rows"]
    forecast = not out["forecast"].empty
    if not scored and not forecast:
        return "Insufficient data", "#FEF3C7", "#92400E"
    if not scored or not forecast:
        return "Partial results", "#FEF3C7", "#92400E"
    return "Models ready", "#DCFCE7", "#166534"
def status_badge(target, out):
    label, bg, fg = model_status(out)
    target.markdown(f'<span class="eq-ready" style="background:{bg};color:{fg}">{label}</span>', unsafe_allow_html=True)
def display_metrics(metrics):
    metrics = metrics.copy()
    metrics["model"] = metrics["model"].replace({"forest_depth_8_leaf_3": "Random Forest", "persistence": "Persistence Baseline", "daily_seasonal": "Daily Seasonal Baseline"})
    return metrics.rename(columns={"model":"Model", "n":"Test samples", "mae_wh":"MAE (Wh)", "rmse_wh":"RMSE (Wh)"}).round(2)
def model_controls(label="Run models"):
    left, right = st.columns([3, 1])
    if st.session_state.get("output") is not None:
        status_badge(left, st.session_state.get("output"))
        button_label = "Run again"
    else:
        left.info(
            "Models have not been run for this dataset."
        )
        button_label = label
    if right.button(
        button_label,
        type="primary",
        key=f"run_{page}"
    ):
        if run_models():
            st.rerun()
def energy_chart(data, freq="h", bar=False):
    series = (
        data.set_index("date")
        .Appliances
        .resample(freq)
        .sum(min_count=1)
        .div(1000)
        .rename("Energy (kWh)")
        .reset_index()
    )
    base = alt.Chart(series).encode(
        x=alt.X(
            "date:T",
            title="Date"
        ),
        y=alt.Y(
            "Energy (kWh):Q",
            title="Energy (kWh)"
        ),
        tooltip=[
            alt.Tooltip(
                "date:T",
                title="Time" if freq == "h" else "Date",
                format=(
                    "%d %b %Y %H:%M"
                    if freq == "h"
                    else "%d %b %Y"
                )
            ),
            alt.Tooltip(
                "Energy (kWh):Q",
                format=".3f"
            )
        ]
    )
    if bar:
        plot = base.mark_bar(color=TEAL, size=max(2, min(40, 650 / max(len(series), 1))))
    else:
        plot = (
            base.mark_area(
                color=TEAL,
                opacity=0.15
            )
            +
            base.mark_line(
                color=TEAL,
                strokeWidth=2.5
            )
        )
    with alt.data_transformers.enable(
        "default",
        max_rows=None
    ):
        st.altair_chart(
            plot.properties(height=300).interactive(),
            use_container_width=True
        )
def simple_chart(data, x, y, bar=False):
    base = alt.Chart(data)
    mark = (
        base.mark_bar(color=TEAL)
        if bar
        else base.mark_line(
            color=TEAL,
            strokeWidth=2.5
        )
    )
    with alt.data_transformers.enable(
        "default",
        max_rows=None
    ):
        st.altair_chart(
            mark.encode(
                x=x,
                y=y,
                tooltip=[x, y]
            ).properties(
                height=300
            ).interactive(),
            use_container_width=True
        )
def anomaly_table(data):
    columns = {
        "target_timestamp": "Time",
        "actual_wh": "Actual (Wh)",
        "predicted_wh": "Predicted (Wh)",
        "residual_wh": "Residual (Wh)",
        "anomaly_score": "Anomaly score"
    }
    available = [
        c for c in columns
        if c in data.columns
    ]
    view = (
        data[available]
        .rename(columns=columns)
        .round(2)
    )
    st.dataframe(
        view,
        hide_index=True,
        use_container_width=True
    )
def csv_bytes(data):
    content = export_data(data)
    if isinstance(content, str):
        return content.encode("utf-8")
    if isinstance(content, BytesIO):
        return content.getvalue()
    return content
# ==========================================================
# PDF REPORT GENERATION
# ==========================================================
def generate_pdf_report(df, out, filename, processing):
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=42,
        bottomMargin=42,
        title="EnergyIQ - Energy Analytics Report",
        author="EnergyIQ"
    )
    styles = getSampleStyleSheet()
    navy = colors.HexColor(NAVY)
    teal = colors.HexColor(TEAL)
    gray = colors.HexColor(GRAY)
    light = colors.HexColor("#F4F7FB")
    styles.add(
        ParagraphStyle(
            name="EnergyTitle",
            fontName="Helvetica-Bold",
            fontSize=28,
            leading=34,
            textColor=navy,
            alignment=TA_CENTER,
            spaceAfter=12
        )
    )
    styles.add(
        ParagraphStyle(
            name="EnergySubtitle",
            fontName="Helvetica",
            fontSize=12,
            leading=17,
            textColor=gray,
            alignment=TA_CENTER,
            spaceAfter=16
        )
    )
    styles.add(
        ParagraphStyle(
            name="EnergyHeading",
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=21,
            textColor=teal,
            spaceBefore=14,
            spaceAfter=10,
            keepWithNext=True
        )
    )
    styles.add(
        ParagraphStyle(
            name="EnergyBody",
            fontName="Helvetica",
            fontSize=10,
            leading=15,
            textColor=navy,
            spaceAfter=8
        )
    )
    styles.add(
        ParagraphStyle(
            name="EnergyCell",
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            textColor=navy
        )
    )
    story = []
    # ------------------------------------------------------
    # PDF HELPERS
    # ------------------------------------------------------
    def heading(text):
        story.append(
            Paragraph(
                xml_escape(str(text)),
                styles["EnergyHeading"]
            )
        )
    def body(text):
        story.append(
            Paragraph(
                xml_escape(str(text)),
                styles["EnergyBody"]
            )
        )
    def add_table(rows, widths):
        formatted = []
        for index, row in enumerate(rows):
            if index == 0:
                formatted.append([
                    Paragraph(
                        '<font color="#FFFFFF"><b>'
                        + xml_escape(str(value))
                        + '</b></font>',
                        styles["EnergyCell"]
                    )
                    for value in row
                ])
            else:
                formatted.append([
                    Paragraph(
                        xml_escape(str(value)),
                        styles["EnergyCell"]
                    )
                    for value in row
                ])
        table = Table(
            formatted,
            colWidths=widths,
            repeatRows=1,
            hAlign="LEFT"
        )
        table.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    navy
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, light]
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.4,
                    colors.HexColor("#DCE6EF")
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE"
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    8
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    8
                )
            ])
        )
        story.append(table)
        story.append(Spacer(1, 12))
    def add_chart(fig):
        image_buffer = BytesIO()
        try:
            fig.savefig(
                image_buffer,
                format="png",
                dpi=160,
                bbox_inches="tight",
                facecolor="white"
            )
        finally:
            plt.close(fig)
        image_buffer.seek(0)
        image = Image(image_buffer)
        scale = min(
            500 / image.imageWidth,
            240 / image.imageHeight
        )
        image.drawWidth = image.imageWidth * scale
        image.drawHeight = image.imageHeight * scale
        story.append(image)
        story.append(Spacer(1, 12))
    def style_plot(ax, title, xlabel, ylabel):
        ax.set_title(
            title,
            color=NAVY,
            fontweight="bold"
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
    # ------------------------------------------------------
    # REPORT HEADER
    # ------------------------------------------------------
    story.append(
        Paragraph(
            "EnergyIQ",
            styles["EnergyTitle"]
        )
    )
    story.append(
        Paragraph(
            "Smart Energy Consumption Prediction "
            "and Anomaly Detection",
            styles["EnergySubtitle"]
        )
    )
    story.append(
        Paragraph(
            "ARTI303 - Programming for Artificial Intelligence",
            styles["EnergySubtitle"]
        )
    )
    body(f"Dataset: {filename}")
    body(
        f"Generated: "
        f"{pd.Timestamp.now():%d %B %Y, %H:%M}"
    )
    body(
        f"Data period: "
        f"{df.date.min():%d %b %Y} - "
        f"{df.date.max():%d %b %Y}"
    )
    summary = an.data_summary(df)
    forecast = (
        out["forecast"]
        if out is not None
        else pd.DataFrame()
    )
    next_prediction = (
        f"{forecast.iloc[0].predicted_wh:,.1f} Wh"
        if not forecast.empty
        else "Not available"
    )
    anomaly_count = (
        f"{out['summary']['candidate_anomalies']:,}"
        if out is not None
        else "Models not run"
    )
    # ------------------------------------------------------
    # SECTION 1 - ENERGY SUMMARY
    # ------------------------------------------------------
    heading("1. Energy Consumption Summary")
    add_table([
        ["Metric", "Value"],
        ["Processed readings", f"{len(df):,}"],
        [
            "Total appliance energy",
            f"{summary['total_kwh']:,.1f} kWh"
        ],
        [
            "Average reading",
            f"{summary['mean_wh']:,.1f} Wh"
        ],
        [
            "Peak reading",
            f"{summary['max_wh']:,.1f} Wh"
        ],
        [
            "Minimum reading",
            f"{df.Appliances.min():,.1f} Wh"
        ],
        ["Next predicted reading", next_prediction],
        ["Candidate anomalies", anomaly_count]
    ], [280, 225])
    # ------------------------------------------------------
    # SECTION 2 - DATA PROCESSING
    # ------------------------------------------------------
    heading("2. Data Quality and Processing")
    processing_rows = [
        ["Processing metric", "Value"]
    ]
    for key, value in processing.items():
        processing_rows.append([
            key.replace("_", " ").capitalize(),
            str(value)
        ])
    add_table(
        processing_rows,
        [340, 165]
    )
    # ------------------------------------------------------
    # SECTION 3 - ENERGY ANALYSIS
    # ------------------------------------------------------
    story.append(PageBreak())
    heading("3. Energy Consumption Analysis")
    duration = df.date.max() - df.date.min()
    frequency = (
        "h"
        if duration <= pd.Timedelta(days=7)
        else "D"
    )
    trend = (
        df.set_index("date")
        .Appliances
        .resample(frequency)
        .sum(min_count=1)
        .div(1000)
    )
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(
        trend.index,
        trend.values,
        color=TEAL,
        linewidth=1.8
    )
    ax.fill_between(
        trend.index,
        trend.values,
        color=TEAL,
        alpha=0.12
    )
    style_plot(
        ax,
        "Energy Consumption Trend",
        "Date",
        "Energy (kWh)"
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    add_chart(fig)
    body(
        "Hourly energy totals."
        if frequency == "h"
        else "Daily energy totals."
    )
    hourly = (
        df.groupby(df.date.dt.hour)
        .Appliances
        .mean()
    )
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(
        hourly.index,
        hourly.values,
        color=BLUE
    )
    style_plot(
        ax,
        "Average Hourly Energy Consumption",
        "Hour of day",
        "Average energy (Wh)"
    )
    ax.set_xticks(range(24))
    fig.tight_layout()
    add_chart(fig)
    # ------------------------------------------------------
    # SECTION 4 - PREDICTION
    # ------------------------------------------------------
    story.append(PageBreak())
    heading("4. Energy Prediction")
    if out is not None:
        if not forecast.empty:
            f = forecast.iloc[0]
            add_table([
                ["Forecast metric", "Value"],
                [
                    "Target timestamp",
                    str(f.target_timestamp)
                ],
                [
                    "Predicted energy",
                    f"{f.predicted_wh:,.1f} Wh"
                ],
                [
                    "Forecast horizon",
                    "Next 10-minute interval"
                ]
            ], [280, 225])
        else:
            body(
                out.get("forecast_error")
                or "Forecast unavailable."
            )
            st.caption(f"Available readings: {len(df):,}. At least 144 consecutive ten-minute readings are required.")
        results = out["results"]
        scored = results[
            results.predicted_wh.notna()
            & results.actual_wh.notna()
        ].sort_values(
            "target_timestamp"
        ).tail(288)
        if not scored.empty:
            fig, ax = plt.subplots(figsize=(9, 3.8))
            ax.plot(
                scored.target_timestamp,
                scored.actual_wh,
                label="Actual",
                color=TEAL,
                linewidth=1.5
            )
            ax.plot(
                scored.target_timestamp,
                scored.predicted_wh,
                label="Predicted",
                color=ORANGE,
                linewidth=1.5
            )
            style_plot(
                ax,
                "Actual vs Predicted Energy",
                "Time",
                "Energy (Wh)"
            )
            ax.legend()
            fig.autofmt_xdate()
            fig.tight_layout()
            add_chart(fig)
            body(
                "Chart displays up to 288 recent scored readings."
            )
        else:
            body("No scored historical readings are available.")
        metrics_path = (
            ROOT / "report/results/test_metrics.csv"
        )
        if metrics_path.exists():
            try:
                metrics = display_metrics(pd.read_csv(metrics_path))
                heading("Recorded Model Evaluation")
                body(
                    "Original held-out test period: 7-27 May 2016. "
                    "These metrics do not evaluate the currently "
                    "uploaded dataset."
                )
                if len(metrics.columns) > 0:
                    metrics_rows = [
                        list(metrics.columns)
                    ]
                    metrics_rows.extend(
                        metrics.round(2)
                        .fillna("")
                        .astype(str)
                        .values.tolist()
                    )
                    add_table(
                        metrics_rows,
                        [505 / len(metrics.columns)]
                        * len(metrics.columns)
                    )
            except Exception as exc:
                body(
                    f"Recorded evaluation unavailable: {exc}"
                )
        else:
            body("Recorded evaluation file not found.")
    else:
        body(
            "Prediction models have not been run "
            "for the active dataset."
        )
    # ------------------------------------------------------
    # SECTION 5 - ANOMALY DETECTION
    # ------------------------------------------------------
    story.append(PageBreak())
    heading("5. Anomaly Detection")
    if out is not None:
        s = out["summary"]
        results = out["results"].sort_values(
            "target_timestamp"
        )
        flagged = results[
            results.is_anomaly.fillna(False)
        ]
        alert_rate = (
            f"{s['alert_rate']:.2%}"
            if s["alert_rate"] is not None
            else "Not available"
        )
        add_table([
            ["Anomaly metric", "Value"],
            [
                "Total readings",
                f"{s['processed_rows']:,}"
            ],
            [
                "Normal scored readings",
                f"{s['scored_rows'] - s['candidate_anomalies']:,}"
            ],
            [
                "Candidate anomalies",
                f"{s['candidate_anomalies']:,}"
            ],
            [
                "Unscored readings",
                f"{s['excluded_rows']:,}"
            ],
            [
                "Alert rate among scored",
                alert_rate
            ],
            [
                "Calibrated threshold",
                f"{s['threshold_wh']:.2f} Wh"
            ]
        ], [300, 205])
        recent = results.tail(1008)
        points = recent[
            recent.is_anomaly.fillna(False)
        ]
        if not recent.empty:
            fig, ax = plt.subplots(figsize=(9, 3.8))
            ax.plot(
                recent.target_timestamp,
                recent.actual_wh,
                color=TEAL,
                linewidth=1.2,
                label="Observed energy"
            )
            ax.scatter(
                points.target_timestamp,
                points.actual_wh,
                color=RED,
                s=25,
                label="Candidate anomalies",
                zorder=3
            )
            style_plot(
                ax,
                "Candidate Anomaly Visualization",
                "Time",
                "Energy (Wh)"
            )
            ax.legend()
            fig.autofmt_xdate()
            fig.tight_layout()
            add_chart(fig)
            body(
                "Chart displays up to 1,008 recent readings."
            )
        heading("Recent Candidate Anomalies")
        if not flagged.empty:
            rows = [[
                "Timestamp",
                "Actual (Wh)",
                "Predicted (Wh)",
                "Residual (Wh)"
            ]]
            recent_flags = flagged.sort_values(
                "target_timestamp",
                ascending=False
            ).head(15)
            for _, row in recent_flags.iterrows():
                rows.append([
                    str(row.target_timestamp),
                    f"{row.actual_wh:.1f}",
                    f"{row.predicted_wh:.1f}",
                    f"{row.residual_wh:.1f}"
                ])
            add_table(
                rows,
                [165, 105, 120, 115]
            )
            body(
                f"Showing up to 15 recent alerts "
                f"out of {len(flagged):,} total alerts. "
                "Download CSV for all records."
            )
        else:
            body("No candidate anomalies detected.")
    else:
        body(
            "Anomaly detection has not been run "
            "for the active dataset."
        )
    # ------------------------------------------------------
    # SECTION 6 - LIMITATIONS
    # ------------------------------------------------------
    heading("6. Interpretation and Limitations")
    limitations = [
        "Candidate anomaly alerts are not confirmed faults.",
        "The reference dataset contains no confirmed anomaly labels.",
        "Forecasting requires 24 hours of complete ten-minute history.",
        "Unscored readings must not be interpreted as normal readings.",
        "Historical predictions and held-out evaluation metrics "
        "serve different purposes.",
        "The PDF summarizes the complete active dataset. "
        "CSV reports provide the complete exported records."
    ]
    for item in limitations:
        body("- " + item)
    # ------------------------------------------------------
    # PAGE FOOTER
    # ------------------------------------------------------
    def footer(canvas, doc):
        canvas.saveState()
        width, height = A4
        canvas.setStrokeColor(teal)
        canvas.line(
            36,
            32,
            width - 36,
            32
        )
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(gray)
        canvas.drawString(
            36,
            20,
            "EnergyIQ | ARTI303 University Project"
        )
        canvas.drawRightString(
            width - 36,
            20,
            f"Page {doc.page}"
        )
        canvas.restoreState()
    document.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer
    )
    buffer.seek(0)
    return buffer.getvalue()
# ==========================================================
# INITIAL DATASET
# ==========================================================
if "processed" not in st.session_state:
    try:
        path = ROOT / "data/examples/sample_history.csv"
        activate(
            path.read_bytes(),
            path.name
        )
        run_models()
    except Exception as exc:
        st.error(f"Sample unavailable: {exc}")
# ==========================================================
# PAGE HEADER
# ==========================================================
st.caption(f"Energy management / {page}")
st.title(page)
st.caption(
    "Appliance energy · Wh per ten-minute reading · "
    "Candidate alerts are not confirmed faults."
)
# ==========================================================
# 02 - UPLOAD DATASET
# ==========================================================
if page == "Upload Dataset":
    banner(
        "Connect your energy data",
        "Import, validate and prepare electricity consumption "
        "data for analysis, forecasting and anomaly detection."
    )
    with st.container(border=True):
        st.subheader("Import Dataset")
        upload_tab, builtin_tab = st.tabs([
            "Upload CSV",
            "Built-in Datasets"
        ])
        # --------------------------------------------------
        # UPLOAD CSV
        # --------------------------------------------------
        with upload_tab:
            uploaded = st.file_uploader(
                "Choose your energy dataset",
                type=["csv"],
                key="energy_dataset_upload",
                help=(
                    "The CSV must contain the "
                    "29 required reference columns."
                )
            )
            st.caption(
                "Supported format: CSV · "
                "29 required columns · "
                "10-minute readings"
            )
            if uploaded is not None:
                try:
                    blob = uploaded.getvalue()
                    raw = load_data(
                        BytesIO(blob)
                    )
                    kpi_cards([
                        (
                            "Rows",
                            f"{len(raw):,}",
                            "Original readings",
                            TEAL
                        ),
                        (
                            "Columns",
                            len(raw.columns),
                            "Original features",
                            BLUE
                        ),
                        (
                            "Missing values",
                            int(raw.isna().sum().sum()),
                            "Before processing",
                            ORANGE
                        ),
                        (
                            "Duplicate rows",
                            int(raw.duplicated().sum()),
                            "Exact duplicates",
                            ORANGE
                        ),
                        (
                            "File size",
                            f"{uploaded.size / 1024:,.1f} KB",
                            "Uploaded CSV",
                            BLUE
                        )
                    ])
                    validate_data(raw)
                    st.success(
                        "Schema validation passed. "
                        "All required columns are present."
                    )
                    with st.expander(
                        "Preview uploaded data",
                        expanded=False
                    ):
                        st.dataframe(
                            raw.head(15),
                            hide_index=True,
                            use_container_width=True
                        )
                    if st.button(
                        "Process and clean data",
                        type="primary",
                        use_container_width=True
                    ):
                        with st.spinner(
                            "Validating and processing dataset..."
                        ):
                            activate(
                                blob,
                                uploaded.name
                            )
                        st.success(
                            "Dataset processed and activated successfully."
                        )
                except Exception as exc:
                    st.error(
                        f"Dataset validation or processing failed: {exc}"
                    )
                    st.info(
                        "The previously active dataset has not been replaced."
                    )
        # --------------------------------------------------
        # BUILT-IN DATASETS
        # --------------------------------------------------
        with builtin_tab:
            a, b = st.columns(2)
            with a:
                with st.container(border=True):
                    st.markdown("#### Sample Dataset")
                    st.caption(
                        "Small dataset for quick testing and demonstrations."
                    )
                    st.write("**432 readings**")
                    st.write("**29 original columns**")
                    st.write("**3 days of historical data**")
                    sample = st.button(
                        "Load sample dataset",
                        type="primary",
                        use_container_width=True
                    )
            with b:
                with st.container(border=True):
                    st.markdown("#### Full Reference Dataset")
                    st.caption(
                        "Complete historical dataset for comprehensive analysis."
                    )
                    st.write("**19,735 readings**")
                    st.write("**29 original columns**")
                    st.write("**January - May 2016**")
                    full = st.button(
                        "Load full reference dataset",
                        use_container_width=True
                    )
            if sample or full:
                try:
                    path = ROOT / (
                        "data/examples/sample_history.csv"
                        if sample
                        else "data/energydata_complete.csv"
                    )
                    with st.spinner(
                        "Loading and processing dataset..."
                    ):
                        activate(
                            path.read_bytes(),
                            path.name
                        )
                    st.success(
                        f"{path.name} activated successfully."
                    )
                except Exception as exc:
                    st.error(
                        f"Unable to load dataset: {exc}"
                    )
    # ------------------------------------------------------
    # ACTIVE DATASET
    # ------------------------------------------------------
    if "processed" not in st.session_state:
        st.info("Import a dataset to continue.")
        st.stop()
    active_df = st.session_state.processed
    info = st.session_state.processing
    filename = escape(
        st.session_state.filename
    )
    date_range = (
        f"{active_df.date.min():%d %b %Y} - "
        f"{active_df.date.max():%d %b %Y}"
    )
    st.markdown(
        f"""
        <div class="eq-active">
            <div class="small-label">
                ACTIVE DATASET
            </div>
            <div class="filename">
                {filename}
            </div>
            <div class="details">
                {len(active_df):,} processed readings
                · {date_range}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    # ------------------------------------------------------
    # DATA QUALITY
    # ------------------------------------------------------
    with st.container(border=True):
        st.subheader("Data Quality & Processing")
        st.caption(
            "Review the results of the automatic cleaning process."
        )
        processing_summary(info)
        missing_required = info.get(
            "remaining_missing_required_values"
        )
        gaps = info.get(
            "non_10_minute_intervals"
        )
        if missing_required is not None:
            if missing_required == 0:
                st.success(
                    "No missing required values after processing."
                )
            else:
                st.warning(
                    "Missing required values remain."
                )
        if gaps is not None:
            if gaps > 0:
                st.warning(
                    f"{gaps} irregular time intervals detected. "
                    "Some model results may be unavailable."
                )
            else:
                st.success(
                    "Time intervals are consistent."
                )
        original_rows = info.get("original_rows")
        if original_rows is None:
            try:
                original_rows = len(
                    load_data(
                        BytesIO(st.session_state.blob)
                    )
                )
            except Exception:
                original_rows = None
        if original_rows and original_rows > 0:
            retention = len(active_df) / original_rows
            st.markdown("#### Data retention")
            st.progress(
                min(max(retention, 0.0), 1.0)
            )
            st.caption(
                f"{retention:.1%} of original readings "
                "retained after processing."
            )
        with st.expander("View processing details"):
            st.json(info)
    # ------------------------------------------------------
    # DATASET PREVIEW
    # ------------------------------------------------------
    with st.container(border=True):
        st.subheader("Dataset Preview")
        a, b = st.columns([2, 1])
        preview_type = a.radio(
            "Dataset version",
            [
                "Processed Data",
                "Original Data"
            ],
            horizontal=True
        )
        preview_rows = b.selectbox(
            "Rows to display",
            [10, 25, 50, 100]
        )
        try:
            if preview_type == "Original Data":
                preview_df = load_data(
                    BytesIO(st.session_state.blob)
                )
            else:
                preview_df = active_df
            dataset_key = st.session_state.get(
                "dataset_id",
                hashlib.sha256(
                    st.session_state.blob
                ).hexdigest()
            )
            preview_key = f"preview_{dataset_key}_{preview_type}"
            a, b = st.columns(2)
            if a.button("Select all columns", key=f"all_{preview_key}"):
                st.session_state[preview_key] = list(preview_df.columns)
            if b.button("Reset columns", key=f"reset_{preview_key}"):
                st.session_state[preview_key] = list(preview_df.columns[:6])
            selected_columns = st.multiselect(
                "Select columns to display",
                options=list(preview_df.columns),
                default=list(preview_df.columns[:6]),
                key=f"preview_{dataset_key}_{preview_type}"
            )
            if selected_columns:
                st.dataframe(
                    preview_df[selected_columns].head(preview_rows),
                    hide_index=True,
                    use_container_width=True
                )
                st.caption(
                    f"Showing {min(preview_rows, len(preview_df)):,} "
                    f"of {len(preview_df):,} rows · "
                    f"{len(selected_columns)} selected columns"
                )
            else:
                st.warning(
                    "Select at least one column to preview."
                )
        except Exception as exc:
            st.error(
                f"Unable to display preview: {exc}"
            )
        st.download_button(
            "Download processed dataset",
            csv_bytes(active_df),
            "processed_dataset.csv",
            "text/csv",
            use_container_width=True
        )
    # ------------------------------------------------------
    # MODEL READINESS
    # ------------------------------------------------------
    with st.container(border=True):
        st.subheader("Model Readiness")
        model_controls("Run models")
        st.caption(
            "Changing the active dataset clears previous model "
            "results and PDF reports."
        )
    st.stop()
# ==========================================================
# ACTIVE DATASET
# ==========================================================
if "processed" not in st.session_state:
    st.info(
        "Load a dataset from Upload Dataset first."
    )
    st.stop()
df = st.session_state.processed
out = st.session_state.get("output")
dataset_id = st.session_state.get(
    "dataset_id",
    hashlib.sha256(
        st.session_state.blob
    ).hexdigest()
)
summary = an.data_summary(df)
st.caption(
    "Active dataset: " +
    st.session_state.filename
)
# ==========================================================
# 01 - OVERVIEW DASHBOARD
# ==========================================================
if page == "Overview Dashboard":
    forecast = (
        out["forecast"]
        if out
        else pd.DataFrame()
    )
    left, right = st.columns([3, 1])
    left.markdown(
        f"**{len(df):,} readings** · "
        f"{df.date.min():%d %b %Y} - "
        f"{df.date.max():%d %b %Y}"
    )
    if out:
        status_badge(right, out)
    elif right.button(
        "Run models",
        type="primary"
    ):
        if run_models():
            st.rerun()
    kpi_cards([
        (
            "Total appliance energy",
            f"{summary['total_kwh']:,.1f} kWh",
            "Entire active dataset",
            TEAL
        ),
        (
            "Average reading",
            f"{summary['mean_wh']:,.1f} Wh",
            "Per ten-minute reading",
            BLUE
        ),
        (
            "Peak reading",
            f"{summary['max_wh']:,.1f} Wh",
            "Maximum observed reading",
            ORANGE
        ),
        (
            "Next predicted reading",
            f"{forecast.iloc[0].predicted_wh:.1f} Wh"
            if not forecast.empty else "—",
            "Next ten-minute interval",
            BLUE
        ),
        (
            "Candidate anomalies",
            f"{out['summary']['candidate_anomalies']:,}"
            if out else "—",
            "Potential alerts, not confirmed faults",
            RED
        )
    ])
    with st.container(border=True):
        st.subheader("Energy consumption trend")
        days = st.radio(
            "Time window",
            [1, 7, 30],
            index=1,
            horizontal=True,
            format_func=lambda n: (
                f"{n} day" +
                ("s" if n != 1 else "")
            )
        )
        subset = df[
            df.date >
            df.date.max() - pd.Timedelta(days=days)
        ]
        freq = (
            "h"
            if subset.date.max() - subset.date.min()
            < pd.Timedelta(days=7)
            else "D"
        )
        st.caption(
            "Hourly totals"
            if freq == "h"
            else "Daily totals"
        )
        energy_chart(
            subset,
            freq
        )
    with st.container(border=True):
        st.subheader("Recent candidate anomalies")
        if out:
            results = out["results"]
            flagged = (
                results[
                    results.is_anomaly.fillna(False)
                ]
                .sort_values(
                    "target_timestamp",
                    ascending=False
                )
                .head(10)
            )
            if flagged.empty:
                st.info(
                    "No candidate anomalies detected."
                )
            else:
                anomaly_table(
                    flagged.drop(
                        columns=["anomaly_score"],
                        errors="ignore"
                    )
                )
        else:
            st.info(
                "Run models to display candidate alerts."
            )
# ==========================================================
# 03 - DATA ANALYSIS
# ==========================================================
elif page == "Data Analysis":
    banner(
        "Explore energy consumption",
        "Analyze consumption patterns, descriptive statistics, "
        "peak periods and relationships between variables."
    )
    with st.container(border=True):
        st.subheader("Analysis filters")
        left, right = st.columns([2, 1])
        dates = left.date_input(
            "Date range",
            (
                df.date.min().date(),
                df.date.max().date()
            ),
            min_value=df.date.min().date(),
            max_value=df.date.max().date(),
            key=f"analysis_dates_{dataset_id}"
        )
        period = right.selectbox(
            "Aggregation",
            [
                "Hourly",
                "Daily",
                "Weekly",
                "Monthly"
            ],
            index=1
        )
        if len(dates) != 2:
            st.info(
                "Select both start and end dates."
            )
            st.stop()
        filtered = df[
            df.date.dt.date.between(*dates)
        ]
        if filtered.empty:
            st.warning(
                "No readings in this date range."
            )
            st.stop()
        style = st.radio(
            "Chart type",
            ["Line", "Bar"],
            horizontal=True
        )
        freq = {
            "Hourly": "h",
            "Daily": "D",
            "Weekly": "W",
            "Monthly": "MS"
        }[period]
    s = an.data_summary(filtered)
    kpi_cards([
        (
            "Filtered energy",
            f"{s['total_kwh']:,.1f} kWh",
            "Selected date range",
            TEAL
        ),
        (
            "Average reading",
            f"{s['mean_wh']:,.1f} Wh",
            "Selected readings",
            BLUE
        ),
        (
            "Peak reading",
            f"{s['max_wh']:,.1f} Wh",
            "Maximum observed reading",
            ORANGE
        ),
        (
            "Minimum reading",
            f"{filtered.Appliances.min():,.1f} Wh",
            "Minimum observed reading",
            GREEN
        ),
        (
            "Readings",
            f"{len(filtered):,}",
            "Selected records",
            BLUE
        )
    ])
    with st.container(border=True):
        st.subheader("Energy consumption over time")
        energy_chart(
            filtered,
            freq,
            bar=(style == "Bar")
        )
    tab1, tab2, tab3, tab4 = st.tabs([
        "Consumption patterns",
        "Statistics",
        "Peak periods",
        "Advanced analysis"
    ])
    # ------------------------------------------------------
    # CONSUMPTION PATTERNS
    # ------------------------------------------------------
    with tab1:
        st.subheader("Typical hourly profile")
        hourly = (
            an.hourly_profile(filtered)
            .reset_index()
        )
        simple_chart(
            hourly,
            "hour:O",
            "mean:Q",
            True
        )
        st.caption(
            "Average appliance energy by hour of day."
        )
        st.subheader("Daily consumption")
        energy_chart(
            filtered,
            "D",
            bar=True
        )
    # ------------------------------------------------------
    # STATISTICS
    # ------------------------------------------------------
    with tab2:
        st.subheader("Descriptive statistics")
        st.dataframe(
            an.descriptive_stats(filtered),
            use_container_width=True
        )
        st.subheader("Appliance energy distribution")
        histogram = alt.Chart(
            filtered[["Appliances"]]
        ).mark_bar(
            color=TEAL
        ).encode(
            x=alt.X(
                "Appliances:Q",
                bin=alt.Bin(maxbins=40),
                title="Appliance energy (Wh)"
            ),
            y=alt.Y(
                "count():Q",
                title="Number of readings"
            ),
            tooltip=["count():Q"]
        ).properties(height=300)
        with alt.data_transformers.enable(
            "default",
            max_rows=None
        ):
            st.altair_chart(
                histogram,
                use_container_width=True
            )
    # ------------------------------------------------------
    # PEAK PERIODS
    # ------------------------------------------------------
    with tab3:
        st.subheader("Peak consumption periods")
        try:
            peaks = an.peak_periods(filtered)
            top_hour = peaks.get("top_hour")
            hour_label = (
                f"{int(top_hour):02d}:00"
                if pd.notna(top_hour)
                else "—"
            )
            kpi_cards([
                (
                    "Peak threshold",
                    f"{peaks['threshold']:.1f} Wh",
                    "Analysis threshold",
                    ORANGE
                ),
                (
                    "Most frequent peak hour",
                    hour_label,
                    "Hour of day",
                    RED
                ),
                (
                    "Maximum reading",
                    f"{s['max_wh']:,.1f} Wh",
                    "Selected period",
                    BLUE
                )
            ], columns=3)
            st.dataframe(
                peaks["top_readings"],
                hide_index=True,
                use_container_width=True
            )
        except Exception as exc:
            st.warning(
                f"Peak analysis unavailable: {exc}"
            )
    # ------------------------------------------------------
    # ADVANCED ANALYSIS
    # ------------------------------------------------------
    with tab4:
        st.subheader("Advanced visual analysis")
        plots = {
            "Distribution": viz.plot_distribution,
            "Daily profile": viz.plot_daily,
            "Monthly profile": viz.plot_monthly,
            "Weekday vs weekend": viz.plot_weekday_weekend,
            "Heatmap": viz.plot_heatmap,
            "Correlations": viz.plot_correlations
        }
        selection = st.selectbox(
            "Select visualization",
            list(plots)
        )
        fig = None
        try:
            fig = plots[selection](filtered)
            st.pyplot(fig)
        except Exception as exc:
            st.warning(
                f"Visualization unavailable: {exc}"
            )
        finally:
            if fig is not None:
                plt.close(fig)
    st.download_button(
        "Download filtered dataset",
        csv_bytes(filtered),
        "filtered_energy_data.csv",
        "text/csv"
    )
# ==========================================================
# 04 - ENERGY PREDICTION
# ==========================================================
elif page == "Energy Prediction":
    banner(
        "Forecast future energy consumption",
        "Use the saved prediction model to estimate "
        "the next ten-minute appliance energy reading."
    )
    model_controls("Run forecast")
    out = st.session_state.get("output")
    if not out:
        st.stop()
    r = out["results"]
    scored = r[
        r.predicted_wh.notna()
        & r.actual_wh.notna()
    ].sort_values("target_timestamp")
    forecast = out["forecast"]
    with st.container(border=True):
        st.subheader("Next ten-minute forecast")
        if forecast.empty:
            st.warning(
                out.get("forecast_error")
                or "Forecast unavailable."
            )
            st.caption(f"Available readings: {len(df):,}. At least 144 consecutive ten-minute readings are required.")
        else:
            f = forecast.iloc[0]
            timestamp = pd.Timestamp(
                f.target_timestamp
            )
            kpi_cards([
                (
                    "Predicted energy",
                    f"{f.predicted_wh:,.1f} Wh",
                    "Next ten-minute reading",
                    BLUE
                ),
                (
                    "Forecast date",
                    timestamp.strftime("%d %b %Y"),
                    "Target date",
                    TEAL
                ),
                (
                    "Forecast time",
                    timestamp.strftime("%H:%M"),
                    "Target time",
                    GREEN
                )
            ], columns=3)
        st.caption(
            "Requires 24 hours of complete ten-minute history. "
            "No future anomaly label is available before observation."
        )
    tab1, tab2, tab3 = st.tabs([
        "Forecast comparison",
        "Model evaluation",
        "Prediction records"
    ])
    # ------------------------------------------------------
    # FORECAST COMPARISON
    # ------------------------------------------------------
    with tab1:
        st.subheader("Actual vs predicted readings")
        if scored.empty:
            st.info(
                "No scored readings available."
            )
        else:
            days = st.radio(
                "Comparison window",
                [1, 2, 7],
                index=1,
                horizontal=True,
                format_func=lambda n: (
                    f"{n} day" +
                    ("s" if n != 1 else "")
                )
            )
            end = scored.target_timestamp.max()
            recent = scored[
                scored.target_timestamp >
                end - pd.Timedelta(days=days)
            ]
            comparison = recent[[
                "target_timestamp",
                "actual_wh",
                "predicted_wh"
            ]].melt(
                id_vars="target_timestamp",
                var_name="Series",
                value_name="Energy (Wh)"
            )
            comparison["Series"] = (
                comparison["Series"].map({
                    "actual_wh": "Actual",
                    "predicted_wh": "Predicted"
                })
            )
            plot = alt.Chart(comparison).mark_line(
                strokeWidth=2
            ).encode(
                x=alt.X(
                    "target_timestamp:T",
                    title="Time"
                ),
                y=alt.Y(
                    "Energy (Wh):Q",
                    title="Energy (Wh)"
                ),
                color=alt.Color(
                    "Series:N",
                    scale=alt.Scale(
                        domain=["Actual", "Predicted"],
                        range=[TEAL, ORANGE]
                    )
                ),
                tooltip=[
                    alt.Tooltip(
                        "target_timestamp:T",
                        title="Time",
                        format="%d %b %Y %H:%M"
                    ),
                    "Series:N",
                    alt.Tooltip(
                        "Energy (Wh):Q",
                        format=".1f"
                    )
                ]
            ).properties(
                height=350
            ).interactive()
            with alt.data_transformers.enable(
                "default",
                max_rows=None
            ):
                st.altair_chart(
                    plot,
                    use_container_width=True
                )
            st.caption(
                "Historical predictions are compared "
                "with observed appliance energy."
            )
    # ------------------------------------------------------
    # MODEL EVALUATION
    # ------------------------------------------------------
    with tab2:
        st.subheader("Recorded held-out evaluation")
        st.caption("MAE: mean absolute error. RMSE: root mean squared error. Lower values are better on the same test set.")
        st.info(
            "Original test period: 7-27 May 2016. "
            "These metrics evaluate the original test set, "
            "not the currently uploaded dataset."
        )
        metrics_path = (
            ROOT / "report/results/test_metrics.csv"
        )
        if metrics_path.exists():
            try:
                metrics = display_metrics(pd.read_csv(metrics_path))
                st.dataframe(
                    metrics,
                    hide_index=True,
                    use_container_width=True
                )
            except Exception as exc:
                st.warning(
                    f"Evaluation unavailable: {exc}"
                )
        else:
            st.warning(
                "Recorded evaluation file not found."
            )
    # ------------------------------------------------------
    # PREDICTION RECORDS
    # ------------------------------------------------------
    with tab3:
        st.subheader("Historical prediction records")
        if scored.empty:
            st.info("No eligible historical predictions are available.")
        st.caption(
            f"{len(scored):,} scored observed readings"
        )
        st.dataframe(
            scored.sort_values(
                "target_timestamp",
                ascending=False
            ).head(200),
            hide_index=True,
            use_container_width=True
        )
        st.download_button(
            "Download prediction results",
            csv_bytes(scored),
            "prediction_results.csv",
            "text/csv"
        )
    if not forecast.empty:
        st.download_button(
            "Download next forecast",
            csv_bytes(forecast),
            "next_forecast.csv",
            "text/csv"
        )
# ==========================================================
# 05 - ANOMALY DETECTION
# ==========================================================
elif page == "Anomaly Detection":
    banner(
        "Detect unusual energy consumption",
        "Identify candidate anomalies using the saved "
        "calibrated anomaly detector."
    )
    model_controls("Run anomaly detection")
    out = st.session_state.get("output")
    if not out:
        st.stop()
    r = out["results"].sort_values(
        "target_timestamp"
    )
    s = out["summary"]
    flagged = r[
        r.is_anomaly.fillna(False)
    ]
    st.caption(
        f"Fixed calibrated threshold: "
        f"{s['threshold_wh']:.2f} Wh"
    )
    kpi_cards([
        (
            "Total readings",
            f"{s['processed_rows']:,}",
            "Active dataset",
            BLUE
        ),
        (
            "Normal scored readings",
            f"{s['scored_rows'] - s['candidate_anomalies']:,}",
            "Scored without candidate alerts",
            GREEN
        ),
        (
            "Candidate anomalies",
            f"{s['candidate_anomalies']:,}",
            "Potential unusual readings",
            RED
        ),
        (
            "Unscored readings",
            f"{s['excluded_rows']:,}",
            "Insufficient eligible history",
            GRAY
        ),
        (
            "Alert rate",
            f"{s['alert_rate']:.2%}"
            if s["alert_rate"] is not None
            else "—",
            "Among scored readings",
            ORANGE
        )
    ])
    # ------------------------------------------------------
    # ANOMALY VISUALIZATION
    # ------------------------------------------------------
    with st.container(border=True):
        st.subheader("Anomaly visualization")
        if s["scored_rows"] == 0:
            st.warning("No readings could be scored. Zero candidate anomalies does not establish normal consumption.")
        st.caption("An alert is raised when the absolute prediction residual exceeds the calibrated threshold. Alerts are not confirmed faults.")
        days = st.radio(
            "Time window",
            [1, 3, 7, 30],
            index=2,
            horizontal=True,
            format_func=lambda n: (
                f"{n} day" +
                ("s" if n != 1 else "")
            )
        )
        end = r.target_timestamp.max()
        recent = r[
            r.target_timestamp >
            end - pd.Timedelta(days=days)
        ]
        points = recent[
            recent.is_anomaly.fillna(False)
        ]
        st.caption(
            f"{len(points):,} candidate alerts "
            "in the selected window."
        )
        line = alt.Chart(recent).mark_line(
            color=TEAL,
            strokeWidth=1.7
        ).encode(
            x=alt.X(
                "target_timestamp:T",
                title="Time"
            ),
            y=alt.Y(
                "actual_wh:Q",
                title="Energy (Wh)"
            ),
            tooltip=[
                alt.Tooltip(
                    "target_timestamp:T",
                    title="Time",
                    format="%d %b %Y %H:%M"
                ),
                alt.Tooltip(
                    "actual_wh:Q",
                    title="Actual energy (Wh)",
                    format=".1f"
                )
            ]
        )
        dots = alt.Chart(points).mark_circle(
            color=RED,
            size=70,
            opacity=0.9
        ).encode(
            x="target_timestamp:T",
            y="actual_wh:Q",
            tooltip=[
                alt.Tooltip(
                    "target_timestamp:T",
                    title="Time",
                    format="%d %b %Y %H:%M"
                ),
                alt.Tooltip(
                    "actual_wh:Q",
                    title="Actual energy (Wh)",
                    format=".1f"
                ),
                alt.Tooltip(
                    "predicted_wh:Q",
                    title="Predicted energy (Wh)",
                    format=".1f"
                ),
                alt.Tooltip(
                    "anomaly_score:Q",
                    title="Anomaly score (Wh)",
                    format=".2f"
                )
            ]
        )
        with alt.data_transformers.enable(
            "default",
            max_rows=None
        ):
            st.altair_chart(
                (line + dots)
                .properties(height=350)
                .interactive(),
                use_container_width=True
            )
        st.caption(
            "Blue line: observed energy. "
            "Red points: candidate anomalies."
        )
    # ------------------------------------------------------
    # ANOMALY DETAILS
    # ------------------------------------------------------
    with st.container(border=True):
        st.subheader("Candidate anomaly details")
        left, right = st.columns(2)
        scope = left.selectbox(
            "Display records",
            [
                "All candidate anomalies",
                "Selected time window"
            ]
        )
        order = right.selectbox(
            "Sort by",
            [
                "Most recent",
                "Highest anomaly score",
                "Highest actual energy"
            ]
        )
        selected = (
            flagged.copy()
            if scope == "All candidate anomalies"
            else points.copy()
        )
        sort_column = {
            "Most recent": "target_timestamp",
            "Highest anomaly score": "anomaly_score",
            "Highest actual energy": "actual_wh"
        }[order]
        selected = selected.sort_values(
            sort_column,
            ascending=False
        )
        st.caption(
            f"{len(selected):,} matching candidate alerts"
        )
        if selected.empty:
            st.info(
                "No candidate anomalies in this selection."
            )
        else:
            anomaly_table(selected)
            st.download_button(
                "Download selected anomalies",
                csv_bytes(selected),
                "candidate_anomalies.csv",
                "text/csv"
            )
    st.info(
        "Blank anomaly flags are unscored, not normal. "
        "Candidate alerts are not confirmed faults. "
        "The reference dataset contains no confirmed "
        "anomaly labels."
    )
# ==========================================================
# 06 - EXPORT & REPORTS
# ==========================================================
elif page == "Export & Reports":
    banner(
        "Export your energy analytics",
        "Generate professional PDF reports, download CSV data "
        "and export all available results in a ZIP package."
    )
    kpi_cards([
        (
            "Processed readings",
            f"{len(df):,}",
            "Active dataset",
            TEAL
        ),
        (
            "Forecast records",
            len(out["forecast"]) if out else "—",
            "Next prediction",
            BLUE
        ),
        (
            "Candidate anomalies",
            f"{out['summary']['candidate_anomalies']:,}"
            if out else "—",
            "Potential alerts",
            RED
        )
    ], columns=3)
    if not out:
        st.info(
            "Run models to unlock prediction and anomaly reports."
        )
        if st.button(
            "Run models",
            type="primary",
            key="export_run_models"
        ):
            if run_models():
                st.rerun()
    options = {
        "Processed dataset": df,
        "Processing summary": pd.DataFrame([
            st.session_state.processing
        ])
    }
    if out:
        options.update({
            "All model results": out["results"],
            "Next forecast": out["forecast"],
            "Candidate anomalies": out["results"][
                out["results"].is_anomaly.fillna(False)
            ],
            "Model summary": pd.DataFrame([
                out["summary"]
            ])
        })
    # ------------------------------------------------------
    # CSV REPORT BUILDER
    # ------------------------------------------------------
    with st.container(border=True):
        st.subheader("CSV Report Builder")
        kind = st.selectbox(
            "Report type",
            list(options)
        )
        selected = options[kind]
        left, right = st.columns(2)
        left.metric(
            "Report rows",
            f"{len(selected):,}"
        )
        right.metric(
            "Report columns",
            len(selected.columns)
        )
        st.caption("File format: CSV · Downloads include all report rows, not only the preview.")
        st.subheader("Report preview")
        preview = st.selectbox(
            "Preview rows",
            [10, 25, 50, 100],
            index=1
        )
        st.dataframe(
            selected.head(preview),
            hide_index=True,
            use_container_width=True
        )
        filename = (
            kind.lower()
            .replace(" ", "_")
            + ".csv"
        )
        st.download_button(
            "Download CSV report",
            csv_bytes(selected),
            filename,
            "text/csv",
            type="primary",
            use_container_width=True
        )
    # ------------------------------------------------------
    # PDF REPORT
    # ------------------------------------------------------
    with st.container(border=True):
        st.subheader("Professional PDF Report")
        st.caption(
            "Generate a formatted report covering the complete "
            "active dataset, including statistics, data quality, "
            "charts, predictions and candidate anomalies."
        )
        st.markdown("""

        **Report contents**

        - Energy consumption summary
        - Data quality and processing
        - Energy consumption charts
        - Prediction results and model evaluation
        - Candidate anomaly visualization
        - Recent anomaly records
        - Interpretation and limitations

        """)
        if out is None:
            st.warning(
                "Models have not been run. The PDF will contain "
                "data analysis but no model results."
            )
        current_signature = (
            dataset_id,
            st.session_state.filename,
            out is not None
        )
        if st.button(
            "Generate PDF report",
            type="primary",
            use_container_width=True
        ):
            try:
                st.session_state.pdf_report = None
                st.session_state.pdf_signature = None
                with st.spinner(
                    "Generating professional PDF report..."
                ):
                    pdf_content = generate_pdf_report(
                        df,
                        out,
                        st.session_state.filename,
                        st.session_state.processing
                    )
                st.session_state.pdf_report = pdf_content
                st.session_state.pdf_signature = current_signature
                st.success(
                    "PDF report generated successfully."
                )
            except Exception as exc:
                st.error(
                    f"PDF generation failed: {exc}"
                )
        pdf_ready = (
            st.session_state.get("pdf_report") is not None
            and st.session_state.get("pdf_signature")
            == current_signature
        )
        if pdf_ready:
            st.download_button(
                label="Download PDF report",
                data=st.session_state.pdf_report,
                file_name=f"EnergyIQ_{Path(st.session_state.filename).stem}_report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True
            )
            st.caption(
                "The report is ready and matches the active dataset."
            )
    # ------------------------------------------------------
    # ZIP EXPORT PACKAGE
    # ------------------------------------------------------
    with st.container(border=True):
        st.subheader("Complete Export Package")
        st.caption(
            "Download all currently available reports "
            "in a single ZIP archive."
        )
        if pdf_ready:
            st.success(
                "The generated PDF report will be included."
            )
        else:
            st.info(
                "Generate a PDF report first if you want "
                "to include it in the ZIP package."
            )
        zip_buffer = BytesIO()
        with zipfile.ZipFile(
            zip_buffer,
            "w",
            zipfile.ZIP_DEFLATED
        ) as archive:
            for name, data in options.items():
                filename = (
                    name.lower()
                    .replace(" ", "_")
                    + ".csv"
                )
                archive.writestr(
                    filename,
                    csv_bytes(data)
                )
            if pdf_ready:
                archive.writestr(
                    f"EnergyIQ_{Path(st.session_state.filename).stem}_report.pdf",
                    st.session_state.pdf_report
                )
        total_files = len(options) + int(pdf_ready)
        st.caption(f"{total_files} files included in the export package.")
        st.write("Complete export package" if pdf_ready and out is not None else "Partial export package")
        with zipfile.ZipFile(BytesIO(zip_buffer.getvalue())) as check_archive:
            st.code("\n".join(check_archive.namelist()), language="text")
        st.download_button(
            "Download all reports (ZIP)",
            zip_buffer.getvalue(),
            f"EnergyIQ_{Path(st.session_state.filename).stem}_export.zip",
            "application/zip",
            type="primary",
            use_container_width=True
        )
    # ------------------------------------------------------
    # APPLICATION SUMMARY
    # ------------------------------------------------------
    with st.container(border=True):
        st.subheader("Application Summary")
        st.write(
            "Dataset:",
            st.session_state.filename
        )
        st.write(
            "Date range:",
            f"{df.date.min():%d %b %Y} - "
            f"{df.date.max():%d %b %Y}"
        )
        st.write(
            "Models:",
            model_status(out)[0]
        )
        st.write(
            "PDF report:",
            "Ready" if pdf_ready else "Not generated"
        )
        processing_summary(
            st.session_state.processing
        )
