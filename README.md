# EnergyIQ — Smart Energy Consumption Prediction and Anomaly Detection

## Project Overview

EnergyIQ is an AI-powered energy analytics application developed
for the Programming for Artificial Intelligence (ARTI303) course.

The application analyzes historical electricity consumption,
predicts the next ten-minute energy reading, and identifies
unusual consumption patterns.

EnergyIQ integrates data processing, exploratory data analysis,
machine learning, anomaly detection, interactive visualization,
and automated report generation into a single Streamlit application.

## Key Features

- Interactive energy consumption dashboard.
- CSV dataset upload and validation.
- Automatic data cleaning and processing.
- Interactive charts and statistical analysis.
- Energy consumption forecasting using Random Forest.
- Residual-based anomaly detection.
- Historical prediction and anomaly records.
- Model performance evaluation.
- CSV and PDF report generation.
- ZIP export package.
- Error handling for invalid and insufficient data.

## Technologies Used

- Python 3.12
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib
- Seaborn
- Altair
- ReportLab

## Installation and Setup

Python 3.12 is recommended.

Open a terminal in the project directory.

### 1. Create a virtual environment

```sh
python -m venv .venv312
```

### 2. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv312\Scripts\Activate.ps1
```

Windows Command Prompt:

```cmd
.venv312\Scripts\activate.bat
```

macOS or Linux:

```sh
source .venv312/bin/activate
```

### 3. Install dependencies

```sh
python -m pip install -r requirements.txt
```

### 4. Run EnergyIQ

```sh
python -m streamlit run energyiq.py
```

The application opens in the web browser.

The original demonstration application remains available
in `app/demo.py`, while `energyiq.py` is the final integrated
application.

## Application Pages

### 1. Overview Dashboard

Provides an overview of the active dataset, including:

- Total energy consumption.
- Average energy consumption.
- Peak energy consumption.
- Next predicted energy reading.
- Number of candidate anomalies.
- Interactive energy consumption trends.
- Recent candidate anomaly records.

### 2. Upload Dataset

Allows users to import and prepare energy consumption data.

Features include:

- CSV file upload.
- Built-in sample dataset.
- Full reference dataset.
- Dataset schema validation.
- Missing-value and duplicate checks.
- Automatic data processing.
- Data quality summary.
- Original and processed dataset previews.
- Column selection.
- Processed dataset download.
- Model readiness information.

### 3. Data Analysis

Provides interactive exploratory data analysis.

Features include:

- Date-range filtering.
- Hourly, daily, weekly, and monthly aggregation.
- Line and bar charts.
- Descriptive statistics.
- Hourly consumption profiles.
- Energy consumption distribution.
- Peak consumption analysis.
- Correlation analysis.
- Heatmaps.
- Weekday and weekend comparisons.
- Filtered dataset export.

### 4. Energy Prediction

Uses the saved Random Forest model to predict the next
ten-minute appliance energy reading.

Features include:

- Next-reading energy forecast.
- Forecast date and time.
- Actual versus predicted energy comparison.
- Historical prediction records.
- Recorded model evaluation.
- MAE and RMSE performance metrics.
- Baseline model comparison.
- Prediction result downloads.
- Insufficient-history handling.

A forecast requires 24 hours of complete ten-minute history
(144 consecutive readings).

### 5. Anomaly Detection

Identifies unusual energy consumption readings using
prediction residuals and a calibrated threshold.

Features include:

- Candidate anomaly count.
- Normal scored readings.
- Unscored readings.
- Anomaly alert rate.
- Calibrated detection threshold.
- Interactive anomaly visualization.
- Anomaly filtering and sorting.
- Candidate anomaly records.
- CSV export.

Candidate anomalies are potential alerts for further
investigation, not confirmed faults.

### 6. Export & Reports

Provides downloadable reports for the active dataset.

Available export options include:

- Processed dataset CSV.
- Historical model results CSV.
- Next-reading forecast CSV.
- Candidate anomalies CSV.
- Professional PDF analytics report.
- ZIP export package.

PDF reports include energy summaries, data quality,
visualizations, prediction results, model evaluation,
anomaly detection results, and interpretation limitations.

The ZIP package contains the currently available
export files.

Changing the active dataset or rerunning the models
invalidates previously generated PDF reports to prevent
outdated results from being exported.

## System Architecture

The application follows a modular architecture that separates
the user interface from data processing, analysis, prediction,
and anomaly detection.

```text
User
  |
  v
EnergyIQ Streamlit Interface
  |
  v
Dataset Upload and Validation
  |
  v
Data Processing and Cleaning
  |
  +----------------------+
  |                      |
  v                      v
Data Analysis       Feature Engineering
                         |
                         v
                  Random Forest Model
                         |
                         v
                  Anomaly Detection
                         |
  +----------------------+
  |
  v
Interactive Results and Reports
  |
  v
CSV / PDF / ZIP Export
```

The Streamlit application connects the existing project
modules without requiring users to execute each processing
stage manually.

## System Integration

The final interface uses the existing integration module
to connect data processing, prediction, and anomaly detection.

```python
from app.integration import load_artifacts, run_workflow

model, detector = load_artifacts()
output = run_workflow(csv_file, model, detector)
```

The workflow returns:

- Processed data and processing summaries.
- Historical prediction results.
- Next-reading energy forecast.
- Candidate anomaly records.
- Anomaly detection summaries.
- Reasons for unavailable or unscored results.

The application uses session state to maintain the active
dataset, model outputs, and generated reports.

Changing the dataset clears previous model results
and generated reports.

## Project Structure

| File or Folder | Contents |
| --- | --- |
| `energyiq.py` | Final integrated EnergyIQ application |
| `app/` | Processing, analysis, prediction, detection, and integration |
| `config/` | Model training and evaluation settings |
| `data/` | Reference datasets and example inputs |
| `models/` | Saved prediction model and anomaly detector |
| `notebooks/` | Scripts for reproducing project stages |
| `Tests/` | Automated project tests |
| `report/` | Reports, figures, evaluation results, and AI usage record |
| `requirements.txt` | Required Python dependencies |
| `.gitignore` | Excluded local and temporary files |
| `README.md` | Project documentation |

## Dataset

The project uses the Appliances Energy Prediction dataset
from the UCI Machine Learning Repository.

The reference dataset contains:

- 19,735 readings.
- 29 original columns.
- Ten-minute measurement intervals.
- Historical data from January to May 2016.
- Energy consumption and environmental measurements.

### Dataset Reference

Candanedo, L. (2017).
Appliances Energy Prediction.
UCI Machine Learning Repository.

DOI: https://doi.org/10.24432/C5VC8G

License: CC BY 4.0.

The dataset represents one household and does not establish
model performance across all households or seasons.

## Example Datasets

Example inputs are available under `data/examples/`.

| Dataset | Purpose |
| --- | --- |
| `sample_history.csv` | Valid three-day sample containing 432 readings |
| `short_history.csv` | Tests insufficient prediction history |
| `gapped_history.csv` | Tests missing time intervals |
| `invalid_missing_appliances.csv` | Tests missing required columns |
| `expected_behavior.json` | Documents expected sample behavior |

The valid sample produces:

- 432 processed readings.
- 288 scored readings.
- 144 warm-up readings.
- 9 candidate anomaly alerts.

## Prediction Model and Evaluation

The application uses a saved Random Forest regression model.

The selected model was evaluated against persistence
and daily seasonal baselines.

### Recorded Held-Out Test Results

| Model | MAE (Wh) | RMSE (Wh) |
| --- | ---: | ---: |
| Random Forest | 25.71 | 59.59 |
| Persistence Baseline | 26.74 | 66.84 |
| Daily Seasonal Baseline | 52.49 | 109.47 |

Random Forest achieved a 3.86% lower MAE than the
persistence baseline.

The evaluation results correspond to the original held-out
test period, not necessarily the currently uploaded dataset.

The detailed model report is available at:

[Model Evaluation Report](report/model_evaluation.pdf)

## Anomaly Detection

The anomaly detector identifies unusual readings using
the absolute difference between observed and predicted
energy consumption.

The calibrated anomaly threshold is approximately
260.70 Wh.

During the original held-out test period, the detector
flagged 39 of 2,961 readings.

These readings are candidates for further investigation,
not confirmed faults.

Large spikes are generally easier to detect than small
changes, drops, or flat readings.

## Testing and Validation

The project was evaluated using automated tests and
manual application testing.

### Automated Testing

Run the automated tests using:

```sh
python -m unittest discover -s Tests -v
```

Alternatively, with pytest installed:

```sh
python -m pytest Tests -q
```

Final recorded pytest results:

| Test Metric | Result |
| --- | --- |
| Passed tests | 34 |
| Passed subtests | 9 |
| Failed tests | 0 |
| Warnings | 2 |
| Execution time | 7.80 seconds |
| Overall result | PASS |

The two warnings relate to library deprecation and
date-parsing behavior. They did not cause test failures.

### Manual Application Testing

The final EnergyIQ interface was manually tested for:

- Dashboard functionality.
- Dataset upload and validation.
- Built-in dataset selection.
- Data processing and preview.
- Interactive analysis and filtering.
- Energy prediction.
- Insufficient-history handling.
- Anomaly detection.
- CSV downloads.
- PDF report generation.
- ZIP package generation.
- Navigation and system integration.

The final interface passed the team's manual verification.

## Reproducing the Model Workflow

The application uses saved model artifacts and does not
require retraining during normal operation.

To reproduce the model workflow, execute:

```sh
python -m notebooks.04_feature_preparation
python -m notebooks.05_model_training
python -m notebooks.06_final_evaluation
python -m notebooks.07_integration_check
```

Execute the stages in the order shown above.

A newly trained prediction model requires recalibration
of the anomaly threshold.

Changing the selected model or threshold after final
testing requires a new independent evaluation.

## Limitations

- The dataset represents one household.
- The dataset does not cover all seasons.
- Forecasting requires complete recent historical readings.
- Missing time intervals may prevent some predictions.
- The prediction model estimates the next ten-minute reading.
- Candidate anomalies are not confirmed equipment faults.
- Unscored readings must not be interpreted as normal readings.
- Recorded evaluation metrics do not guarantee equivalent
  performance on newly uploaded datasets.

## Future Improvements

Potential future extensions include:

- Real-time smart meter integration.
- Multi-household energy monitoring.
- Longer forecasting horizons.
- Additional prediction models.
- Adaptive anomaly detection thresholds.
- Energy-saving recommendations.
- Cloud deployment.

## File-by-File Guide

<details>
<summary>Open the full file list</summary>

| File | Purpose |
| --- | --- |
| `energyiq.py` | Final Streamlit interface and system integration |
| `.gitignore` | Excludes local environments and temporary files |
| `README.md` | Project setup and documentation |
| `requirements.txt` | Required Python libraries |
| `Tests/test_analysis.py` | Tests analysis and plotting functions |
| `Tests/test_anomalies.py` | Tests anomaly decisions and integration |
| `Tests/test_data_processing.py` | Tests cleaning and validation |
| `Tests/test_demo.py` | Tests the original demonstration application |
| `Tests/test_features.py` | Tests historical features and leakage prevention |
| `Tests/test_prediction.py` | Tests prediction and saved models |
| `app/analysis.py` | Calculates statistics and consumption patterns |
| `app/anomaly_detection.py` | Calibrates thresholds and identifies anomalies |
| `app/anomaly_evaluation.py` | Evaluates injected anomaly scenarios |
| `app/data_processing.py` | Loads, validates, cleans, and exports data |
| `app/demo.py` | Original Streamlit demonstration application |
| `app/evaluation.py` | Calculates MAE and RMSE |
| `app/features.py` | Builds historical features and chronological splits |
| `app/integration.py` | Connects processing, prediction, and detection |
| `app/prediction.py` | Trains, saves, loads, and uses prediction models |
| `app/visualization.py` | Creates energy analysis charts |
| `config/anomaly_config.json` | Anomaly calibration and evaluation settings |
| `config/model_config.json` | Model settings and chronological split dates |
| `data/cleaned_energy_data.csv` | Processed reference dataset |
| `data/energydata_complete.csv` | Original reference dataset |
| `data/examples/expected_behavior.json` | Expected sample behavior |
| `data/examples/gapped_history.csv` | Sample with missing time intervals |
| `data/examples/invalid_missing_appliances.csv` | Invalid schema sample |
| `data/examples/sample_history.csv` | Valid demonstration dataset |
| `data/examples/short_history.csv` | Insufficient-history sample |
| `models/anomaly_detector.json` | Saved anomaly threshold |
| `models/prediction.joblib` | Saved Random Forest model |
| `models/prediction_metadata.json` | Model metadata and feature information |
| `notebooks/01_dataset_inspection.py` | Dataset inspection |
| `notebooks/02_data_processing.py` | Data cleaning |
| `notebooks/03_eda.py` | Exploratory data analysis |
| `notebooks/04_feature_preparation.py` | Feature preparation |
| `notebooks/05_model_training.py` | Model training and selection |
| `notebooks/06_final_evaluation.py` | Final evaluation and calibration |
| `notebooks/07_integration_check.py` | Workflow integration checks |
| `report/AI_USAGE.md` | AI assistance disclosure |
| `report/figures/correlations.png` | Correlation visualization |
| `report/figures/daily.png` | Daily consumption visualization |
| `report/figures/distribution.png` | Consumption distribution |
| `report/figures/heatmap.png` | Hourly and weekday heatmap |
| `report/figures/hourly.png` | Hourly consumption profile |
| `report/figures/monthly.png` | Monthly consumption profile |
| `report/figures/peaks.png` | Peak consumption visualization |
| `report/figures/prediction_results.png` | Forecast and anomaly visualization |
| `report/figures/time_series.png` | Energy consumption over time |
| `report/figures/weekday_weekend.png` | Weekday and weekend comparison |
| `report/model_evaluation.pdf` | Detailed model evaluation report |
| `report/results/evaluation_summary.json` | Evaluation summary |
| `report/results/synthetic_metrics.csv` | Synthetic anomaly evaluation |
| `report/results/test_metrics.csv` | Model and baseline performance |
| `report/results/test_predictions.csv` | Historical test predictions |
| `report/results/validation_comparison.csv` | Model validation comparison |

The original `.gitkeep` files are empty folder placeholders.

</details>

## AI Usage Disclosure

AI-assisted development is documented in:

[AI Usage Record](report/AI_USAGE.md)

## Academic Information

- Project: Smart Energy Consumption Prediction and Anomaly Detection
- Application: EnergyIQ
- Course: Programming for Artificial Intelligence (ARTI303)
- College: College of Computer Science and Information Technology
- University: Imam Abdulrahman Bin Faisal University

Developed as an academic team project.