# HotelIQ — Hotel Booking Cancellation and Revenue Risk Management

HotelIQ is an academic decision-support prototype for IS 6114 Data Analytics. It combines cancellation prediction with gross booking-value exposure to help an operations team prioritize the limited bookings it can review. It is **not** a live hotel management system and does not estimate realized revenue loss or demonstrated intervention savings.

## Live Application

HotelIQ is successfully deployed on Streamlit Community Cloud.

[Launch HotelIQ](https://hoteliq-project-analytics.streamlit.app/)

The application provides eight interactive pages for data analytics, cancellation prediction, financial risk management, and AI governance.
## Key results

| Indicator | Observed result / scope |
| --- | --- |
| Original data | 119,390 bookings, 32 variables |
| Original cancellations | 44,224 (37.04%) |
| Eligible analysis sample | 119,209 bookings; 37.08% canceled |
| Selected classifier | Sigmoid-calibrated random forest |
| Test ROC-AUC / F1 / Brier | 0.851 / 0.684 / 0.142 |
| Test recall at 0.5 | 59.98% |
| Gross canceled booking-value proxy | €16.73 million, eligible analytical sample |
| Expected exposure proxy | €3.56 million, held-out test bookings |
| FRCI | 40.83% (share of test expected exposure in top 10% of bookings ranked by exposure) |
| 10% capacity coverage | 16.35% probability-only, 38.48% hybrid, 39.50% exposure-only |

Coverage measures the share of observed canceled booking value captured by the selected subset of the historical held-out sample. The hybrid method offers interpretable operational priority tiers; it does not always outperform direct financial ranking.

![Held-out coverage comparison](coverage.png)

## Dataset and attribution

Hotel Booking Demand: anonymized reservation records for two hotels in Portugal, with scheduled arrivals from July 2015 through August 2017. The merged file is based on the publication by Antonio, de Almeida and Nunes (2019), using the public merged edition prepared for TidyTuesday and made available on Kaggle. The Kaggle dataset page declares **CC BY 4.0**. See [DATA_PROVENANCE.md](DATA_PROVENANCE.md) for citations, transformation details and the source file SHA-256.

## Quick start

Use **Python 3.12** (tested on 3.12.16). Open a terminal in the extracted repository directory.

```bash
python -m venv .venv
```

Activate the environment:

- macOS/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`

Install dependencies, reproduce the results, and verify the project:

```bash
python -m pip install -r requirements.txt
python analysis.py
python supplemental_analysis.py
python -m unittest discover -s tests -v
python -m streamlit run HotelIQ_App.py
```

The notebook is optional; install Jupyter with `python -m pip install jupyter` if you want to run it interactively.

A valid local copy of the model and all generated artifacts are included, so after installing dependencies you may launch Streamlit immediately. Re-running the analysis rebuilds them from the original CSV; open the URL printed by Streamlit (normally http://localhost:8501). Only load the project's trusted local joblib artifact. Never load model binaries from untrusted sources.

## Repository contents

| Path | Purpose |
| --- | --- |
| `hotel_bookings.csv` | Unmodified input; 119,390 rows × 32 columns |
| `hotels_cleaned.csv` | All original rows with derived fields and quality flags; analysis excludes specified invalid rows |
| `analysis.py` | Cleaning, grouped split, EDA, hypothesis tests, training, tuning, calibration, exposure and ranking |
| `supplemental_analysis.py` | Additional EDA, adjusted logistic regression, calibration and hotel subgroup checks |
| `HotelIQ_Analysis.ipynb` | Notebook workflow that runs the same analysis and displays the findings |
| `results.json`, `supplemental_results.json` | Reproducible outputs and metrics |
| `scored_test.csv` | Historical test booking outcomes, probabilities, booking-value proxies and priorities |
| `model.joblib` | Locally generated, calibrated selected model |
| `risk_engine.py` | Prediction, priority matrix, and scenario formulas |
| `HotelIQ_App.py` | Interactive Streamlit system, eight pages |
| `*.png` | Actual EDA, evaluation, and ranking charts |
| `tests/` | Repeatable data, model, risk, and Streamlit interaction tests |

## Analytical method

1. Preserve the imported booking records; flag exact matching rows rather than assuming duplicate bookings without a primary key. Handle missing fields and exclude zero-guest and negative-ADR records from modeling.
2. Derive total nights, guests, arrival and approximate booking date, and gross booking-value proxy.
3. Summarize cancellation patterns and conduct Pearson chi-square and Welch t-tests; interpret effect sizes and an exploratory adjusted logistic regression.
4. Exclude outcome-revealing columns. Split with groups of identical predictor vectors into train (71,298), validation (23,720), and test (24,191). Use three-fold grouped cross-validation for hyperparameter search. Fit sigmoid calibration on validation data and choose the lowest validation Brier score.
5. Compare logistic regression, decision tree and random forest on the untouched test set. Evaluate probability, expected exposure, and hybrid ranking at equal capacities.
6. The risk engine computes gross value = ADR × nights; exposure = value × probability; P1–P4 matrix tiers use training booking-value and validation probability tertiles.

## Interactive system

- Executive Overview
- Data Quality Center
- Cancellation Intelligence
- AI Model Performance
- Booking Risk Predictor
- Risk & Action Center
- Revenue Protection Simulator
- AI Governance

All decisions remain subject to staff review. No automated cancellations or adverse decisions. The scenario simulator estimates hypothetical reduced exposure, not measured savings. The predictor's local explanation is feature replacement, not SHAP. The results describe historical Portuguese hotels and lack prospective validation; booking-time feature availability, calibration, drift, subgroup error rates, and intervention effectiveness require further evaluation.

## Academic handoff

The report, presentation, and discussion guide are supplied separately to avoid putting student identifiers or the editable submission documents into the public repository. This repository contains code, datasets, results and technical documentation. The dataset license is documented below; no independent reuse license has been assigned to project code.

See [VALIDATION.md](VALIDATION.md) for the actual reproduction and automated test results.
