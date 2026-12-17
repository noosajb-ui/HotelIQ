# Validation record

Validation performed on 17 December 2026 with Python 3.12.16 and the pinned packages in requirements.txt.

## Reproduction from source

Both scripts were executed from the included raw CSV:

1. `python analysis.py`
2. `python supplemental_analysis.py`

The regenerated main `results.json` matched the previously supplied project results byte-for-byte. The supplemental results matched numerically within a relative tolerance of 1e-9 / absolute tolerance of 1e-10. The regenerated model matches the report metrics and counts. The source CSV hash was unchanged.

## Automated tests

`python -m unittest discover -s tests -v`

Five test cases passed, including:

- Source CSV integrity, shape, cancellation count, duplicate count, eligible records and booking-value reconciliation.
- Held-out probability bounds, confusion matrix, ROC-AUC, Brier score and exposure arithmetic.
- Priority matrix reconciliation for all 24,191 held-out records, hybrid coverage and FRCI.
- Actual calibrated model prediction and validation of invalid guest counts.
- All eight Streamlit pages through Streamlit AppTest, the prediction button, priority filter and simulator interaction.

A floating-point parsing issue at exact probability tertile boundaries was identified during testing. The application and reconciliation tests use pandas' round-trip CSV parsing to preserve the model's saved probability values; all 24,191 stored priority labels now reconcile. This does not modify the model, score file or report findings.

## Deployment Validation

HotelIQ was successfully deployed on Streamlit Community Cloud on 17 December 2026.

Live application: https://hoteliq-project-analytics.streamlit.app/

Browser validation confirmed the Executive Overview, Booking Risk Predictor, and Revenue Protection Simulator. Screenshots and test results are documented in Appendix C of the final project report.
