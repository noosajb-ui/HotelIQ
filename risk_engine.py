"""Booking-level decision-support functions; never make automatic hotel decisions."""
from __future__ import annotations
import numpy as np
import pandas as pd

PRIORITY_MATRIX = np.array([[4, 4, 3], [4, 3, 2], [3, 2, 1]])
ACTIONS = {
    1: "Urgent human review",
    2: "Proactive confirmation",
    3: "Routine reminder",
    4: "Normal monitoring",
}

def priority_for(probability, value, probability_thresholds, value_thresholds):
    """Return P1–P4 numeric priority using training/validation tertiles."""
    if not 0 <= probability <= 1 or not np.isfinite(value) or value < 0:
        raise ValueError("Probability must be in [0, 1] and booking value nonnegative.")
    return int(PRIORITY_MATRIX[np.digitize(probability, probability_thresholds),
                               np.digitize(value, value_thresholds)])

def predict_booking(model, booking, results):
    """Compute calibrated probability and gross exposure proxy for one booking."""
    if booking["guests"] <= 0 or booking["adr"] < 0 or booking["nights"] < 0:
        raise ValueError("A booking needs a guest and nonnegative price and nights.")
    x = pd.DataFrame([booking], columns=results["features"])
    probability = float(model.predict_proba(x)[0, 1])
    value = float(booking["adr"] * booking["nights"])
    priority = priority_for(probability, value, results["prob_thresholds"],
                            results["value_thresholds"])
    return {"probability": probability, "value": value,
            "exposure": probability * value, "priority": priority,
            "action": ACTIONS[priority]}

def scenario(exposure, relative_reduction):
    """Hypothetical reduced gross exposure, not realized revenue or causal savings."""
    if exposure < 0 or not 0 <= relative_reduction <= 1:
        raise ValueError("Use nonnegative exposure and a reduction in [0, 1].")
    return exposure * relative_reduction
