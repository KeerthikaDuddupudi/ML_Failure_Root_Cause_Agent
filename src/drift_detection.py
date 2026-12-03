
import numpy as np
import pandas as pd


def calculate_psi(reference, current, bins=10):
    """
    Calculate Population Stability Index (PSI)
    between reference and current data.
    """

    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if reference.empty or current.empty:
        return np.nan

    # Create bins using reference data
    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    # Calculate distribution percentages
    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    ref_pct = ref_counts / len(reference)
    cur_pct = cur_counts / len(current)

    # Avoid division by zero
    epsilon = 0.0001

    ref_pct = np.clip(ref_pct, epsilon, None)
    cur_pct = np.clip(cur_pct, epsilon, None)

    # Calculate PSI
    psi = np.sum(
        (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    )

    return float(psi)


def detect_data_drift(reference_data, current_data, numeric_columns):
    """
    Detect drift across all numerical features.
    """

    results = []

    for feature in numeric_columns:

        psi_value = calculate_psi(
            reference_data[feature],
            current_data[feature]
        )

        if pd.isna(psi_value):
            status = "Insufficient Data"
        elif psi_value >= 0.25:
            status = "Significant Drift"
        elif psi_value >= 0.10:
            status = "Moderate Drift"
        else:
            status = "Low Drift"

        results.append({
            "Feature": feature,
            "PSI": round(psi_value, 4) if not pd.isna(psi_value) else np.nan,
            "Drift_Status": status
        })

    return pd.DataFrame(results)
