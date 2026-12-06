
import numpy as np
import pandas as pd


def calculate_psi(reference, current, bins=10):
    reference = pd.to_numeric(pd.Series(reference), errors="coerce").dropna()
    current = pd.to_numeric(pd.Series(current), errors="coerce").dropna()

    if reference.empty or current.empty:
        return np.nan

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    epsilon = 0.0001
    ref_pct = np.clip(ref_counts / len(reference), epsilon, None)
    cur_pct = np.clip(cur_counts / len(current), epsilon, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def calculate_categorical_psi(reference, current):
    reference = pd.Series(reference).dropna().astype(str)
    current = pd.Series(current).dropna().astype(str)

    if reference.empty or current.empty:
        return np.nan

    categories = set(reference.unique()) | set(current.unique())

    ref_pct = reference.value_counts(normalize=True)
    cur_pct = current.value_counts(normalize=True)

    epsilon = 0.0001
    ref_values = np.array([ref_pct.get(c, 0) for c in categories])
    cur_values = np.array([cur_pct.get(c, 0) for c in categories])

    ref_values = np.clip(ref_values, epsilon, None)
    cur_values = np.clip(cur_values, epsilon, None)

    return float(
        np.sum((cur_values - ref_values) * np.log(cur_values / ref_values))
    )


def detect_data_drift(reference_data, current_data, numeric_columns):
    results = []

    for feature in numeric_columns:
        if feature not in reference_data or feature not in current_data:
            continue

        psi = calculate_psi(reference_data[feature], current_data[feature])

        if pd.isna(psi):
            status = "Insufficient Data"
        elif psi >= 0.25:
            status = "Significant Drift"
        elif psi >= 0.10:
            status = "Moderate Drift"
        else:
            status = "Low Drift"

        results.append({
            "Feature": feature,
            "PSI": round(psi, 4) if pd.notna(psi) else np.nan,
            "Drift_Status": status
        })

    return pd.DataFrame(
        results,
        columns=["Feature", "PSI", "Drift_Status"]
    )
