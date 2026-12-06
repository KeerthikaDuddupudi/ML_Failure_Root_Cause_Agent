
from src.drift_detection import detect_data_drift
from src.missing_value_detection import detect_missing_values
from src.outlier_detection import detect_outliers


def run_monitoring_pipeline(
    reference_data,
    current_data,
    numeric_columns
):
    print("\nStarting monitoring pipeline...")

    if reference_data.empty:
        raise ValueError("Reference dataset is empty.")

    if current_data.empty:
        raise ValueError("Current dataset is empty.")

    missing_reference = [
        col for col in numeric_columns
        if col not in reference_data.columns
    ]
    missing_current = [
        col for col in numeric_columns
        if col not in current_data.columns
    ]

    if missing_reference or missing_current:
        raise ValueError(
            "Monitoring columns are missing. "
            f"Reference: {missing_reference}; "
            f"Current: {missing_current}"
        )

    print("Checking data drift...")
    drift_report = detect_data_drift(
        reference_data, current_data, numeric_columns
    )

    print("Checking missing values...")
    missing_report = detect_missing_values(current_data)

    print("Checking outliers...")
    outlier_report = detect_outliers(
        reference_data, current_data, numeric_columns
    )

    print("Monitoring completed successfully.")

    return {
        "drift_report": drift_report,
        "missing_report": missing_report,
        "outlier_report": outlier_report
    }
