
from src.drift_detection import detect_data_drift
from src.missing_value_detection import detect_missing_values
from src.outlier_detection import detect_outliers


def run_monitoring_pipeline(
    reference_data,
    current_data,
    numeric_columns
):
    """
    Run all monitoring checks and return their reports.
    """

    print("Starting monitoring pipeline...")

    # 1. Detect data drift
    print("\nChecking data drift...")

    drift_report = detect_data_drift(
        reference_data,
        current_data,
        numeric_columns
    )

    # 2. Detect missing values
    print("Checking missing values...")

    missing_report = detect_missing_values(
        current_data
    )

    # 3. Detect outliers
    print("Checking outliers...")

    outlier_report = detect_outliers(
        reference_data,
        current_data,
        numeric_columns
    )

    print("\nMonitoring completed successfully!")

    return {
        "drift_report": drift_report,
        "missing_report": missing_report,
        "outlier_report": outlier_report
    }
