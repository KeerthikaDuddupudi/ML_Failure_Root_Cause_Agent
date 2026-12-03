
import pandas as pd
import joblib

from src.drift_detection import detect_data_drift

# Load datasets
reference_data = pd.read_csv("data/train.csv")
current_data = pd.read_csv("data/test.csv")

# Load numerical feature names
metadata = joblib.load("models/churn_metadata.pkl")
numeric_columns = metadata["numerical_columns"]

# Detect data drift
drift_report = detect_data_drift(
    reference_data,
    current_data,
    numeric_columns
)

print("\nDATA DRIFT REPORT:")
print(drift_report)

# Save report
drift_report.to_csv("reports/drift_report.csv", index=False)

print("\nDrift report saved successfully!")
