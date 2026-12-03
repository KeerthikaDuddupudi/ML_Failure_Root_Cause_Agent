
import pandas as pd
import joblib

from src.monitoring_pipeline import run_monitoring_pipeline

# Load reference and current datasets
reference_data = pd.read_csv("data/train.csv")
current_data = pd.read_csv("data/test.csv")

# Load numerical feature names
metadata = joblib.load("models/churn_metadata.pkl")
numeric_columns = metadata["numerical_columns"]

# Run complete monitoring pipeline
results = run_monitoring_pipeline(
    reference_data,
    current_data,
    numeric_columns
)

# Display reports
print("\n========== DRIFT REPORT ==========")
print(results["drift_report"])

print("\n========== MISSING VALUE REPORT ==========")
print(results["missing_report"])

print("\n========== OUTLIER REPORT ==========")
print(results["outlier_report"])

# Save reports
results["drift_report"].to_csv(
    "reports/drift_report.csv", index=False
)

results["missing_report"].to_csv(
    "reports/missing_values_report.csv", index=False
)

results["outlier_report"].to_csv(
    "reports/outlier_report.csv", index=False
)

print("\nAll monitoring reports saved!")
