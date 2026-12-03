
import pandas as pd
import joblib

from src.monitoring_pipeline import run_monitoring_pipeline
from src.root_cause_diagnosis import diagnose_root_causes

# Load datasets
reference_data = pd.read_csv("data/train.csv")
current_data = pd.read_csv("data/test.csv")

metadata = joblib.load("models/churn_metadata.pkl")

# Run monitoring
monitoring_results = run_monitoring_pipeline(
    reference_data,
    current_data,
    metadata["numerical_columns"]
)

# Diagnose detected issues
diagnosis_report = diagnose_root_causes(
    monitoring_results
)

print("\nROOT CAUSE DIAGNOSIS:")
print(diagnosis_report)

# Save report
diagnosis_report.to_csv(
    "reports/root_cause_diagnosis.csv",
    index=False
)

print("\nDiagnosis report saved successfully!")
