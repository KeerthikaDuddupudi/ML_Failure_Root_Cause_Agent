
import os
import pandas as pd
import joblib

from src.outlier_mitigation import apply_outlier_mitigation

# 1. Create reports folder
os.makedirs("reports", exist_ok=True)

# 2. Load reference and current datasets
reference_data = pd.read_csv("data/train.csv")
current_data = pd.read_csv("data/test.csv")

# 3. Load numerical columns
metadata = joblib.load("models/churn_metadata.pkl")
numerical_columns = metadata["numerical_columns"]

# 4. Apply outlier mitigation
print("\nApplying outlier mitigation...")

mitigated_data, mitigation_report = apply_outlier_mitigation(
    reference_data,
    current_data,
    numerical_columns
)

# 5. Display mitigation report
print("\nOUTLIER MITIGATION REPORT:")
print(mitigation_report.to_string(index=False))

# 6. Save mitigated dataset and report
mitigated_data.to_csv(
    "reports/mitigated_data.csv",
    index=False
)

mitigation_report.to_csv(
    "reports/outlier_mitigation_report.csv",
    index=False
)

print("\nMitigated dataset saved successfully!")
print("Mitigation report saved successfully!")
