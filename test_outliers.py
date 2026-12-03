
import pandas as pd
import joblib

from src.outlier_detection import detect_outliers

# Load test dataset
data = pd.read_csv("data/test.csv")

# Load numerical columns
metadata = joblib.load("models/churn_metadata.pkl")
numeric_columns = metadata["numerical_columns"]

# Detect outliers

reference_data = pd.read_csv("data/train.csv")

outlier_report = detect_outliers(
    reference_data,
    data,
    numeric_columns
)

print("\nOUTLIER DETECTION REPORT:")
print(outlier_report)

# Save report
outlier_report.to_csv(
    "reports/outlier_report.csv",
    index=False
)

print("\nOutlier report saved successfully!")
