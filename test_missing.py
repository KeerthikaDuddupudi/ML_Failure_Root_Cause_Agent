
import pandas as pd

from src.missing_value_detection import detect_missing_values

# Load test dataset
data = pd.read_csv("data/test.csv")

# Detect missing values
missing_report = detect_missing_values(data)

print("\nMISSING VALUE REPORT:")
print(missing_report)

# Display only features with missing values
print("\nFEATURES WITH MISSING VALUES:")
print(
    missing_report[
        missing_report["Missing_Count"] > 0
    ]
)

# Save report
missing_report.to_csv(
    "reports/missing_values_report.csv",
    index=False
)

print("\nMissing value report saved successfully!")
