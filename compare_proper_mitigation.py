
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from src.performance_monitoring import calculate_performance_metrics
from src.outlier_mitigation import apply_outlier_mitigation

# Load dataset
data = pd.read_csv("data/train.csv")

X = data.drop(columns=["Churn", "CustomerID"])
y = data["Churn"]

categorical_columns = X.select_dtypes(include=["object"]).columns
X[categorical_columns] = X[categorical_columns].fillna("Unknown")

# Recreate data split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# Load original baseline objects
baseline_model = joblib.load("models/random_forest_baseline.pkl")
baseline_preprocessor = joblib.load("models/churn_preprocessor.pkl")

# Load properly mitigated objects
mitigated_model = joblib.load(
    "models/random_forest_properly_mitigated.pkl"
)

mitigated_preprocessor = joblib.load(
    "models/properly_mitigated_preprocessor.pkl"
)

# Load numerical feature information
metadata = joblib.load("models/churn_metadata.pkl")
numerical_columns = metadata["numerical_columns"]

# Apply training-derived outlier bounds to test data
X_test_mitigated, _ = apply_outlier_mitigation(
    X_train, X_test, numerical_columns
)

# Baseline predictions
X_test_baseline_transformed = baseline_preprocessor.transform(X_test)
baseline_predictions = baseline_model.predict(X_test_baseline_transformed)

# Mitigated predictions
X_test_mitigated_transformed = mitigated_preprocessor.transform(
    X_test_mitigated
)
mitigated_predictions = mitigated_model.predict(
    X_test_mitigated_transformed
)

# Calculate metrics
baseline_metrics = calculate_performance_metrics(
    y_test, baseline_predictions
)

mitigated_metrics = calculate_performance_metrics(
    y_test, mitigated_predictions
)

# Calculate differences
changes = {
    metric: round(
        mitigated_metrics[metric] - baseline_metrics[metric], 4
    )
    for metric in baseline_metrics
}

# Mitigation decision
if (
    mitigated_metrics["F1_Score"] > baseline_metrics["F1_Score"]
    and mitigated_metrics["Recall"] >= baseline_metrics["Recall"]
):
    decision = "Accept Mitigation"
    reason = "F1 Score improved while maintaining Recall."
else:
    decision = "Reject Mitigation"
    reason = "Mitigation did not improve F1 Score while maintaining Recall."

# Save comparison
report = {
    "Baseline_Metrics": baseline_metrics,
    "Properly_Mitigated_Metrics": mitigated_metrics,
    "Performance_Changes": changes,
    "Decision": decision,
    "Reason": reason
}

with open(
    "reports/proper_outlier_mitigation_comparison.json", "w"
) as file:
    json.dump(report, file, indent=4)

print("\nBASELINE METRICS:")
print(baseline_metrics)

print("\nPROPERLY MITIGATED METRICS:")
print(mitigated_metrics)

print("\nPERFORMANCE CHANGES:")
print(changes)

print("\nFINAL DECISION:", decision)
print("Reason:", reason)

print("\nComparison report saved successfully!")
