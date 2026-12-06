
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from src.performance_monitoring import calculate_performance_metrics
from src.outlier_mitigation import apply_outlier_mitigation

# 1. Load dataset
data = pd.read_csv("data/train.csv")

X = data.drop(columns=["Churn", "CustomerID"])
y = data["Churn"]

# Handle categorical missing values
categorical_columns = X.select_dtypes(include=["object"]).columns
X[categorical_columns] = X[categorical_columns].fillna("Unknown")

# 2. Recreate original data split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# 3. Load preprocessing object, metadata and models
preprocessor = joblib.load("models/churn_preprocessor.pkl")

metadata = joblib.load("models/churn_metadata.pkl")
numerical_columns = metadata["numerical_columns"]

baseline_model = joblib.load("models/random_forest_baseline.pkl")

mitigated_model = joblib.load(
    "models/random_forest_outlier_mitigated.pkl"
)

# 4. Transform original test data for baseline model
X_test_transformed = preprocessor.transform(X_test)

# 5. Apply training-derived outlier bounds to test data
print("\nApplying outlier mitigation to test data...")

X_test_mitigated, mitigation_report = apply_outlier_mitigation(
    X_train, X_test, numerical_columns
)

print("\nTEST OUTLIER MITIGATION REPORT:")
print(mitigation_report.to_string(index=False))

# 6. Transform mitigated test data
X_test_mitigated_transformed = preprocessor.transform(
    X_test_mitigated
)

# 7. Generate predictions
baseline_predictions = baseline_model.predict(
    X_test_transformed
)

mitigated_predictions = mitigated_model.predict(
    X_test_mitigated_transformed
)

# 8. Calculate performance metrics
baseline_metrics = calculate_performance_metrics(
    y_test, baseline_predictions
)

mitigated_metrics = calculate_performance_metrics(
    y_test, mitigated_predictions
)

# 9. Compare performance
changes = {
    metric: round(
        mitigated_metrics[metric] - baseline_metrics[metric], 4
    )
    for metric in baseline_metrics
}

# 10. Decide whether mitigation is accepted
if (
    mitigated_metrics["F1_Score"] > baseline_metrics["F1_Score"]
    and mitigated_metrics["Recall"] >= baseline_metrics["Recall"]
):
    decision = "Accept Mitigation"
    reason = "F1 Score improved while maintaining Recall."
else:
    decision = "Reject Mitigation"
    reason = "Mitigation did not improve F1 Score while maintaining Recall."

# 11. Create final report
report = {
    "Baseline_Metrics": baseline_metrics,
    "Mitigated_Model_Metrics": mitigated_metrics,
    "Performance_Changes": changes,
    "Mitigation_Decision": decision,
    "Reason": reason
}

# 12. Save report
with open("reports/mitigation_model_comparison.json", "w") as file:
    json.dump(report, file, indent=4)

# 13. Display results
print("\nBASELINE MODEL:")
print(baseline_metrics)

print("\nMITIGATED MODEL:")
print(mitigated_metrics)

print("\nPERFORMANCE CHANGES:")
print(changes)

print("\nFINAL MITIGATION DECISION:")
print(decision)

print("\nREASON:")
print(reason)

print("\nComparison report saved successfully!")
