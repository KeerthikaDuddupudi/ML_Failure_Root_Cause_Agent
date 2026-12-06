
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from src.outlier_mitigation import apply_outlier_mitigation
from src.performance_monitoring import calculate_performance_metrics
from src.mitigation_validation import validate_mitigation

# 1. Load dataset
data = pd.read_csv("data/train.csv")

# 2. Separate features and target
X = data.drop(columns=["Churn", "CustomerID"])
y = data["Churn"].astype(int)

# 3. Load metadata
metadata = joblib.load("models/churn_metadata.pkl")

numerical_columns = metadata["numerical_columns"]
categorical_columns = metadata["categorical_columns"]

# 4. Prepare categorical columns
X[categorical_columns] = (
    X[categorical_columns]
    .fillna("Missing")
    .astype(str)
)

# 5. Recreate original evaluation split
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# 6. Load saved model and preprocessor
preprocessor = joblib.load("models/churn_preprocessor.pkl")
model = joblib.load("models/random_forest_baseline.pkl")

# 7. Generate original predictions
X_test_transformed = preprocessor.transform(X_test)
original_predictions = model.predict(X_test_transformed)

# 8. Apply outlier mitigation
print("\nApplying outlier mitigation to evaluation data...")

mitigated_X_test, mitigation_report = apply_outlier_mitigation(
    X_train,
    X_test,
    numerical_columns
)

print("\nEVALUATION OUTLIER MITIGATION REPORT:")
print(mitigation_report.to_string(index=False))

# 9. Generate predictions after capping
mitigated_X_test_transformed = preprocessor.transform(mitigated_X_test)

mitigated_predictions = model.predict(
    mitigated_X_test_transformed
)

# 10. Calculate original performance
original_metrics = calculate_performance_metrics(
    y_test,
    original_predictions
)

# 11. Calculate mitigated performance
mitigated_metrics = calculate_performance_metrics(
    y_test,
    mitigated_predictions
)

# 12. Display performance comparison
print("\nORIGINAL MODEL PERFORMANCE:")
print(original_metrics)

print("\nPERFORMANCE AFTER OUTLIER MITIGATION:")
print(mitigated_metrics)

# 13. Validate mitigation
validation_results = validate_mitigation(
    y_true=y_test,
    original_predictions=original_predictions,
    mitigated_predictions=mitigated_predictions
)

print("\nMITIGATION VALIDATION RESULTS:")
print(validation_results)

# 14. Save reports
import os
import json

os.makedirs("reports", exist_ok=True)

mitigation_report.to_csv(
    "reports/evaluation_outlier_mitigation.csv",
    index=False
)


with open("reports/outlier_performance_comparison.json", "w") as file:
    json.dump({
        "original_metrics": original_metrics,
        "mitigated_metrics": mitigated_metrics,
        "validation": validation_results
    }, file, indent=4)

print("\nOutlier performance comparison saved successfully!")
