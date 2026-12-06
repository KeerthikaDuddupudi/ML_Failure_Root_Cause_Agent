
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from src.agent import run_failure_analysis_agent
from src.outlier_mitigation import apply_outlier_mitigation

# 1. Create reports folder
os.makedirs("reports", exist_ok=True)

# 2. Load training dataset
data = pd.read_csv("data/train.csv")

# 3. Separate features and target
X = data.drop(columns=["Churn", "CustomerID"])
y = data["Churn"].astype(int)

# 4. Load metadata
metadata = joblib.load("models/churn_metadata.pkl")

numerical_columns = metadata["numerical_columns"]

# 5. Recreate original train-validation-test split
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

# 6. Load baseline model and preprocessor
baseline_preprocessor = joblib.load(
    "models/churn_preprocessor.pkl"
)

baseline_model = joblib.load(
    "models/random_forest_baseline.pkl"
)

# 7. Load properly mitigated model and preprocessor
mitigated_preprocessor = joblib.load(
    "models/properly_mitigated_preprocessor.pkl"
)

mitigated_model = joblib.load(
    "models/random_forest_properly_mitigated.pkl"
)

# 8. Generate baseline predictions
print("\nGenerating baseline predictions...")

X_test_baseline_transformed = baseline_preprocessor.transform(
    X_test
)

baseline_predictions = baseline_model.predict(
    X_test_baseline_transformed
)

# 9. Apply outlier mitigation to evaluation data
print("\nApplying outlier mitigation...")

X_test_mitigated, outlier_report = apply_outlier_mitigation(
    X_train,
    X_test,
    numerical_columns
)

print("\nOUTLIER MITIGATION REPORT:")
print(outlier_report.to_string(index=False))

# 10. Generate mitigated model predictions
print("\nGenerating mitigated model predictions...")

X_test_mitigated_transformed = mitigated_preprocessor.transform(
    X_test_mitigated
)

mitigated_predictions = mitigated_model.predict(
    X_test_mitigated_transformed
)

print("\nActual labels:", len(y_test))
print("Baseline predictions:", len(baseline_predictions))
print("Mitigated predictions:", len(mitigated_predictions))

# 11. Load monitoring datasets
reference_data = pd.read_csv("data/train.csv")
current_data = pd.read_csv("data/test.csv")

# 12. Run complete failure analysis agent
print("\nStarting ML Failure Analysis Agent...")

results = run_failure_analysis_agent(
    reference_data=reference_data,
    current_data=current_data,
    numeric_columns=numerical_columns,
    y_true=y_test,
    predictions=baseline_predictions,
    mitigated_predictions=mitigated_predictions
)

# 13. Display final results
print("\n========== FINAL RESULTS ==========")

print("\nMODEL PERFORMANCE:")
print(results["performance"])

print("\nROOT-CAUSE REPORT:")
print(results["diagnosis"].to_string(index=False))

print("\nMITIGATION RECOMMENDATIONS:")
print(results["recommendations"].to_string(index=False))

print("\nMITIGATION VALIDATION:")
print(results["validation"])

print("\nFINAL MITIGATION DECISION:")
print(results["final_decision"])

print("\nAll reports saved in the reports folder!")
