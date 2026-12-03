
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from src.agent import run_failure_analysis_agent

# 1. Create reports folder
os.makedirs("reports", exist_ok=True)

# 2. Load dataset
data = pd.read_csv("data/train.csv")

# 3. Separate features and target
X = data.drop(columns=["Churn", "CustomerID"])
y = data["Churn"].astype(int)

# 4. Load metadata
metadata = joblib.load("models/churn_metadata.pkl")

numerical_columns = metadata["numerical_columns"]
categorical_columns = metadata["categorical_columns"]

# 5. Prepare categorical columns
X[categorical_columns] = (
    X[categorical_columns]
    .fillna("Missing")
    .astype(str)
)

# 6. Recreate original evaluation split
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

# 7. Load saved model and preprocessor
preprocessor = joblib.load("models/churn_preprocessor.pkl")
model = joblib.load("models/random_forest_baseline.pkl")

# 8. Generate original predictions
X_test_transformed = preprocessor.transform(X_test)
predictions = model.predict(X_test_transformed)

# 9. Simulate performance degradation
degraded_predictions = np.random.RandomState(42).permutation(
    predictions
)

# 10. Load monitoring datasets
reference_data = pd.read_csv("data/train.csv")
current_data = pd.read_csv("data/test.csv")

# 11. Run complete agent
results = run_failure_analysis_agent(
    reference_data=reference_data,
    current_data=current_data,
    numeric_columns=numerical_columns,
    y_true=y_test,
    predictions=degraded_predictions,
    mitigated_predictions=predictions
)

# 12. Display performance results
print("\nSIMULATED DEGRADATION TEST RESULT:")
print(results["performance"]["performance_status"])

# 13. Display root-cause report
print("\nFINAL ROOT-CAUSE REPORT:")
print(results["diagnosis"].to_string(index=False))

# 14. Display recommendations
print("\nFINAL MITIGATION RECOMMENDATIONS:")
print(results["recommendations"].to_string(index=False))

# 15. Display mitigation validation
print("\nFINAL MITIGATION VALIDATION:")
print(results["validation"])

print("\nAll reports saved successfully!")
