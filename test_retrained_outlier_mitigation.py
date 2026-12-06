
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from src.outlier_mitigation import apply_outlier_mitigation
from src.performance_monitoring import calculate_performance_metrics

# 1. Load dataset
data = pd.read_csv("data/train.csv")

X = data.drop(columns=["Churn", "CustomerID"])
y = data["Churn"]

# 2. Handle categorical missing values
categorical_columns = X.select_dtypes(include=["object"]).columns
X[categorical_columns] = X[categorical_columns].fillna("Unknown")

# 3. Recreate the original train-validation-test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# 4. Load saved preprocessing object
preprocessor = joblib.load("models/churn_preprocessor.pkl")

metadata = joblib.load("models/churn_metadata.pkl")
numerical_columns = metadata["numerical_columns"]

# 5. Apply outlier mitigation to training and testing data
print("\nApplying outlier mitigation...")

X_train_mitigated, train_report = apply_outlier_mitigation(
    X_train, X_train, numerical_columns
)

X_test_mitigated, test_report = apply_outlier_mitigation(
    X_train, X_test, numerical_columns
)

print("\nTRAINING OUTLIER REPORT:")
print(train_report.to_string(index=False))

print("\nTESTING OUTLIER REPORT:")
print(test_report.to_string(index=False))

# 6. Transform the mitigated datasets
X_train_transformed = preprocessor.transform(X_train_mitigated)
X_test_transformed = preprocessor.transform(X_test_mitigated)

# 7. Train a new Random Forest model
print("\nTraining a new Random Forest model...")

new_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

new_model.fit(X_train_transformed, y_train)

# 8. Generate predictions
new_predictions = new_model.predict(X_test_transformed)

# 9. Calculate performance
new_metrics = calculate_performance_metrics(
    y_test, new_predictions
)

print("\nRETRAINED MODEL PERFORMANCE:")
print(new_metrics)

# 10. Save the retrained model
joblib.dump(
    new_model,
    "models/random_forest_outlier_mitigated.pkl"
)

print("\nRetrained model saved successfully!")
