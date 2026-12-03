
import pandas as pd
import joblib
import json
from src.performance_monitoring import calculate_performance_metrics

from sklearn.model_selection import train_test_split

# 1. Load original labelled dataset
df = pd.read_csv("data/train.csv")

# 2. Remove customer identifier
df = df.drop(columns=["CustomerID"], errors="ignore")

# 3. Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

# 4. Clean categorical columns
cat_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

for col in cat_cols:
    X[col] = X[col].fillna("Missing").astype(str)

# 5. Recreate original training and temporary split
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 6. Recreate original validation and test split
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# 7. Load saved preprocessing pipeline
preprocessor = joblib.load(
    "models/churn_preprocessor.pkl"
)

# 8. Transform test features
X_test_processed = preprocessor.transform(X_test)

# 9. Load saved Random Forest
model = joblib.load(
    "models/random_forest_baseline.pkl"
)

# 10. Generate predictions
predictions = model.predict(X_test_processed)

print("Original evaluation split recreated!")

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)

print("\nActual labels:", len(y_test))
print("Predictions:", len(predictions))
# Calculate baseline performance
baseline_metrics = calculate_performance_metrics(
    y_test,
    predictions
)

print("\nBASELINE MODEL PERFORMANCE:")

for metric, value in baseline_metrics.items():
    print(f"{metric}: {value}")

# Save baseline metrics
with open("models/baseline_metrics.json", "w") as file:
    json.dump(baseline_metrics, file, indent=4)

print("\nBaseline metrics saved successfully!")
