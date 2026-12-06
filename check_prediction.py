
import os
import json
import joblib
import pandas as pd

# Project paths
PROJECT_DIR = "projects/Customer_Churn_Prediction_c918ebc0"
DATA_PATH = os.path.join(PROJECT_DIR, "data", "current_data.csv")

MODEL_PATH = "models/random_forest_baseline.pkl"
PREPROCESSOR_PATH = "models/churn_preprocessor.pkl"
METADATA_PATH = "models/churn_metadata.pkl"

REPORTS_DIR = os.path.join(PROJECT_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

# Load dataset
data = pd.read_csv(DATA_PATH)
print("Current dataset shape:", data.shape)

# Load saved artifacts
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

with open(METADATA_PATH, "rb") as file:
    metadata = joblib.load(file)

feature_columns = metadata["feature_columns"]

# Validate required features
missing_columns = [
    col for col in feature_columns if col not in data.columns
]

if missing_columns:
    raise ValueError(f"Missing required features: {missing_columns}")

# Select features in the exact training order
X = data[feature_columns].copy()

# Preprocess and predict
X_processed = preprocessor.transform(X)
predictions = model.predict(X_processed)

# Get probability of Churn = 1, if available
if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(X_processed)
    classes = list(model.classes_)

    if 1 in classes:
        churn_probability = probabilities[:, classes.index(1)]
    else:
        churn_probability = [None] * len(predictions)
else:
    churn_probability = [None] * len(predictions)

# Save predictions
results = pd.DataFrame({
    "Prediction": predictions,
    "Churn_Probability": churn_probability
})

output_path = os.path.join(REPORTS_DIR, "predictions.csv")
results.to_csv(output_path, index=False)

# Display results
print("\nPrediction completed successfully!")
print("Total predictions:", len(predictions))

print("\nPrediction distribution:")
print(results["Prediction"].value_counts())

print("\nAverage churn probability:")
if results["Churn_Probability"].notna().any():
    print(results["Churn_Probability"].mean())

print("\nSample predictions:")
print(results.head(10))

print("\nPredictions saved to:", output_path)
