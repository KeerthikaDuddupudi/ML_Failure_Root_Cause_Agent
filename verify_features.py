
import pandas as pd
import joblib

# Load dataset
df = pd.read_csv("data/test.csv")

# Load metadata
metadata = joblib.load("models/churn_metadata.pkl")

expected_features = metadata["feature_columns"]

# Remove CustomerID by selecting only expected features
X = df[expected_features]

print("Expected features:", len(expected_features))
print("Selected features:", X.shape[1])

print("\nMissing features:")
print(set(expected_features) - set(df.columns))

print("\nExtra dataset columns:")
print(set(df.columns) - set(expected_features))

print("\nFeature compatibility verified!")
