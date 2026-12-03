
import joblib

# Load trained model
model = joblib.load("models/random_forest_baseline.pkl")

# Load preprocessing pipeline
preprocessor = joblib.load("models/churn_preprocessor.pkl")

# Load dataset metadata
metadata = joblib.load("models/churn_metadata.pkl")

print("All files loaded successfully!")

print("\nModel:", type(model))
print("Preprocessor:", type(preprocessor))
print("Metadata:", metadata)
