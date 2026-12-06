
import joblib
import json

model = joblib.load("models/random_forest_baseline.pkl")
preprocessor = joblib.load("models/churn_preprocessor.pkl")
metadata = joblib.load("models/churn_metadata.pkl")

print("\nMODEL INFORMATION")
print(model)

print("\nPREPROCESSOR INFORMATION")
print(preprocessor)

print("\nMETADATA")
print(metadata)

print("\nEXPECTED FEATURES")
if hasattr(model, "feature_names_in_"):
    print(model.feature_names_in_)
else:
    print("Feature names not available")

print("\nBASELINE METRICS")
with open("models/baseline_metrics.json", "r") as file:
    print(json.load(file))
