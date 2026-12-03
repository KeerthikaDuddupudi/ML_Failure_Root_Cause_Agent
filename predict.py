
import pandas as pd
import joblib

# 1. Load dataset
df = pd.read_csv("data/test.csv")

# 2. Load saved model and preprocessor
model = joblib.load("models/random_forest_baseline.pkl")
preprocessor = joblib.load("models/churn_preprocessor.pkl")
metadata = joblib.load("models/churn_metadata.pkl")

# 3. Select the 19 expected features
X = df[metadata["feature_columns"]]

# 4. Apply preprocessing
X_processed = preprocessor.transform(X)

# 5. Predict customer churn
predictions = model.predict(X_processed)

# 6. Add predictions to dataset
df["Predicted_Churn"] = predictions

# 7. Display results
print("Predictions completed!")
print("\nFirst 10 predictions:")
print(df[["CustomerID", "Predicted_Churn"]].head(10))

print("\nPrediction distribution:")
print(df["Predicted_Churn"].value_counts())

# 8. Save predictions
df.to_csv("reports/predictions.csv", index=False)

print("\nPredictions saved successfully!")
