
import pandas as pd

# Load training dataset
data = pd.read_csv("data/train.csv")

# Check target distribution
print("Churn distribution:")
print(data["Churn"].value_counts())

print("\nChurn percentage:")
print(data["Churn"].value_counts(normalize=True) * 100)

print("\nUnique target values:")
print(data["Churn"].unique())
