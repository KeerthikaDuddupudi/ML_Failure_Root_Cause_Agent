
import pandas as pd

train_data = pd.read_csv("data/train.csv")
test_data = pd.read_csv("data/test.csv")

print("Training columns:")
print(train_data.columns.tolist())

print("\nTest columns:")
print(test_data.columns.tolist())

print("\nDoes test.csv contain actual churn labels?")
print("Churn" in test_data.columns)
