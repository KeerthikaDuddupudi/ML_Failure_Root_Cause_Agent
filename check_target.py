
import pandas as pd

train_data = pd.read_csv("data/train.csv")

print("Training dataset shape:", train_data.shape)

print("\nTraining dataset columns:")
print(train_data.columns.tolist())

print("\nTarget column available:")
print("Churn" in train_data.columns)

