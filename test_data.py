
import pandas as pd

# Load test dataset
df = pd.read_csv("data/test.csv")

print("Dataset loaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())
