
import pandas as pd

from src.mitigation_engine import generate_mitigation_recommendations

# Load diagnosis report
diagnosis = pd.read_csv(
    "reports/root_cause_diagnosis.csv"
)

# Generate recommendations
recommendations = generate_mitigation_recommendations(
    diagnosis
)

print("\nMITIGATION RECOMMENDATIONS:")
print(recommendations.to_string(index=False))

# Save recommendations
recommendations.to_csv(
    "reports/mitigation_recommendations.csv",
    index=False
)

print("\nRecommendations saved successfully!")
