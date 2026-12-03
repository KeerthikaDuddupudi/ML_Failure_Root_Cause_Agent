
import pandas as pd


def detect_missing_values(data):
    """
    Detect missing values in each feature.
    """

    results = []

    for feature in data.columns:

        missing_count = data[feature].isnull().sum()

        missing_percentage = (
            missing_count / len(data)
        ) * 100

        if missing_count > 0:
            status = "Missing Values Detected"
        else:
            status = "No Missing Values"

        results.append({
            "Feature": feature,
            "Missing_Count": int(missing_count),
            "Missing_Percentage": round(missing_percentage, 2),
            "Status": status
        })

    return pd.DataFrame(results)
