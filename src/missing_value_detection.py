
import pandas as pd


def detect_missing_values(data):
    results = []
    total_rows = len(data)

    for feature in data.columns:
        missing_count = int(data[feature].isna().sum())

        missing_percentage = (
            (missing_count / total_rows) * 100
            if total_rows else 0
        )

        results.append({
            "Feature": feature,
            "Missing_Count": missing_count,
            "Missing_Percentage": round(missing_percentage, 2),
            "Status": (
                "Missing Values Detected"
                if missing_count > 0
                else "No Missing Values"
            )
        })

    return pd.DataFrame(results)
