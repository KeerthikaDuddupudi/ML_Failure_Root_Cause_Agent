
import pandas as pd


def detect_outliers(reference_data, current_data, numeric_columns):

    results = []

    for feature in numeric_columns:

        # Calculate boundaries from reference data
        Q1 = reference_data[feature].quantile(0.25)
        Q3 = reference_data[feature].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Detect outliers in current data
        outliers = current_data[
            (current_data[feature] < lower_bound) |
            (current_data[feature] > upper_bound)
        ]

        outlier_count = len(outliers)

        outlier_percentage = (
            outlier_count / len(current_data)
        ) * 100

        results.append({
            "Feature": feature,
            "Lower_Bound": round(lower_bound, 2),
            "Upper_Bound": round(upper_bound, 2),
            "Outlier_Count": outlier_count,
            "Outlier_Percentage": round(outlier_percentage, 2)
        })

    return pd.DataFrame(results)
