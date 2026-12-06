
import numpy as np
import pandas as pd


def detect_outliers(reference_data, current_data, numeric_columns):
    results = []

    for feature in numeric_columns:
        if feature not in reference_data or feature not in current_data:
            continue

        reference_values = pd.to_numeric(
            reference_data[feature], errors="coerce"
        ).dropna()

        current_values = pd.to_numeric(
            current_data[feature], errors="coerce"
        )

        if reference_values.empty:
            continue

        q1 = reference_values.quantile(0.25)
        q3 = reference_values.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (
            (current_values < lower_bound) |
            (current_values > upper_bound)
        )

        outlier_count = int(outlier_mask.sum())
        valid_count = int(current_values.notna().sum())

        percentage = (
            (outlier_count / valid_count) * 100
            if valid_count else 0
        )

        results.append({
            "Feature": feature,
            "Lower_Bound": round(float(lower_bound), 4),
            "Upper_Bound": round(float(upper_bound), 4),
            "Outlier_Count": outlier_count,
            "Outlier_Percentage": round(percentage, 2)
        })

    return pd.DataFrame(
        results,
        columns=[
            "Feature", "Lower_Bound", "Upper_Bound",
            "Outlier_Count", "Outlier_Percentage"
        ]
    )
