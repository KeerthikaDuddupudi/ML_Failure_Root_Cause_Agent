
import pandas as pd


def apply_outlier_mitigation(
    reference_data,
    current_data,
    numeric_columns
):
    mitigated_data = current_data.copy()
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

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        before = (
            (current_values < lower) |
            (current_values > upper)
        ).sum()

        mitigated_data[feature] = current_values.clip(
            lower=lower,
            upper=upper
        )

        after_values = mitigated_data[feature]

        after = (
            (after_values < lower) |
            (after_values > upper)
        ).sum()

        results.append({
            "Feature": feature,
            "Lower_Bound": round(float(lower), 4),
            "Upper_Bound": round(float(upper), 4),
            "Outliers_Before": int(before),
            "Outliers_After": int(after),
            "Records_Capped": int(before - after)
        })

    return mitigated_data, pd.DataFrame(results)
