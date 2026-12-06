
import pandas as pd


def apply_outlier_mitigation(
    reference_data,
    current_data,
    numeric_columns
):
    """
    Apply IQR-based capping to extreme values.

    Bounds are calculated from reference data and
    applied to current data.
    """

    mitigated_data = current_data.copy()
    mitigation_results = []

    for feature in numeric_columns:

        # Calculate IQR bounds using reference data
        Q1 = reference_data[feature].quantile(0.25)
        Q3 = reference_data[feature].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Count outliers before mitigation
        outliers_before = (
            (current_data[feature] < lower_bound) |
            (current_data[feature] > upper_bound)
        ).sum()

        # Apply capping
        mitigated_data[feature] = (
            current_data[feature]
            .clip(lower=lower_bound, upper=upper_bound)
        )

        # Count outliers after mitigation
        outliers_after = (
            (mitigated_data[feature] < lower_bound) |
            (mitigated_data[feature] > upper_bound)
        ).sum()

        mitigation_results.append({
            "Feature": feature,
            "Lower_Bound": lower_bound,
            "Upper_Bound": upper_bound,
            "Outliers_Before": int(outliers_before),
            "Outliers_After": int(outliers_after),
            "Records_Capped": int(outliers_before - outliers_after)
        })

    mitigation_report = pd.DataFrame(mitigation_results)

    return mitigated_data, mitigation_report
