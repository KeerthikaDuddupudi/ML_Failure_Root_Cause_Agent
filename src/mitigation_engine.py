
import pandas as pd


def generate_mitigation_recommendations(diagnosis_report):

    recommendations = []

    for _, row in diagnosis_report.iterrows():

        issue = row["Failure_Type"]
        features = row["Affected_Features"]

        # 1. Data Drift
        if issue == "Data Drift":

            priority = "High"

            action = (
                "Investigate changes in feature distributions. "
                "Validate incoming data and consider retraining "
                "if drift persists and model performance declines."
            )

        # 2. Missing Values
        elif issue == "Missing Values":

            priority = "High"

            action = (
                "Investigate missing-value patterns and identify "
                "the reason for missing data. Apply suitable "
                "imputation after validation."
            )

        # 3. Outliers
        elif issue == "Outliers":

            priority = "Medium"

            action = (
                "Investigate extreme values and determine whether "
                "they are errors or genuine observations. "
                "Consider capping only when justified."
            )

        # 4. Performance Degradation
        elif issue == "Performance Degradation":

            priority = "High"

            action = (
                "Investigate the decline in model performance. "
                "Check data quality, feature distributions, "
                "prediction errors and affected customer segments. "
                "Evaluate threshold adjustment or model retraining "
                "using validated data, then compare performance "
                "before and after mitigation."
            )

        else:

            priority = "Low"
            action = "Investigate the detected issue further."

        recommendations.append({
            "Detected_Issue": issue,
            "Affected_Features": features,
            "Priority": priority,
            "Recommended_Action": action
        })

    return pd.DataFrame(recommendations)
