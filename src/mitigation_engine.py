
import pandas as pd


def generate_mitigation_recommendations(diagnosis_report):
    recommendations = []

    actions = {
        "Data Drift": (
            "High",
            "Investigate changes in feature distributions. Check data "
            "sources, collection processes and incoming data quality. "
            "If drift persists, evaluate model performance using actual "
            "labels before considering retraining."
        ),
        "Missing Values": (
            "High",
            "Investigate why values are missing. Check whether missingness "
            "is random or systematic. Select a suitable imputation strategy "
            "and validate it before using the modified data."
        ),
        "Outliers": (
            "Medium",
            "Investigate extreme values to determine whether they are "
            "data errors or genuine observations. Consider capping only "
            "when justified and validate the candidate data or model."
        ),
        "Performance Degradation": (
            "High",
            "Investigate prediction errors, data quality, feature drift "
            "and affected segments. Evaluate threshold changes or retraining "
            "using validated labelled data. Compare candidate performance "
            "against the original model before deployment."
        )
    }

    for _, row in diagnosis_report.iterrows():
        issue = row["Failure_Type"]
        priority, action = actions.get(
            issue,
            ("Low", "Investigate the detected issue further.")
        )

        recommendations.append({
            "Detected_Issue": issue,
            "Affected_Features": row["Affected_Features"],
            "Priority": priority,
            "Recommended_Action": action
        })

    return pd.DataFrame(
        recommendations,
        columns=[
            "Detected_Issue",
            "Affected_Features",
            "Priority",
            "Recommended_Action"
        ]
    )
