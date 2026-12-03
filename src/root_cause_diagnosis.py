
import pandas as pd


def diagnose_root_causes(monitoring_results, performance_results=None):

    findings = []

    drift_report = monitoring_results["drift_report"]
    missing_report = monitoring_results["missing_report"]
    outlier_report = monitoring_results["outlier_report"]

    # 1. Diagnose data drift
    drifted_features = drift_report[
        drift_report["Drift_Status"].isin(
            ["Significant Drift", "Moderate Drift"]
        )
    ]

    if not drifted_features.empty:

        findings.append({
            "Failure_Type": "Data Drift",
            "Status": "Detected",
            "Affected_Features": ", ".join(
                drifted_features["Feature"]
            ),
            "Details": (
                f"{len(drifted_features)} drifted features detected"
            )
        })

    # 2. Diagnose missing values
    missing_features = missing_report[
        missing_report["Missing_Count"] > 0
    ]

    if not missing_features.empty:

        total_missing = missing_features["Missing_Count"].sum()

        findings.append({
            "Failure_Type": "Missing Values",
            "Status": "Detected",
            "Affected_Features": ", ".join(
                missing_features["Feature"]
            ),
            "Details": f"{total_missing} missing values detected"
        })

    # 3. Diagnose outliers
    outlier_features = outlier_report[
        outlier_report["Outlier_Count"] > 0
    ]

    if not outlier_features.empty:

        total_outliers = outlier_features["Outlier_Count"].sum()

        findings.append({
            "Failure_Type": "Outliers",
            "Status": "Detected",
            "Affected_Features": ", ".join(
                outlier_features["Feature"]
            ),
            "Details": (
                f"{total_outliers} outlier records counted across features"
            )
        })

    # 4. Diagnose model performance degradation
    if performance_results is not None:

        performance_status = performance_results.get(
            "performance_status"
        )

        if performance_status == "Performance Degradation":

            changes = performance_results["performance_changes"]

            degraded_metrics = [
                metric
                for metric, change in changes.items()
                if change < -0.01
            ]

            if degraded_metrics:

                findings.append({
                    "Failure_Type": "Performance Degradation",
                    "Status": "Detected",
                    "Affected_Features": "Model-level performance",
                    "Details": (
                        "Performance declined in metrics: "
                        + ", ".join(degraded_metrics)
                    )
                })

    # Return diagnosis report
    columns = [
        "Failure_Type",
        "Status",
        "Affected_Features",
        "Details"
    ]

    return pd.DataFrame(findings, columns=columns)
