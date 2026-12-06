
import pandas as pd


def diagnose_root_causes(
    monitoring_results,
    performance_results=None
):
    findings = []

    drift_report = monitoring_results["drift_report"]
    missing_report = monitoring_results["missing_report"]
    outlier_report = monitoring_results["outlier_report"]

    # Data drift
    if not drift_report.empty:
        drifted = drift_report[
            drift_report["Drift_Status"].isin(
                ["Significant Drift", "Moderate Drift"]
            )
        ]

        if not drifted.empty:
            findings.append({
                "Failure_Type": "Data Drift",
                "Status": "Detected",
                "Affected_Features": ", ".join(
                    drifted["Feature"].astype(str)
                ),
                "Details": (
                    f"{len(drifted)} features show moderate or "
                    "significant distribution changes. Drift alone "
                    "does not prove model performance degradation."
                )
            })

    # Missing values
    if not missing_report.empty:
        missing = missing_report[
            missing_report["Missing_Count"] > 0
        ]

        if not missing.empty:
            findings.append({
                "Failure_Type": "Missing Values",
                "Status": "Detected",
                "Affected_Features": ", ".join(
                    missing["Feature"].astype(str)
                ),
                "Details": (
                    f"{int(missing['Missing_Count'].sum())} missing "
                    "values were detected in the current dataset."
                )
            })

    # Outliers
    if not outlier_report.empty:
        outliers = outlier_report[
            outlier_report["Outlier_Count"] > 0
        ]

        if not outliers.empty:
            findings.append({
                "Failure_Type": "Outliers",
                "Status": "Detected",
                "Affected_Features": ", ".join(
                    outliers["Feature"].astype(str)
                ),
                "Details": (
                    f"{int(outliers['Outlier_Count'].sum())} "
                    "feature-level outlier observations were detected. "
                    "An observation may be counted in more than one feature."
                )
            })

    # Performance
    if performance_results:
        status = performance_results.get("performance_status")

        if status == "Performance Degradation":
            degraded = performance_results.get(
                "degraded_metrics", []
            )

            findings.append({
                "Failure_Type": "Performance Degradation",
                "Status": "Detected",
                "Affected_Features": "Model-level performance",
                "Details": (
                    "Performance declined beyond the configured "
                    "threshold in: " + ", ".join(degraded)
                )
            })

    columns = [
        "Failure_Type",
        "Status",
        "Affected_Features",
        "Details"
    ]

    return pd.DataFrame(findings, columns=columns)
