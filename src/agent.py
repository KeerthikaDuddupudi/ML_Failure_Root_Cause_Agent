
import os
import json
import csv
from datetime import datetime

from src.monitoring_pipeline import run_monitoring_pipeline
from src.root_cause_diagnosis import diagnose_root_causes
from src.mitigation_engine import generate_mitigation_recommendations
from src.performance_monitoring import monitor_model_performance
from src.mitigation_validation import validate_mitigation


def save_monitoring_history(
    reports_dir,
    reference_data,
    current_data,
    diagnosis_report,
    recommendations,
    performance_results,
    mitigation_decision
):
    """
    Save one monitoring execution to historical CSV.
    Existing historical records are preserved.
    """

    history_path = os.path.join(
        reports_dir,
        "monitoring_history.csv"
    )

    history_record = {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "reference_rows": len(reference_data),
        "current_rows": len(current_data),
        "detected_issue_count": len(diagnosis_report),
        "recommendation_count": len(recommendations),
        "performance_status": (
            performance_results["performance_status"]
            if performance_results is not None
            else "Not Evaluated"
        ),
        "performance_metrics": (
            json.dumps(performance_results)
            if performance_results is not None
            else "Not Available"
        ),
        "mitigation_decision": mitigation_decision
    }

    fieldnames = list(history_record.keys())

    file_exists = (
        os.path.isfile(history_path)
        and os.path.getsize(history_path) > 0
    )

    with open(
        history_path,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(history_record)

    print("Historical monitoring record saved:", history_path)


def run_failure_analysis_agent(
    reference_data,
    current_data,
    numeric_columns,
    y_true=None,
    predictions=None,
    mitigated_predictions=None,
    reports_dir="reports",
    baseline_metrics_path=None
):

    print("\n========== ML FAILURE ANALYSIS AGENT ==========")

    os.makedirs(reports_dir, exist_ok=True)

    # ========================================================
    # STEP 1: MONITORING
    # ========================================================

    print("\nSTEP 1: Monitoring data...")

    monitoring_results = run_monitoring_pipeline(
        reference_data,
        current_data,
        numeric_columns
    )

    report_files = {
        "drift_report": "drift_report.csv",
        "missing_report": "missing_values_report.csv",
        "outlier_report": "outlier_report.csv"
    }

    for key, filename in report_files.items():

        monitoring_results[key].to_csv(
            os.path.join(reports_dir, filename),
            index=False
        )

    # ========================================================
    # STEP 2: PERFORMANCE MONITORING
    # ========================================================

    print("\nSTEP 2: Monitoring model performance...")

    performance_results = None

    if y_true is not None and predictions is not None:

        if baseline_metrics_path and os.path.isfile(
            baseline_metrics_path
        ):

            with open(baseline_metrics_path, "r") as file:
                baseline_metrics = json.load(file)

            performance_results = monitor_model_performance(
                y_true,
                predictions,
                baseline_metrics
            )

            with open(
                os.path.join(
                    reports_dir,
                    "performance_report.json"
                ),
                "w"
            ) as file:

                json.dump(
                    performance_results,
                    file,
                    indent=4
                )

            print(
                "Performance:",
                performance_results["performance_status"]
            )

        else:
            print(
                "Baseline metrics unavailable. "
                "Performance comparison skipped."
            )

    else:
        print(
            "Actual labels unavailable. "
            "Performance evaluation skipped."
        )

    # Remove stale report if performance was not evaluated

    performance_path = os.path.join(
        reports_dir,
        "performance_report.json"
    )

    if (
        performance_results is None
        and os.path.exists(performance_path)
    ):
        os.remove(performance_path)

    # ========================================================
    # STEP 3: ROOT-CAUSE DIAGNOSIS
    # ========================================================

    print("\nSTEP 3: Diagnosing root causes...")

    diagnosis_report = diagnose_root_causes(
        monitoring_results,
        performance_results
    )

    diagnosis_report.to_csv(
        os.path.join(
            reports_dir,
            "root_cause_diagnosis.csv"
        ),
        index=False
    )

    # ========================================================
    # STEP 4: MITIGATION RECOMMENDATIONS
    # ========================================================

    print("\nSTEP 4: Generating recommendations...")

    recommendations = generate_mitigation_recommendations(
        diagnosis_report
    )

    recommendations.to_csv(
        os.path.join(
            reports_dir,
            "mitigation_recommendations.csv"
        ),
        index=False
    )

    # ========================================================
    # STEP 5: MITIGATION VALIDATION
    # ========================================================

    print("\nSTEP 5: Mitigation validation...")

    validation_results = None

    mitigation_decision = "Not Evaluated"

    validation_path = os.path.join(
        reports_dir,
        "mitigation_validation.json"
    )

    if (
        y_true is not None
        and predictions is not None
        and mitigated_predictions is not None
    ):

        if (
            len(y_true) == len(predictions)
            and len(y_true) == len(mitigated_predictions)
        ):

            validation_results = validate_mitigation(
                y_true,
                predictions,
                mitigated_predictions
            )

            mitigation_decision = validation_results["decision"]

            with open(validation_path, "w") as file:

                json.dump(
                    validation_results,
                    file,
                    indent=4
                )

            print(
                "Mitigation decision:",
                mitigation_decision
            )

        else:

            print(
                "Validation skipped: prediction and label "
                "counts do not match."
            )

            if os.path.exists(validation_path):
                os.remove(validation_path)

    else:

        print(
            "Validation skipped: candidate predictions "
            "and actual labels are required."
        )

        if os.path.exists(validation_path):
            os.remove(validation_path)

    # ========================================================
    # STEP 6: SAVE HISTORICAL MONITORING
    # ========================================================

    print("\nSTEP 6: Saving monitoring history...")

    save_monitoring_history(
        reports_dir=reports_dir,
        reference_data=reference_data,
        current_data=current_data,
        diagnosis_report=diagnosis_report,
        recommendations=recommendations,
        performance_results=performance_results,
        mitigation_decision=mitigation_decision
    )

    # ========================================================
    # STEP 7: FINAL REPORT
    # ========================================================

    performance_status = (
        performance_results["performance_status"]
        if performance_results is not None
        else "Not Evaluated"
    )

    final_report = {
        "performance_status": performance_status,
        "mitigation_decision": mitigation_decision,
        "mitigation_validation": validation_results,
        "detected_issue_count": int(len(diagnosis_report)),
        "recommendation_count": int(len(recommendations))
    }

    with open(
        os.path.join(
            reports_dir,
            "final_agent_report.json"
        ),
        "w"
    ) as file:

        json.dump(
            final_report,
            file,
            indent=4
        )

    print("\n========== ANALYSIS COMPLETED ==========")

    print(final_report)

    print("Reports saved in:", reports_dir)

    return {
        "monitoring": monitoring_results,
        "performance": performance_results,
        "diagnosis": diagnosis_report,
        "recommendations": recommendations,
        "validation": validation_results,
        "final_decision": mitigation_decision
    }
