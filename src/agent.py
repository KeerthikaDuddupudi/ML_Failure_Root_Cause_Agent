
import pandas as pd
import json
import os

from src.monitoring_pipeline import run_monitoring_pipeline
from src.root_cause_diagnosis import diagnose_root_causes
from src.mitigation_engine import generate_mitigation_recommendations
from src.performance_monitoring import monitor_model_performance
from src.mitigation_validation import validate_mitigation


def run_failure_analysis_agent(
    reference_data,
    current_data,
    numeric_columns,
    y_true,
    predictions,
    mitigated_predictions=None
):

    print("\n========== ML FAILURE ANALYSIS AGENT ==========")

    # Create reports folder
    os.makedirs("reports", exist_ok=True)

    # 1. Run monitoring
    print("\nSTEP 1: Running monitoring...")

    monitoring_results = run_monitoring_pipeline(
        reference_data,
        current_data,
        numeric_columns
    )

    # 2. Monitor model performance
    print("\nSTEP 2: Monitoring model performance...")

    with open("models/baseline_metrics.json", "r") as file:
        baseline_metrics = json.load(file)

    performance_results = monitor_model_performance(
        y_true,
        predictions,
        baseline_metrics
    )

    print("\nMODEL PERFORMANCE RESULTS:")
    print(performance_results)

    # 3. Diagnose detected issues
    print("\nSTEP 3: Diagnosing root causes...")

    diagnosis_report = diagnose_root_causes(
        monitoring_results,
        performance_results
    )

    # 4. Generate mitigation recommendations
    print("\nSTEP 4: Generating mitigation recommendations...")

    recommendations = generate_mitigation_recommendations(
        diagnosis_report
    )

    # 5. Validate mitigation if candidate predictions are provided
    validation_results = None

    if mitigated_predictions is not None:

        print("\nSTEP 5: Validating mitigation...")

        validation_results = validate_mitigation(
            y_true,
            predictions,
            mitigated_predictions
        )

        print("\nMITIGATION VALIDATION RESULTS:")
        print(validation_results)

        # Save validation report
        with open("reports/mitigation_validation.json", "w") as file:
            json.dump(validation_results, file, indent=4)

    # 6. Save monitoring reports
    monitoring_results["drift_report"].to_csv(
        "reports/drift_report.csv", index=False
    )

    monitoring_results["missing_report"].to_csv(
        "reports/missing_values_report.csv", index=False
    )

    monitoring_results["outlier_report"].to_csv(
        "reports/outlier_report.csv", index=False
    )

    # Save diagnosis report
    diagnosis_report.to_csv(
        "reports/root_cause_diagnosis.csv", index=False
    )

    # Save mitigation recommendations
    recommendations.to_csv(
        "reports/mitigation_recommendations.csv", index=False
    )

    # Save performance report
    with open("reports/performance_report.json", "w") as file:
        json.dump(performance_results, file, indent=4)

    print("\n========== ANALYSIS COMPLETED ==========")

    return {
        "monitoring": monitoring_results,
        "performance": performance_results,
        "diagnosis": diagnosis_report,
        "recommendations": recommendations,
        "validation": validation_results
    }
