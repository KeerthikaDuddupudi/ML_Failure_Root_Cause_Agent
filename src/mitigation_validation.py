
import pandas as pd

from src.performance_monitoring import calculate_performance_metrics


def validate_mitigation(
    y_true,
    original_predictions,
    mitigated_predictions
):

    # 1. Calculate original model performance
    original_metrics = calculate_performance_metrics(
        y_true,
        original_predictions
    )

    # 2. Calculate performance after mitigation
    mitigated_metrics = calculate_performance_metrics(
        y_true,
        mitigated_predictions
    )

    # 3. Compare performance
    performance_changes = {
        metric: round(
            mitigated_metrics[metric] - original_metrics[metric],
            4
        )
        for metric in original_metrics
    }

    # 4. Accept or reject mitigation
    if (
        mitigated_metrics["F1_Score"] > original_metrics["F1_Score"]
        and mitigated_metrics["Recall"] >= original_metrics["Recall"]
    ):
        decision = "Accept Mitigation"
        reason = (
            "F1 Score improved and Recall did not decrease."
        )

    else:
        decision = "Reject Mitigation"
        reason = (
            "Mitigation did not improve F1 Score while maintaining Recall."
        )

    # 5. Prepare validation report
    validation_report = {
        "original_metrics": original_metrics,
        "mitigated_metrics": mitigated_metrics,
        "performance_changes": performance_changes,
        "decision": decision,
        "reason": reason
    }

    return validation_report
