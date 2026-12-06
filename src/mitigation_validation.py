
from src.performance_monitoring import calculate_performance_metrics


def validate_mitigation(
    y_true,
    original_predictions,
    mitigated_predictions
):

    if len(y_true) != len(original_predictions):
        raise ValueError(
            "Actual labels and original predictions must have "
            "the same number of records."
        )

    if len(y_true) != len(mitigated_predictions):
        raise ValueError(
            "Actual labels and mitigated predictions must have "
            "the same number of records."
        )

    # Calculate original model metrics

    original_metrics = calculate_performance_metrics(
        y_true,
        original_predictions
    )

    # Calculate candidate model metrics

    mitigated_metrics = calculate_performance_metrics(
        y_true,
        mitigated_predictions
    )

    # Calculate metric changes

    changes = {
        metric: round(
            mitigated_metrics[metric] - original_metrics[metric],
            4
        )
        for metric in original_metrics
    }

    # Compare F1 and Recall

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
            "Mitigation did not improve F1 Score while "
            "maintaining Recall."
        )

    return {
        "original_metrics": original_metrics,
        "mitigated_metrics": mitigated_metrics,
        "performance_changes": changes,
        "decision": decision,
        "reason": reason
    }
