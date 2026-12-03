
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def calculate_performance_metrics(y_true, y_pred):
    """
    Calculate classification performance metrics.
    """

    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(
            precision_score(y_true, y_pred, zero_division=0), 4
        ),
        "Recall": round(
            recall_score(y_true, y_pred, zero_division=0), 4
        ),
        "F1_Score": round(
            f1_score(y_true, y_pred, zero_division=0), 4
        )
    }


def monitor_model_performance(
    y_true,
    predictions,
    baseline_metrics,
    threshold=0.01
):
    """
    Compare current model performance with baseline metrics.
    """

    current_metrics = calculate_performance_metrics(
        y_true,
        predictions
    )

    changes = {}

    for metric in baseline_metrics:

        changes[metric] = round(
            current_metrics[metric] - baseline_metrics[metric],
            4
        )

    # Determine performance status
    recall_change = changes["Recall"]
    f1_change = changes["F1_Score"]

    if recall_change < -threshold or f1_change < -threshold:
        status = "Performance Degradation"

    elif recall_change > threshold and f1_change > threshold:
        status = "Performance Improved"

    else:
        status = "Mixed or Stable Performance"

    return {
        "baseline_metrics": baseline_metrics,
        "current_metrics": current_metrics,
        "performance_changes": changes,
        "performance_status": status
    }
