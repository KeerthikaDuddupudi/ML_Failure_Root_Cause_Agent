
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def calculate_performance_metrics(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError(
            "Actual labels and predictions must have the same length."
        )

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate empty data.")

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
    if y_true is None or predictions is None:
        return {
            "baseline_metrics": baseline_metrics,
            "current_metrics": None,
            "performance_changes": None,
            "performance_status": "Not Evaluated",
            "model_health_status": "Not Evaluated",
            "threshold": threshold,
            "degraded_metrics": [],
            "improved_metrics": []
        }

    if not baseline_metrics:
        raise ValueError("Baseline metrics are missing.")

    current_metrics = calculate_performance_metrics(
        y_true, predictions
    )

    changes = {
        metric: round(
            current_metrics[metric] - baseline_metrics[metric], 4
        )
        for metric in current_metrics
        if metric in baseline_metrics
    }

    if not changes:
        raise ValueError(
            "Baseline metrics do not contain comparable metrics."
        )

    key_metrics = [
        metric for metric in ["Recall", "F1_Score"]
        if metric in changes
    ]

    degraded = [
        metric for metric in key_metrics
        if changes[metric] < -threshold
    ]

    improved = [
        metric for metric in key_metrics
        if changes[metric] > threshold
    ]

    if degraded:
        status = "Performance Degradation"
    elif key_metrics and len(improved) == len(key_metrics):
        status = "Performance Improved"
    else:
        status = "Healthy"

    return {
        "baseline_metrics": baseline_metrics,
        "current_metrics": current_metrics,
        "performance_changes": changes,
        "performance_status": status,
        "model_health_status": status,
        "threshold": threshold,
        "degraded_metrics": degraded,
        "improved_metrics": improved
    }
