
import os
import json
import argparse
import joblib
import pandas as pd

from src.agent import run_failure_analysis_agent
from src.mitigation_engine import apply_mitigations
from src.mitigation_validation import validate_mitigation


PROJECTS_DIR = "projects"


# ============================================================
# 1. SELECT PROJECT AND ARGUMENTS
# ============================================================

def select_project():

    parser = argparse.ArgumentParser(
        description="Run ML Failure Root-Cause Agent"
    )

    parser.add_argument("--project", type=str)

    parser.add_argument(
        "--apply-mitigations",
        action="store_true",
        help="Apply user-selected mitigation actions."
    )

    parser.add_argument(
        "--selected-issues",
        type=str,
        default="",
        help="Comma-separated mitigation issues selected by the user."
    )

    args = parser.parse_args()

    if args.project:

        project_folder = args.project

    else:

        available = []

        if os.path.isdir(PROJECTS_DIR):

            for folder in os.listdir(PROJECTS_DIR):

                config_path = os.path.join(
                    PROJECTS_DIR,
                    folder,
                    "config.json"
                )

                if os.path.isfile(config_path):

                    with open(config_path, "r") as file:
                        config = json.load(file)

                    available.append(
                        (
                            folder,
                            config.get("project_name", folder)
                        )
                    )

        if not available:
            raise FileNotFoundError("No projects found.")

        print("\nAVAILABLE PROJECTS")

        for index, (folder, name) in enumerate(available, 1):
            print(f"{index}. {name} ({folder})")

        choice = int(input("Select project number: "))

        if choice < 1 or choice > len(available):
            raise ValueError("Invalid project selection.")

        project_folder = available[choice - 1][0]

    project_path = os.path.join(
        PROJECTS_DIR,
        project_folder
    )

    if not os.path.isdir(project_path):
        raise FileNotFoundError(
            f"Project not found: {project_path}"
        )

    config_path = os.path.join(
        project_path,
        "config.json"
    )

    with open(config_path, "r") as file:
        config = json.load(file)

    return project_folder, project_path, config, args


# ============================================================
# 2. LOAD MODEL ARTIFACTS
# ============================================================

def load_model_artifacts(models_dir, config):

    filenames = {
        "model": config.get(
            "model_filename",
            "model.pkl"
        ),
        "preprocessor": config.get(
            "preprocessor_filename",
            "preprocessor.pkl"
        ),
        "metadata": config.get(
            "metadata_filename",
            "metadata.pkl"
        )
    }

    paths = {
        key: os.path.join(models_dir, filename)
        for key, filename in filenames.items()
    }

    for key, path in paths.items():

        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{key.title()} artifact not found: {path}"
            )

    model = joblib.load(paths["model"])
    preprocessor = joblib.load(paths["preprocessor"])
    metadata = joblib.load(paths["metadata"])

    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a dictionary.")

    required = [
        "feature_columns",
        "numerical_columns",
        "categorical_columns"
    ]

    missing = [
        key for key in required
        if key not in metadata
    ]

    if missing:
        raise ValueError(
            f"Metadata missing keys: {missing}"
        )

    return model, preprocessor, metadata


# ============================================================
# 3. GENERATE PREDICTIONS
# ============================================================

def generate_predictions(
    current_data,
    model,
    preprocessor,
    metadata,
    reports_dir,
    target_column,
    id_column
):

    feature_columns = metadata["feature_columns"]

    missing = [
        col for col in feature_columns
        if col not in current_data.columns
    ]

    if missing:
        raise ValueError(
            f"Current data missing features: {missing}"
        )

    X = current_data[feature_columns].copy()

    X_processed = preprocessor.transform(X)

    predictions = model.predict(X_processed)

    probabilities = [None] * len(predictions)
    positive_class = None

    if hasattr(model, "predict_proba"):

        probability_matrix = model.predict_proba(X_processed)

        classes = list(model.classes_)

        if 1 in classes:
            positive_class = 1

        elif len(classes) == 2:
            positive_class = classes[1]

        if positive_class is not None:

            probabilities = probability_matrix[
                :, classes.index(positive_class)
            ].tolist()

    report = pd.DataFrame(index=current_data.index)

    if id_column and id_column in current_data.columns:

        report[id_column] = current_data[id_column].values

    report["Prediction"] = predictions

    report["Prediction_Probability"] = probabilities

    if target_column in current_data.columns:

        report[f"Actual_{target_column}"] = (
            current_data[target_column].values
        )

    os.makedirs(reports_dir, exist_ok=True)

    report.to_csv(
        os.path.join(
            reports_dir,
            "predictions.csv"
        ),
        index=False
    )

    counts = pd.Series(predictions).value_counts().to_dict()

    average_probability = (
        float(sum(probabilities) / len(probabilities))
        if probabilities and probabilities[0] is not None
        else None
    )

    summary = {
        "total_predictions": int(len(predictions)),
        "prediction_distribution": {
            str(key): int(value)
            for key, value in counts.items()
        },
        "positive_class": (
            str(positive_class)
            if positive_class is not None
            else None
        ),
        "average_prediction_probability": average_probability
    }

    if target_column.lower() == "churn":

        summary.update({
            "predicted_churn": int(counts.get(1, 0)),
            "predicted_non_churn": int(counts.get(0, 0)),
            "average_churn_probability": average_probability
        })

    with open(
        os.path.join(
            reports_dir,
            "prediction_summary.json"
        ),
        "w"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nPrediction count:", len(predictions))
    print("Prediction distribution:", counts)

    return predictions


# ============================================================
# 4. GET ACTUAL LABELS AND MATCHED ROW POSITIONS
# ============================================================

def get_actual_labels(
    current_data,
    data_dir,
    predictions,
    target_column,
    id_column
):

    # CASE 1: Labels are available in current_data.csv

    if target_column in current_data.columns:

        labels = current_data[target_column]

        if labels.isna().any():

            print("Actual labels contain missing values.")

            return None, None, None

        if labels.nunique() < 2:

            print("Only one actual class is present.")

            return None, None, None

        positions = list(range(len(current_data)))

        print("Actual labels found in current dataset.")

        return (
            labels.to_numpy(),
            predictions,
            positions
        )

    # CASE 2: Separate actual_labels.csv

    labels_path = os.path.join(
        data_dir,
        "actual_labels.csv"
    )

    if not os.path.isfile(labels_path):

        print(
            "Actual labels unavailable. "
            "Performance evaluation skipped."
        )

        return None, None, None

    actual_data = pd.read_csv(labels_path)

    if target_column not in actual_data.columns:

        raise ValueError(
            f"actual_labels.csv must contain '{target_column}'."
        )

    if actual_data[target_column].isna().any():

        raise ValueError(
            "Actual labels contain missing values."
        )

    # CASE 2A: Match using ID

    if (
        id_column
        and id_column in current_data.columns
        and id_column in actual_data.columns
    ):

        if current_data[id_column].duplicated().any():

            raise ValueError(
                "Duplicate IDs found in current_data.csv."
            )

        if actual_data[id_column].duplicated().any():

            raise ValueError(
                "Duplicate IDs found in actual_labels.csv."
            )

        prediction_data = pd.DataFrame({
            id_column: current_data[id_column].values,
            "Prediction": predictions,
            "_position": range(len(current_data))
        })

        matched = prediction_data.merge(
            actual_data[[id_column, target_column]],
            on=id_column,
            how="inner",
            validate="one_to_one"
        )

        if matched.empty:

            raise ValueError(
                "No matching IDs found between datasets."
            )

        matched = matched.sort_values(
            "_position"
        ).reset_index(drop=True)

        print("Actual labels matched using ID.")

        print("Matched records:", len(matched))

        print(
            "Unmatched current records:",
            len(current_data) - len(matched)
        )

        y_true = matched[target_column].to_numpy()

        matched_predictions = matched[
            "Prediction"
        ].to_numpy()

        matched_positions = matched[
            "_position"
        ].astype(int).tolist()

    # CASE 2B: Match using row order

    else:

        if len(actual_data) != len(current_data):

            raise ValueError(
                "Without an ID column, actual_labels.csv and "
                "current_data.csv must have the same row count."
            )

        if len(predictions) != len(actual_data):

            raise ValueError(
                "Prediction count does not match actual labels."
            )

        print("Actual labels matched using row order.")

        print("Matched records:", len(actual_data))

        y_true = actual_data[target_column].to_numpy()

        matched_predictions = predictions

        matched_positions = list(range(len(current_data)))

    if len(pd.Series(y_true).unique()) < 2:

        print("Only one actual class is present.")

        return None, None, None

    return (
        y_true,
        matched_predictions,
        matched_positions
    )


# ============================================================
# 5. LOAD BASELINE METRICS
# ============================================================

def get_baseline_metrics(models_dir, config):

    baseline_filename = config.get(
        "baseline_metrics_filename",
        "baseline_metrics.json"
    )

    baseline_path = os.path.join(
        models_dir,
        baseline_filename
    )

    if not os.path.isfile(baseline_path):

        print("Baseline metrics file not found.")

        return None

    with open(baseline_path, "r") as file:
        return json.load(file)


# ============================================================
# 6. NORMAL ANALYSIS
# ============================================================

def run_initial_analysis(
    reference_data,
    current_data,
    model,
    preprocessor,
    metadata,
    reports_dir,
    data_dir,
    target_column,
    id_column,
    baseline_metrics_path
):

    print("\n========== INITIAL ANALYSIS ==========")

    feature_columns = metadata["feature_columns"]

    numeric_columns = [
        col
        for col in metadata["numerical_columns"]
        if col in feature_columns
    ]

    reference_features = reference_data[
        feature_columns
    ].copy()

    current_features = current_data[
        feature_columns
    ].copy()

    print(
        "Monitoring feature count:",
        len(feature_columns)
    )

    # Generate original predictions

    predictions = generate_predictions(
        current_data=current_data,
        model=model,
        preprocessor=preprocessor,
        metadata=metadata,
        reports_dir=reports_dir,
        target_column=target_column,
        id_column=id_column
    )

    # Get actual labels, if available

    y_true, evaluation_predictions, _ = get_actual_labels(
        current_data=current_data,
        data_dir=data_dir,
        predictions=predictions,
        target_column=target_column,
        id_column=id_column
    )

    # Run monitoring and diagnosis.
    # No mitigation is automatically applied here.

    results = run_failure_analysis_agent(
        reference_data=reference_features,
        current_data=current_features,
        numeric_columns=numeric_columns,
        y_true=y_true,
        predictions=evaluation_predictions,
        mitigated_predictions=None,
        reports_dir=reports_dir,
        baseline_metrics_path=baseline_metrics_path
    )

    print("\n========== INITIAL ANALYSIS RESULTS ==========")

    print("\nROOT-CAUSE REPORT:")

    print(
        results["diagnosis"].to_string(index=False)
    )

    print("\nMITIGATION RECOMMENDATIONS:")

    print(
        results["recommendations"].to_string(index=False)
    )

    print("\nPerformance status:")

    if results["performance"] is None:
        print("Not Evaluated")

    else:
        print(
            results["performance"]["performance_status"]
        )

    print("\nMitigation status: Pending User Selection")

    print("\nReports saved in:", reports_dir)


# ============================================================
# 7. UPDATE FINAL REPORT AFTER MITIGATION
# ============================================================

def update_final_report(
    reports_dir,
    validation_results,
    mitigation_decision,
    selected_issues,
    mitigation_log
):

    final_path = os.path.join(
        reports_dir,
        "final_agent_report.json"
    )

    if os.path.isfile(final_path):

        with open(final_path, "r") as file:
            final_report = json.load(file)

    else:

        final_report = {}

    final_report["mitigation_decision"] = mitigation_decision

    final_report["selected_mitigation_issues"] = selected_issues

    final_report["mitigation_validation"] = validation_results

    final_report["mitigation_log"] = mitigation_log.to_dict(
        orient="records"
    )

    with open(final_path, "w") as file:

        json.dump(
            final_report,
            file,
            indent=4,
            default=str
        )

    print("Final agent report updated.")


# ============================================================
# 8. UPDATE LATEST MONITORING HISTORY
# ============================================================

def update_monitoring_history(
    reports_dir,
    mitigation_decision
):

    history_path = os.path.join(
        reports_dir,
        "monitoring_history.csv"
    )

    if not os.path.isfile(history_path):

        print(
            "Monitoring history not found. "
            "No historical decision was updated."
        )

        return

    history = pd.read_csv(history_path)

    if history.empty:

        print("Monitoring history is empty.")

        return

    history.loc[
        history.index[-1],
        "mitigation_decision"
    ] = mitigation_decision

    history.to_csv(
        history_path,
        index=False
    )

    print("Monitoring history updated.")


# ============================================================
# 9. APPLY USER-SELECTED MITIGATIONS
# ============================================================

def run_selected_mitigations(
    reference_data,
    current_data,
    model,
    preprocessor,
    metadata,
    reports_dir,
    data_dir,
    target_column,
    id_column,
    selected_issues
):

    print("\n========== APPLY SELECTED MITIGATIONS ==========")

    if not selected_issues:

        raise ValueError(
            "Select at least one mitigation issue."
        )

    feature_columns = metadata["feature_columns"]

    # Load previous diagnosis report

    diagnosis_path = os.path.join(
        reports_dir,
        "root_cause_diagnosis.csv"
    )

    if not os.path.isfile(diagnosis_path):

        raise FileNotFoundError(
            "Root-cause diagnosis not found. "
            "Run initial analysis first."
        )

    diagnosis_report = pd.read_csv(diagnosis_path)

    if diagnosis_report.empty:

        raise ValueError(
            "No diagnosed issues are available for mitigation."
        )

    print("Selected issues:", selected_issues)

    # Apply only selected mitigation actions

    candidate_data, mitigation_log = apply_mitigations(
        current_data=current_data.copy(),
        reference_data=reference_data.copy(),
        diagnosis_report=diagnosis_report,
        selected_issues=selected_issues
    )

    if candidate_data is None or candidate_data.empty:

        raise ValueError(
            "Mitigation did not generate a candidate dataset."
        )

    # Save the candidate dataset separately

    candidate_path = os.path.join(
        reports_dir,
        "mitigated_current_data.csv"
    )

    candidate_data.to_csv(
        candidate_path,
        index=False
    )

    mitigation_log_path = os.path.join(
        reports_dir,
        "mitigation_log.csv"
    )

    mitigation_log.to_csv(
        mitigation_log_path,
        index=False
    )

    print("\nCandidate dataset saved:", candidate_path)

    print("\nMITIGATION LOG:")

    if mitigation_log.empty:
        print("No data transformations were applied.")

    else:
        print(mitigation_log.to_string(index=False))

    # Generate original predictions

    original_predictions = model.predict(
        preprocessor.transform(
            current_data[feature_columns]
        )
    )

    # Generate candidate predictions

    candidate_features = candidate_data[
        feature_columns
    ].copy()

    candidate_processed = preprocessor.transform(
        candidate_features
    )

    candidate_predictions = model.predict(
        candidate_processed
    )

    print(
        "\nOriginal prediction count:",
        len(original_predictions)
    )

    print(
        "Candidate prediction count:",
        len(candidate_predictions)
    )

    # Match actual labels, if available

    y_true, matched_original_predictions, matched_positions = (
        get_actual_labels(
            current_data=current_data,
            data_dir=data_dir,
            predictions=original_predictions,
            target_column=target_column,
            id_column=id_column
        )
    )

    validation_results = None

    mitigation_decision = "Not Evaluated"

    if y_true is not None:

        matched_candidate_predictions = candidate_predictions[
            matched_positions
        ]

        validation_results = validate_mitigation(
            y_true=y_true,
            original_predictions=matched_original_predictions,
            mitigated_predictions=matched_candidate_predictions
        )

        mitigation_decision = validation_results["decision"]

        validation_path = os.path.join(
            reports_dir,
            "mitigation_validation.json"
        )

        with open(validation_path, "w") as file:

            json.dump(
                validation_results,
                file,
                indent=4
            )

        print("\nMITIGATION VALIDATION:")

        print(
            json.dumps(
                validation_results,
                indent=4
            )
        )

    else:

        validation_path = os.path.join(
            reports_dir,
            "mitigation_validation.json"
        )

        if os.path.isfile(validation_path):
            os.remove(validation_path)

        print(
            "\nActual labels are unavailable. "
            "Candidate performance cannot be validated."
        )

    # Update final report

    update_final_report(
        reports_dir=reports_dir,
        validation_results=validation_results,
        mitigation_decision=mitigation_decision,
        selected_issues=selected_issues,
        mitigation_log=mitigation_log
    )

    # Update the latest monitoring history record

    update_monitoring_history(
        reports_dir=reports_dir,
        mitigation_decision=mitigation_decision
    )

    print("\n========== MITIGATION PROCESS COMPLETED ==========")

    print("Mitigation decision:", mitigation_decision)

    if validation_results is None:

        print(
            "Candidate dataset was generated, "
            "but performance validation was not possible."
        )

    print("\nReports saved in:", reports_dir)


# ============================================================
# 10. MAIN FUNCTION
# ============================================================

def main():

    print("\n========== ML FAILURE ROOT-CAUSE AGENT ==========")

    (
        project_folder,
        project_path,
        config,
        args
    ) = select_project()

    print(
        "Selected Project:",
        config.get("project_name", project_folder)
    )

    data_dir = os.path.join(
        project_path,
        "data"
    )

    models_dir = os.path.join(
        project_path,
        "models"
    )

    reports_dir = os.path.join(
        project_path,
        "reports"
    )

    os.makedirs(reports_dir, exist_ok=True)

    target_column = config.get(
        "target_column",
        "Churn"
    )

    id_column = config.get("id_column")

    reference_path = os.path.join(
        data_dir,
        "reference_data.csv"
    )

    current_path = os.path.join(
        data_dir,
        "current_data.csv"
    )

    if not os.path.isfile(reference_path):

        raise FileNotFoundError(
            "reference_data.csv not found."
        )

    if not os.path.isfile(current_path):

        raise FileNotFoundError(
            "current_data.csv not found."
        )

    reference_data = pd.read_csv(reference_path)

    current_data = pd.read_csv(current_path)

    if reference_data.empty or current_data.empty:

        raise ValueError(
            "Reference or current dataset is empty."
        )

    print("Reference dataset:", reference_data.shape)

    print("Current dataset:", current_data.shape)

    # Load model artifacts

    model, preprocessor, metadata = load_model_artifacts(
        models_dir,
        config
    )

    feature_columns = metadata["feature_columns"]

    missing_reference = [
        col for col in feature_columns
        if col not in reference_data.columns
    ]

    missing_current = [
        col for col in feature_columns
        if col not in current_data.columns
    ]

    if missing_reference:

        raise ValueError(
            f"Reference dataset missing features: {missing_reference}"
        )

    if missing_current:

        raise ValueError(
            f"Current dataset missing features: {missing_current}"
        )

    # Load baseline metrics

    baseline_metrics = get_baseline_metrics(
        models_dir,
        config
    )

    baseline_metrics_path = None

    if baseline_metrics is not None:

        baseline_filename = config.get(
            "baseline_metrics_filename",
            "baseline_metrics.json"
        )

        baseline_metrics_path = os.path.join(
            models_dir,
            baseline_filename
        )

    # --------------------------------------------------------
    # MODE 1: APPLY USER-SELECTED MITIGATIONS
    # --------------------------------------------------------

    if args.apply_mitigations:

        selected_issues = [
            issue.strip()
            for issue in args.selected_issues.split(",")
            if issue.strip()
        ]

        run_selected_mitigations(
            reference_data=reference_data,
            current_data=current_data,
            model=model,
            preprocessor=preprocessor,
            metadata=metadata,
            reports_dir=reports_dir,
            data_dir=data_dir,
            target_column=target_column,
            id_column=id_column,
            selected_issues=selected_issues
        )

    # --------------------------------------------------------
    # MODE 2: INITIAL ANALYSIS
    # --------------------------------------------------------

    else:

        run_initial_analysis(
            reference_data=reference_data,
            current_data=current_data,
            model=model,
            preprocessor=preprocessor,
            metadata=metadata,
            reports_dir=reports_dir,
            data_dir=data_dir,
            target_column=target_column,
            id_column=id_column,
            baseline_metrics_path=baseline_metrics_path
        )


# ============================================================
# 11. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nERROR:", str(error))

        raise
