
import os
import json
import argparse
import joblib
import pandas as pd

from src.agent import run_failure_analysis_agent


PROJECTS_DIR = "projects"


# ============================================================
# 1. SELECT PROJECT
# ============================================================

def select_project():
    parser = argparse.ArgumentParser(
        description="Run ML Failure Root-Cause Agent"
    )
    parser.add_argument("--project", type=str)
    args = parser.parse_args()

    if args.project:
        project_folder = args.project
    else:
        available = []

        if os.path.isdir(PROJECTS_DIR):
            for folder in os.listdir(PROJECTS_DIR):
                config_path = os.path.join(
                    PROJECTS_DIR, folder, "config.json"
                )

                if os.path.isfile(config_path):
                    with open(config_path, "r") as file:
                        config = json.load(file)

                    available.append(
                        (folder, config.get("project_name", folder))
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

    project_path = os.path.join(PROJECTS_DIR, project_folder)

    if not os.path.isdir(project_path):
        raise FileNotFoundError(
            f"Project not found: {project_path}"
        )

    config_path = os.path.join(project_path, "config.json")

    with open(config_path, "r") as file:
        config = json.load(file)

    return project_folder, project_path, config


# ============================================================
# 2. LOAD MODEL ARTIFACTS
# ============================================================

def load_model_artifacts(models_dir, config):

    filenames = {
        "model": config.get("model_filename", "model.pkl"),
        "preprocessor": config.get(
            "preprocessor_filename", "preprocessor.pkl"
        ),
        "metadata": config.get("metadata_filename", "metadata.pkl")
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
# 3. GENERATE ORIGINAL PREDICTIONS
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
        os.path.join(reports_dir, "predictions.csv"),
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
        os.path.join(reports_dir, "prediction_summary.json"),
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nPrediction count:", len(predictions))
    print("Prediction distribution:", counts)

    return predictions


# ============================================================
# 4. GET ACTUAL LABELS
# ============================================================

def get_actual_labels(
    current_data,
    data_dir,
    predictions,
    target_column,
    id_column
):

    # CASE 1: Actual labels are present in current_data

    if target_column in current_data.columns:

        labels = current_data[target_column]

        if labels.isna().any():
            print("Actual labels contain missing values.")
            return None, None

        if len(labels) != len(predictions):
            raise ValueError(
                "Actual label count does not match prediction count."
            )

        if labels.nunique() < 2:
            print("Only one actual class is present.")
            return None, None

        print("Actual labels found in current dataset.")

        return labels.to_numpy(), predictions

    # CASE 2: Load separate actual_labels.csv

    labels_path = os.path.join(
        data_dir,
        "actual_labels.csv"
    )

    if not os.path.isfile(labels_path):
        print(
            "Actual labels unavailable. "
            "Performance evaluation skipped."
        )
        return None, None

    actual_data = pd.read_csv(labels_path)

    if target_column not in actual_data.columns:
        raise ValueError(
            f"actual_labels.csv must contain '{target_column}'."
        )

    if actual_data[target_column].isna().any():
        raise ValueError(
            "Actual labels contain missing values."
        )

    # CASE 2A: Match by ID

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
            "Prediction": predictions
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

        print("Actual labels matched using ID.")
        print("Matched records:", len(matched))

        print(
            "Unmatched current records:",
            len(current_data) - len(matched)
        )

        y_true = matched[target_column].to_numpy()
        matched_predictions = matched["Prediction"].to_numpy()

    # CASE 2B: Match by row order when no ID exists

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

    if len(pd.Series(y_true).unique()) < 2:
        print("Only one actual class is present.")
        return None, None

    return y_true, matched_predictions


# ============================================================
# 5. GENERATE MITIGATED CANDIDATE PREDICTIONS
# ============================================================

def generate_mitigated_predictions(
    reference_data,
    current_data,
    model,
    preprocessor,
    metadata,
    reports_dir
):

    feature_columns = metadata["feature_columns"]
    numerical_columns = metadata["numerical_columns"]

    reference = reference_data[feature_columns].copy()
    candidate_data = current_data[feature_columns].copy()

    mitigated_features = []

    print("\nApplying IQR-based outlier mitigation...")

    for column in numerical_columns:

        if column not in feature_columns:
            continue

        reference_values = pd.to_numeric(
            reference[column],
            errors="coerce"
        ).dropna()

        current_values = pd.to_numeric(
            candidate_data[column],
            errors="coerce"
        )

        # Skip binary and low-cardinality features
        if reference_values.nunique() <= 10:
            continue

        q1 = reference_values.quantile(0.25)
        q3 = reference_values.quantile(0.75)

        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            continue

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        candidate_data[column] = current_values.clip(
            lower=lower_limit,
            upper=upper_limit
        )

        mitigated_features.append(column)

    if not mitigated_features:
        print(
            "No suitable continuous features found. "
            "Mitigation validation skipped."
        )
        return None

    # Save the candidate dataset for inspection
    candidate_path = os.path.join(
        reports_dir,
        "mitigated_current_data.csv"
    )

    candidate_data.to_csv(
        candidate_path,
        index=False
    )

    # Generate candidate predictions using the existing model
    candidate_processed = preprocessor.transform(candidate_data)

    mitigated_predictions = model.predict(candidate_processed)

    print("Mitigated features:", mitigated_features)
    print(
        "Candidate prediction count:",
        len(mitigated_predictions)
    )

    return mitigated_predictions


# ============================================================
# 6. MAIN FUNCTION
# ============================================================

def main():

    print("\n========== ML FAILURE ROOT-CAUSE AGENT ==========")

    project_folder, project_path, config = select_project()

    print(
        "Selected Project:",
        config.get("project_name", project_folder)
    )

    data_dir = os.path.join(project_path, "data")
    models_dir = os.path.join(project_path, "models")
    reports_dir = os.path.join(project_path, "reports")

    os.makedirs(reports_dir, exist_ok=True)

    target_column = config.get("target_column", "Churn")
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
        raise FileNotFoundError("reference_data.csv not found.")

    if not os.path.isfile(current_path):
        raise FileNotFoundError("current_data.csv not found.")

    reference_data = pd.read_csv(reference_path)
    current_data = pd.read_csv(current_path)

    if reference_data.empty or current_data.empty:
        raise ValueError("Reference or current dataset is empty.")

    print("Reference dataset:", reference_data.shape)
    print("Current dataset:", current_data.shape)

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

    reference_features = reference_data[
        feature_columns
    ].copy()

    current_features = current_data[
        feature_columns
    ].copy()

    numeric_columns = [
        col for col in metadata["numerical_columns"]
        if col in feature_columns
    ]

    print(
        "Monitoring feature count:",
        len(feature_columns)
    )

    print("Numerical features:", numeric_columns)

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

    # Load actual labels

    y_true, evaluation_predictions = get_actual_labels(
        current_data=current_data,
        data_dir=data_dir,
        predictions=predictions,
        target_column=target_column,
        id_column=id_column
    )

    # Generate candidate predictions only when labels are available

    mitigated_predictions = None

    if y_true is not None:

        mitigated_predictions = generate_mitigated_predictions(
            reference_data=reference_data,
            current_data=current_data,
            model=model,
            preprocessor=preprocessor,
            metadata=metadata,
            reports_dir=reports_dir
        )

    # Load baseline metrics

    baseline_filename = config.get(
        "baseline_metrics_filename",
        "baseline_metrics.json"
    )

    baseline_path = os.path.join(
        models_dir,
        baseline_filename
    )

    if not os.path.isfile(baseline_path):
        baseline_path = None
        print("Baseline metrics file not found.")

    # Run the analysis agent

    results = run_failure_analysis_agent(
        reference_data=reference_features,
        current_data=current_features,
        numeric_columns=numeric_columns,
        y_true=y_true,
        predictions=evaluation_predictions,
        mitigated_predictions=mitigated_predictions,
        reports_dir=reports_dir,
        baseline_metrics_path=baseline_path
    )

    # Display final results

    print("\n========== FINAL RESULTS ==========")

    print("\nROOT-CAUSE REPORT:")

    print(
        results["diagnosis"].to_string(index=False)
    )

    print("\nMITIGATION RECOMMENDATIONS:")

    print(
        results["recommendations"].to_string(index=False)
    )

    print("\nPERFORMANCE STATUS:")

    if results["performance"] is None:
        print("Not Evaluated")
    else:
        print(
            results["performance"]["performance_status"]
        )

    print("\nMITIGATION DECISION:")

    print(results["final_decision"])

    print("\nReports saved in:", reports_dir)


# ============================================================
# 7. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\nERROR:", str(error))
        raise
