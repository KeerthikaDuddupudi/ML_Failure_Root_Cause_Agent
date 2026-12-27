
import os
import re
import sys
import json
import uuid
import subprocess
from datetime import datetime

import pandas as pd
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ML Failure Root-Cause Agent",
    page_icon="🤖",
    layout="wide"
)

PROJECTS_DIR = "projects"
os.makedirs(PROJECTS_DIR, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def project_path(folder):
    return os.path.join(PROJECTS_DIR, folder)


def project_directory(folder, name):
    return os.path.join(project_path(folder), name)


def load_json(path):

    if not os.path.isfile(path):
        return None

    try:
        with open(path, "r") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return None


def load_csv(path):

    if not os.path.isfile(path):
        return None

    try:
        return pd.read_csv(path)

    except Exception:
        return None


def get_projects():

    projects = []

    for folder in os.listdir(PROJECTS_DIR):

        config_path = os.path.join(
            project_path(folder),
            "config.json"
        )

        if os.path.isfile(config_path):

            config = load_json(config_path)

            if config:

                config["folder_name"] = folder
                projects.append(config)

    return sorted(
        projects,
        key=lambda item: item.get("created_at", ""),
        reverse=True
    )


def save_upload(uploaded_file, destination):

    os.makedirs(
        os.path.dirname(destination),
        exist_ok=True
    )

    with open(destination, "wb") as file:
        file.write(uploaded_file.getvalue())


def get_reports(folder):

    directory = project_directory(
        folder,
        "reports"
    )

    return {
        "performance": load_json(
            os.path.join(
                directory,
                "performance_report.json"
            )
        ),

        "final": load_json(
            os.path.join(
                directory,
                "final_agent_report.json"
            )
        ),

        "validation": load_json(
            os.path.join(
                directory,
                "mitigation_validation.json"
            )
        ),

        "drift": load_csv(
            os.path.join(
                directory,
                "drift_report.csv"
            )
        ),

        "missing": load_csv(
            os.path.join(
                directory,
                "missing_values_report.csv"
            )
        ),

        "outliers": load_csv(
            os.path.join(
                directory,
                "outlier_report.csv"
            )
        ),

        "diagnosis": load_csv(
            os.path.join(
                directory,
                "root_cause_diagnosis.csv"
            )
        ),

        "recommendations": load_csv(
            os.path.join(
                directory,
                "mitigation_recommendations.csv"
            )
        ),

        "predictions": load_csv(
            os.path.join(
                directory,
                "predictions.csv"
            )
        ),

        "summary": load_json(
            os.path.join(
                directory,
                "prediction_summary.json"
            )
        ),

        "mitigated_data": load_csv(
            os.path.join(
                directory,
                "mitigated_current_data.csv"
            )
        ),

        "mitigation_log": load_csv(
            os.path.join(
                directory,
                "mitigation_log.csv"
            )
        ),

        "history": load_csv(
            os.path.join(
                directory,
                "monitoring_history.csv"
            )
        )
    }


def artifact_status(folder):

    directory = project_directory(
        folder,
        "models"
    )

    config = load_json(
        os.path.join(
            project_path(folder),
            "config.json"
        )
    ) or {}

    filenames = {
        "Trained Model": config.get(
            "model_filename",
            "model.pkl"
        ),

        "Preprocessor": config.get(
            "preprocessor_filename",
            "preprocessor.pkl"
        ),

        "Metadata": config.get(
            "metadata_filename",
            "metadata.pkl"
        ),

        "Baseline Metrics": config.get(
            "baseline_metrics_filename",
            "baseline_metrics.json"
        )
    }

    return {
        label: os.path.isfile(
            os.path.join(directory, filename)
        )
        for label, filename in filenames.items()
    }


# ============================================================
# 3. RUN ANALYSIS
# ============================================================

def run_analysis(folder):

    return subprocess.run(
        [
            sys.executable,
            "-u",
            "run_agent.py",
            "--project",
            folder
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        cwd=os.getcwd()
    )


# ============================================================
# 4. RUN SELECTED MITIGATIONS
# ============================================================

def run_selected_mitigations(folder, selected_issues):

    if not selected_issues:

        raise ValueError(
            "Select at least one mitigation action."
        )

    command = [
        sys.executable,
        "-u",
        "run_agent.py",
        "--project",
        folder,
        "--apply-mitigations",
        "--selected-issues",
        ",".join(selected_issues)
    ]

    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=1800,
        cwd=os.getcwd()
    )


# ============================================================
# 5. DISPLAY HELPERS
# ============================================================

def show_report(title, dataframe):

    st.subheader(title)

    if dataframe is not None:

        st.dataframe(
            dataframe,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            f"{title} is not available. Run analysis first."
        )


def show_metric_comparison(validation):

    original = validation.get(
        "original_metrics",
        {}
    )

    mitigated = validation.get(
        "mitigated_metrics",
        {}
    )

    changes = validation.get(
        "performance_changes",
        {}
    )

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score"
    ]

    comparison = []

    for metric in metric_names:

        if metric not in original or metric not in mitigated:
            continue

        comparison.append({
            "Metric": metric.replace("_", " "),
            "Original Model": original[metric],
            "Mitigated Candidate": mitigated[metric],
            "Change": changes.get(metric, 0)
        })

    if not comparison:

        st.warning(
            "Metric comparison data is unavailable."
        )

        return

    comparison_df = pd.DataFrame(comparison)

    st.subheader("Performance Comparison")

    st.dataframe(
        comparison_df.style.format({
            "Original Model": "{:.4f}",
            "Mitigated Candidate": "{:.4f}",
            "Change": "{:+.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    chart_data = comparison_df.set_index(
        "Metric"
    )[
        ["Original Model", "Mitigated Candidate"]
    ]

    st.subheader("Original vs Mitigated Model")

    st.bar_chart(chart_data)

    st.subheader("Performance Changes")

    columns = st.columns(4)

    for column, metric in zip(
        columns,
        metric_names
    ):

        if metric in original and metric in mitigated:

            old_value = original[metric]
            new_value = mitigated[metric]

            column.metric(
                metric.replace("_", " "),
                f"{new_value * 100:.2f}%",
                delta=(
                    f"{(new_value - old_value) * 100:+.2f}%"
                )
            )


# ============================================================
# 6. SIDEBAR
# ============================================================

st.sidebar.title("🤖 ML Failure Agent")

st.sidebar.caption(
    "Model Monitoring & Intelligence Platform"
)

projects = get_projects()

if projects:

    folder_options = [
        project["folder_name"]
        for project in projects
    ]

    project_lookup = {
        project["folder_name"]: project
        for project in projects
    }

    saved_folder = st.session_state.get(
        "selected_project"
    )

    default_index = (
        folder_options.index(saved_folder)
        if saved_folder in folder_options
        else 0
    )

    selected_folder = st.sidebar.selectbox(
        "Select Project",
        folder_options,
        index=default_index,
        format_func=lambda folder: project_lookup[
            folder
        ].get("project_name", folder)
    )

    st.session_state["selected_project"] = selected_folder

    selected_project = project_lookup[selected_folder]

else:

    selected_folder = None
    selected_project = None

    st.sidebar.info(
        "Create your first project to begin."
    )


page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Create New Project",
        "Upload Dataset",
        "Model Artifacts",
        "Model Monitoring",
        "Root-Cause Diagnosis",
        "Mitigation Results",
        "Historical Monitoring"
    ]
)

st.sidebar.metric(
    "Total Projects",
    len(projects)
)

if st.sidebar.button(
    "Refresh Dashboard",
    use_container_width=True
):

    st.rerun()


# ============================================================
# 7. MAIN HEADER
# ============================================================

st.title("🤖 ML Failure Root-Cause Agent")

st.caption(
    "Monitor data quality, detect drift, generate predictions "
    "and investigate possible model issues."
)

if selected_project:

    st.caption(
        f"Active Project: "
        f"{selected_project.get('project_name')}"
    )

st.divider()


# ============================================================
# 8. CREATE NEW PROJECT
# ============================================================

if page == "Create New Project":

    st.header("Create New ML Project")

    with st.form("create_project_form"):

        name = st.text_input(
            "Project Name",
            placeholder="Customer Churn Prediction"
        )

        description = st.text_area(
            "Project Description"
        )

        model_type = st.selectbox(
            "Model Type",
            ["Classification"]
        )

        algorithm = st.selectbox(
            "Algorithm",
            ["Random Forest"]
        )

        target_column = st.text_input(
            "Target Column",
            value="Churn"
        )

        id_column = st.text_input(
            "ID Column (Optional)",
            value="CustomerID"
        )

        submitted = st.form_submit_button(
            "Create Project",
            use_container_width=True
        )

    if submitted:

        if not name.strip() or not target_column.strip():

            st.error(
                "Enter a project name and target column."
            )

        else:

            project_id = str(uuid.uuid4())[:8]

            safe_name = re.sub(
                r"[^a-zA-Z0-9_-]",
                "_",
                name.strip()
            ).strip("_") or "Project"

            folder = f"{safe_name}_{project_id}"

            directory = project_path(folder)

            for subfolder in [
                "data",
                "models",
                "reports"
            ]:

                os.makedirs(
                    os.path.join(directory, subfolder),
                    exist_ok=True
                )

            config = {
                "project_id": project_id,
                "project_name": name.strip(),
                "description": description,
                "model_type": model_type,
                "algorithm": algorithm,
                "target_column": target_column.strip(),
                "id_column": id_column.strip() or None,
                "model_filename": "model.pkl",
                "preprocessor_filename": "preprocessor.pkl",
                "metadata_filename": "metadata.pkl",
                "baseline_metrics_filename": "baseline_metrics.json",
                "created_at": datetime.now().isoformat(),
                "status": "Created"
            }

            with open(
                os.path.join(directory, "config.json"),
                "w"
            ) as file:

                json.dump(
                    config,
                    file,
                    indent=4
                )

            st.session_state["selected_project"] = folder

            st.success(
                "Project created successfully!"
            )

            st.rerun()


# ============================================================
# 9. UPLOAD DATASETS
# ============================================================

elif page == "Upload Dataset":

    st.header("Dataset Management")

    if not selected_project:

        st.warning(
            "Create a project first."
        )

    else:

        data_dir = project_directory(
            selected_folder,
            "data"
        )

        dataset_type = st.selectbox(
            "Dataset Type",
            [
                "Reference Dataset",
                "Current Dataset",
                "Actual Labels"
            ]
        )

        uploaded = st.file_uploader(
            "Upload CSV file",
            type=["csv"],
            key=f"dataset_{selected_folder}_{dataset_type}"
        )

        if uploaded:

            try:

                dataframe = pd.read_csv(uploaded)

                st.subheader("Dataset Preview")

                st.dataframe(
                    dataframe.head(10),
                    use_container_width=True
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Rows",
                    len(dataframe)
                )

                col2.metric(
                    "Columns",
                    len(dataframe.columns)
                )

                st.write(
                    "Columns:",
                    ", ".join(
                        dataframe.columns.astype(str)
                    )
                )

                if st.button("Save Dataset"):

                    filenames = {
                        "Reference Dataset": "reference_data.csv",
                        "Current Dataset": "current_data.csv",
                        "Actual Labels": "actual_labels.csv"
                    }

                    destination = os.path.join(
                        data_dir,
                        filenames[dataset_type]
                    )

                    dataframe.to_csv(
                        destination,
                        index=False
                    )

                    st.success(
                        f"{filenames[dataset_type]} saved."
                    )

                    st.rerun()

            except Exception as error:

                st.error(
                    f"Unable to read CSV: {error}"
                )

        st.divider()

        st.subheader("Uploaded Datasets")

        if os.path.isdir(data_dir):

            for filename in os.listdir(data_dir):

                if filename.lower().endswith(".csv"):

                    st.write(f"📄 {filename}")


# ============================================================
# 10. MODEL ARTIFACTS
# ============================================================

elif page == "Model Artifacts":

    st.header("Model Artifact Management")

    if not selected_project:

        st.warning(
            "Create a project first."
        )

    else:

        models_dir = project_directory(
            selected_folder,
            "models"
        )

        st.info(
            "Upload the trained model, its matching preprocessor, "
            "metadata and baseline metrics."
        )

        model_file = st.file_uploader(
            "Trained Model (.pkl or .joblib)",
            type=["pkl", "joblib"],
            key=f"model_{selected_folder}"
        )

        preprocessor_file = st.file_uploader(
            "Preprocessor (.pkl or .joblib)",
            type=["pkl", "joblib"],
            key=f"preprocessor_{selected_folder}"
        )

        metadata_file = st.file_uploader(
            "Metadata (.pkl or .joblib)",
            type=["pkl", "joblib"],
            key=f"metadata_{selected_folder}"
        )

        metrics_file = st.file_uploader(
            "Baseline Metrics (.json)",
            type=["json"],
            key=f"metrics_{selected_folder}"
        )

        if st.button(
            "Save Model Artifacts",
            type="primary"
        ):

            if not all([
                model_file,
                preprocessor_file,
                metadata_file,
                metrics_file
            ]):

                st.error(
                    "Please upload all four artifacts."
                )

            else:

                try:

                    metrics = json.loads(
                        metrics_file.getvalue().decode("utf-8")
                    )

                    if not isinstance(metrics, dict):

                        raise ValueError(
                            "Baseline metrics must be a JSON object."
                        )

                    required_metrics = [
                        "Accuracy",
                        "Precision",
                        "Recall",
                        "F1_Score"
                    ]

                    if not all(
                        key in metrics
                        for key in required_metrics
                    ):

                        raise ValueError(
                            f"Baseline JSON must contain: "
                            f"{required_metrics}"
                        )

                    save_upload(
                        model_file,
                        os.path.join(
                            models_dir,
                            "model.pkl"
                        )
                    )

                    save_upload(
                        preprocessor_file,
                        os.path.join(
                            models_dir,
                            "preprocessor.pkl"
                        )
                    )

                    save_upload(
                        metadata_file,
                        os.path.join(
                            models_dir,
                            "metadata.pkl"
                        )
                    )

                    with open(
                        os.path.join(
                            models_dir,
                            "baseline_metrics.json"
                        ),
                        "w"
                    ) as file:

                        json.dump(
                            metrics,
                            file,
                            indent=4
                        )

                    st.success(
                        "All model artifacts saved successfully."
                    )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Unable to save artifacts: {error}"
                    )

        st.divider()

        st.subheader("Artifact Status")

        for label, exists in artifact_status(
            selected_folder
        ).items():

            if exists:
                st.success(f"{label}: Uploaded")

            else:
                st.warning(f"{label}: Missing")


# ============================================================
# 11. DASHBOARD
# ============================================================

elif page == "Dashboard":

    st.header("Model Health Dashboard")

    if not selected_project:

        st.warning(
            "Create a project first."
        )

    else:

        st.subheader(
            selected_project.get("project_name")
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Model Type",
            selected_project.get(
                "model_type",
                "N/A"
            )
        )

        col2.metric(
            "Algorithm",
            selected_project.get(
                "algorithm",
                "N/A"
            )
        )

        col3.metric(
            "Status",
            selected_project.get(
                "status",
                "N/A"
            )
        )

        data_dir = project_directory(
            selected_folder,
            "data"
        )

        reference_exists = os.path.isfile(
            os.path.join(
                data_dir,
                "reference_data.csv"
            )
        )

        current_exists = os.path.isfile(
            os.path.join(
                data_dir,
                "current_data.csv"
            )
        )

        statuses = artifact_status(
            selected_folder
        )

        st.subheader("Project Readiness")

        cols = st.columns(4)

        cols[0].metric(
            "Reference Dataset",
            "Uploaded" if reference_exists else "Missing"
        )

        cols[1].metric(
            "Current Dataset",
            "Uploaded" if current_exists else "Missing"
        )

        cols[2].metric(
            "Trained Model",
            "Uploaded" if statuses["Trained Model"] else "Missing"
        )

        cols[3].metric(
            "Preprocessor",
            "Uploaded" if statuses["Preprocessor"] else "Missing"
        )

        st.divider()

        st.subheader("Run Model Analysis")

        required_ready = (
            reference_exists
            and current_exists
            and all(statuses.values())
        )

        if not required_ready:

            st.warning(
                "Upload both datasets and all four model artifacts "
                "before running analysis."
            )

        elif st.button(
            "▶ Run Failure Analysis",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Running analysis. Please wait..."
                ):

                    result = run_analysis(
                        selected_folder
                    )

                st.session_state["analysis_output"] = (
                    result.stdout + "\n" + result.stderr
                )

                st.session_state["analysis_success"] = (
                    result.returncode == 0
                )

                st.rerun()

            except subprocess.TimeoutExpired:

                st.error(
                    "Analysis timed out after 30 minutes."
                )

            except Exception as error:

                st.error(
                    f"Unable to run analysis: {error}"
                )

        if "analysis_output" in st.session_state:

            if st.session_state.get("analysis_success"):

                st.success(
                    "Analysis completed successfully."
                )

            else:

                st.error(
                    "Analysis failed."
                )

            with st.expander("View Execution Logs"):

                st.code(
                    st.session_state["analysis_output"]
                )

        reports = get_reports(selected_folder)

        st.divider()

        st.header("Prediction Results")

        summary = reports["summary"]
        predictions = reports["predictions"]

        if summary and predictions is not None:

            col1, col2 = st.columns(2)

            col1.metric(
                "Total Predictions",
                f"{summary.get('total_predictions', 0):,}"
            )

            col2.metric(
                "Prediction Classes",
                len(
                    summary.get(
                        "prediction_distribution",
                        {}
                    )
                )
            )

            st.subheader("Prediction Distribution")

            distribution = summary.get(
                "prediction_distribution",
                {}
            )

            if distribution:

                chart = pd.DataFrame(
                    list(distribution.items()),
                    columns=["Prediction", "Count"]
                ).set_index("Prediction")

                st.bar_chart(chart)

            st.dataframe(
                predictions.head(100),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Predictions CSV",
                predictions.to_csv(
                    index=False
                ).encode("utf-8"),
                "predictions.csv",
                "text/csv",
                key=f"download_predictions_{selected_folder}"
            )

            st.caption(
                "Predictions are model outputs, not confirmed actual outcomes."
            )

        else:

            st.info(
                "Run analysis to view prediction results."
            )

        st.divider()

        st.header("Performance Monitoring")

        performance = reports["performance"]

        if performance and performance.get("current_metrics"):

            metrics = performance["current_metrics"]

            cols = st.columns(4)

            for col, metric in zip(
                cols,
                [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1_Score"
                ]
            ):

                col.metric(
                    metric.replace("_", " "),
                    f"{metrics.get(metric, 0) * 100:.2f}%"
                )

            status = performance.get(
                "performance_status",
                "Unknown"
            )

            if status == "Performance Degradation":

                st.error(status)

            elif status == "Performance Improved":

                st.success(status)

            else:

                st.info(status)

        else:

            st.info(
                "Performance is not evaluated. Actual target labels "
                "are required."
            )

        st.divider()

        st.header("Final Agent Decision")

        final_report = reports["final"]

        if final_report:

            st.write(
                "Performance Status:",
                final_report.get(
                    "performance_status",
                    "Not Evaluated"
                )
            )

            st.write(
                "Mitigation Decision:",
                final_report.get(
                    "mitigation_decision",
                    "Pending User Selection"
                )
            )

        else:

            st.info(
                "Run analysis to view the final report."
            )


# ============================================================
# 12. MODEL MONITORING
# ============================================================

elif page == "Model Monitoring":

    st.header("Model Monitoring")

    if not selected_project:

        st.warning(
            "Create a project first."
        )

    else:

        reports = get_reports(
            selected_folder
        )

        show_report(
            "Data Drift Report",
            reports["drift"]
        )

        show_report(
            "Missing Values Report",
            reports["missing"]
        )

        show_report(
            "Outlier Detection Report",
            reports["outliers"]
        )

        show_report(
            "Prediction Report",
            reports["predictions"]
        )


# ============================================================
# 13. ROOT-CAUSE DIAGNOSIS
# ============================================================

elif page == "Root-Cause Diagnosis":

    st.header("Root-Cause Diagnosis")

    if not selected_project:

        st.warning(
            "Create a project first."
        )

    else:

        reports = get_reports(
            selected_folder
        )

        diagnosis = reports["diagnosis"]

        show_report(
            "Diagnosis Report",
            diagnosis
        )

        if diagnosis is not None and not diagnosis.empty:

            st.subheader("Detected Issues")

            for _, row in diagnosis.iterrows():

                st.warning(
                    f"{row['Failure_Type']} — "
                    f"{row['Affected_Features']}"
                )

                st.write(
                    row["Details"]
                )


# ============================================================
# 14. MITIGATION RESULTS
# ============================================================

elif page == "Mitigation Results":

    st.header("Mitigation Results")

    st.caption(
        "Review detected issues, select mitigation actions "
        "and validate the candidate dataset."
    )

    if not selected_project:

        st.warning(
            "Create a project first."
        )

    else:

        reports = get_reports(
            selected_folder
        )

        # ----------------------------------------------------
        # RECOMMENDATIONS
        # ----------------------------------------------------

        show_report(
            "Mitigation Recommendations",
            reports["recommendations"]
        )

        st.divider()

        # ----------------------------------------------------
        # DETECTED ISSUES
        # ----------------------------------------------------

        st.subheader("Select Mitigation Actions")

        diagnosis = reports["diagnosis"]

        if diagnosis is None or diagnosis.empty:

            st.info(
                "Run Failure Analysis from the Dashboard "
                "before selecting mitigation actions."
            )

        else:

            detected_issues = set(
                diagnosis["Failure_Type"]
                .dropna()
                .astype(str)
                .tolist()
            )

            st.write(
                "Select the data-quality actions you want to apply."
            )

            selected_issues = []

            if "Missing Values" in detected_issues:

                if st.checkbox(
                    "Apply Missing Value Mitigation",
                    key=f"missing_{selected_folder}"
                ):

                    selected_issues.append(
                        "Missing Values"
                    )

            else:

                st.info(
                    "Missing-value issue was not detected."
                )

            if "Outliers" in detected_issues:

                if st.checkbox(
                    "Apply Outlier Mitigation",
                    key=f"outliers_{selected_folder}"
                ):

                    selected_issues.append(
                        "Outliers"
                    )

            else:

                st.info(
                    "Outlier issue was not detected."
                )

            # Drift and performance require investigation.
            # They are not directly transformed by the current engine.

            if "Data Drift" in detected_issues:

                st.warning(
                    "Data drift was detected. Investigate the affected "
                    "features before deciding on retraining or other action. "
                    "This option does not automatically modify the data."
                )

            if "Performance Degradation" in detected_issues:

                st.warning(
                    "Performance degradation was detected. Review the "
                    "model and actual labels before deciding on retraining."
                )

            st.divider()

            # ------------------------------------------------
            # APPLY SELECTED MITIGATIONS
            # ------------------------------------------------

            if st.button(
                "Apply Selected Mitigations",
                type="primary",
                use_container_width=True
            ):

                if not selected_issues:

                    st.warning(
                        "Select at least one supported mitigation action."
                    )

                else:

                    try:

                        with st.spinner(
                            "Applying selected mitigations and validating..."
                        ):

                            result = run_selected_mitigations(
                                selected_folder,
                                selected_issues
                            )

                        st.session_state["mitigation_output"] = (
                            result.stdout + "\n" + result.stderr
                        )

                        st.session_state["mitigation_success"] = (
                            result.returncode == 0
                        )

                        st.rerun()

                    except subprocess.TimeoutExpired:

                        st.error(
                            "Mitigation process timed out."
                        )

                    except Exception as error:

                        st.error(
                            f"Unable to apply mitigation: {error}"
                        )

            if "mitigation_output" in st.session_state:

                if st.session_state.get("mitigation_success"):

                    st.success(
                        "Mitigation process completed."
                    )

                else:

                    st.error(
                        "Mitigation process failed."
                    )

                with st.expander(
                    "View Mitigation Execution Logs"
                ):

                    st.code(
                        st.session_state["mitigation_output"]
                    )

        st.divider()

        # ----------------------------------------------------
        # VALIDATION RESULTS
        # ----------------------------------------------------

        st.subheader("Mitigation Validation")

        # Reload reports after mitigation execution

        reports = get_reports(
            selected_folder
        )

        validation = reports["validation"]

        if validation:

            decision = validation.get(
                "decision",
                "Not Evaluated"
            )

            reason = validation.get(
                "reason",
                ""
            )

            if decision == "Accept Mitigation":

                st.success(
                    f"Decision: {decision}"
                )

            elif decision == "Reject Mitigation":

                st.warning(
                    f"Decision: {decision}"
                )

            else:

                st.info(
                    f"Decision: {decision}"
                )

            if reason:

                st.write(
                    "**Reason:**",
                    reason
                )

            st.divider()

            show_metric_comparison(
                validation
            )

            st.divider()

            with st.expander(
                "View Detailed Validation Report"
            ):

                st.write(
                    "Original Model Metrics"
                )

                st.json(
                    validation.get(
                        "original_metrics",
                        {}
                    )
                )

                st.write(
                    "Mitigated Candidate Metrics"
                )

                st.json(
                    validation.get(
                        "mitigated_metrics",
                        {}
                    )
                )

                st.write(
                    "Performance Changes"
                )

                st.json(
                    validation.get(
                        "performance_changes",
                        {}
                    )
                )

        else:

            st.info(
                "Mitigation performance validation is not available. "
                "Actual target labels are required to compare performance."
            )

            final_report = reports["final"]

            if final_report:

                st.write(
                    "Current Decision:",
                    final_report.get(
                        "mitigation_decision",
                        "Pending User Selection"
                    )
                )

        st.divider()

        # ----------------------------------------------------
        # MITIGATION LOG
        # ----------------------------------------------------

        st.subheader("Applied Mitigation Actions")

        mitigation_log = reports["mitigation_log"]

        if mitigation_log is not None:

            st.dataframe(
                mitigation_log,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No mitigation actions have been applied yet."
            )

        st.divider()

        # ----------------------------------------------------
        # CANDIDATE DATASET
        # ----------------------------------------------------

        st.subheader("Mitigated Candidate Dataset")

        mitigated_data = reports["mitigated_data"]

        if mitigated_data is not None:

            st.success(
                "Candidate dataset generated successfully."
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Rows",
                len(mitigated_data)
            )

            col2.metric(
                "Columns",
                len(mitigated_data.columns)
            )

            st.dataframe(
                mitigated_data.head(100),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Mitigated Dataset",
                mitigated_data.to_csv(
                    index=False
                ).encode("utf-8"),
                "mitigated_current_data.csv",
                "text/csv",
                key=f"download_mitigated_{selected_folder}"
            )

        else:

            st.info(
                "The candidate dataset will appear here after "
                "you apply a mitigation action."
            )


# ============================================================
# 15. HISTORICAL MONITORING
# ============================================================

elif page == "Historical Monitoring":

    st.header("Historical Monitoring")

    st.caption(
        "Review previous monitoring executions and track changes "
        "in data quality, model performance and mitigation decisions."
    )

    if not selected_project:

        st.warning(
            "Create a project first."
        )

    else:

        history = get_reports(
            selected_folder
        )["history"]

        if history is None or history.empty:

            st.info(
                "No monitoring history is available yet. "
                "Run Failure Analysis from the Dashboard to create "
                "the first historical record."
            )

        else:

            history = history.copy()

            # ------------------------------------------------
            # DATA PREPARATION
            # ------------------------------------------------

            if "timestamp" in history.columns:

                history["timestamp"] = pd.to_datetime(
                    history["timestamp"],
                    errors="coerce"
                )

                history = history.sort_values(
                    "timestamp",
                    na_position="last"
                ).reset_index(drop=True)

            numeric_columns = [
                "reference_rows",
                "current_rows",
                "detected_issue_count",
                "recommendation_count"
            ]

            for column in numeric_columns:

                if column in history.columns:

                    history[column] = pd.to_numeric(
                        history[column],
                        errors="coerce"
                    )

            history["Execution"] = [
                f"Run {i + 1}"
                for i in range(len(history))
            ]

            latest = history.iloc[-1]

            # ------------------------------------------------
            # MONITORING SUMMARY
            # ------------------------------------------------

            st.subheader("Monitoring Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Executions",
                len(history)
            )

            col2.metric(
                "Latest Detected Issues",
                int(latest["detected_issue_count"])
                if pd.notna(
                    latest.get("detected_issue_count")
                )
                else 0
            )

            col3.metric(
                "Latest Recommendations",
                int(latest["recommendation_count"])
                if pd.notna(
                    latest.get("recommendation_count")
                )
                else 0
            )

            col4.metric(
                "Latest Performance",
                str(
                    latest.get(
                        "performance_status",
                        "Not Evaluated"
                    )
                )
            )

            st.divider()

            # ------------------------------------------------
            # DETECTED ISSUES OVER TIME
            # ------------------------------------------------

            st.subheader(
                "Detected Issues Over Time"
            )

            if "detected_issue_count" in history.columns:

                issue_chart = history[
                    [
                        "Execution",
                        "detected_issue_count"
                    ]
                ].dropna().set_index("Execution")

                if not issue_chart.empty:

                    st.bar_chart(issue_chart)

                    st.caption(
                        "Each bar represents the number of detected "
                        "issues during one monitoring execution."
                    )

                else:

                    st.info(
                        "Issue trend data is unavailable."
                    )

            else:

                st.info(
                    "Detected issue count is unavailable."
                )

            st.divider()

            # ------------------------------------------------
            # MODEL PERFORMANCE OVER TIME
            # ------------------------------------------------

            st.subheader(
                "Model Performance Over Time"
            )

            performance_rows = []

            if "performance_metrics" in history.columns:

                for _, record in history.iterrows():

                    raw_metrics = record.get(
                        "performance_metrics"
                    )

                    if isinstance(raw_metrics, str):

                        try:

                            parsed_metrics = json.loads(
                                raw_metrics
                            )

                            current_metrics = parsed_metrics.get(
                                "current_metrics",
                                {}
                            )

                            performance_row = {
                                "Execution": record["Execution"]
                            }

                            for metric in [
                                "Accuracy",
                                "Precision",
                                "Recall",
                                "F1_Score"
                            ]:

                                if metric in current_metrics:

                                    performance_row[
                                        metric.replace("_", " ")
                                    ] = (
                                        float(
                                            current_metrics[metric]
                                        ) * 100
                                    )

                            if len(performance_row) > 1:

                                performance_rows.append(
                                    performance_row
                                )

                        except (
                            json.JSONDecodeError,
                            TypeError,
                            ValueError
                        ):

                            continue

                    elif isinstance(raw_metrics, dict):

                        current_metrics = raw_metrics.get(
                            "current_metrics",
                            {}
                        )

                        performance_row = {
                            "Execution": record["Execution"]
                        }

                        for metric in [
                            "Accuracy",
                            "Precision",
                            "Recall",
                            "F1_Score"
                        ]:

                            if metric in current_metrics:

                                performance_row[
                                    metric.replace("_", " ")
                                ] = (
                                    float(
                                        current_metrics[metric]
                                    ) * 100
                                )

                        if len(performance_row) > 1:

                            performance_rows.append(
                                performance_row
                            )

            if performance_rows:

                performance_history = pd.DataFrame(
                    performance_rows
                ).set_index("Execution")

                st.line_chart(
                    performance_history,
                    y_label="Percentage"
                )

                st.caption(
                    "Performance metrics are displayed as percentages. "
                    "Only executions with actual labels and baseline "
                    "metrics are included."
                )

            else:

                st.info(
                    "No historical performance metrics are available. "
                    "Actual labels are required to evaluate model performance."
                )

            st.divider()

            # ------------------------------------------------
            # MITIGATION DECISIONS
            # ------------------------------------------------

            st.subheader(
                "Mitigation Decisions"
            )

            if "mitigation_decision" in history.columns:

                decision_counts = (
                    history["mitigation_decision"]
                    .fillna("Unknown")
                    .value_counts()
                )

                if not decision_counts.empty:

                    st.bar_chart(
                        decision_counts.rename("Executions")
                    )

                else:

                    st.info(
                        "No mitigation decisions available."
                    )

            else:

                st.info(
                    "Mitigation decision history is unavailable."
                )

            st.divider()

            # ------------------------------------------------
            # FULL HISTORY TABLE
            # ------------------------------------------------

            st.subheader(
                "Monitoring Execution History"
            )

            display_history = history.drop(
                columns=[
                    "Execution",
                    "performance_metrics"
                ],
                errors="ignore"
            )

            st.dataframe(
                display_history,
                use_container_width=True,
                hide_index=True
            )

            # ------------------------------------------------
            # DOWNLOAD HISTORY
            # ------------------------------------------------

            download_history = history.drop(
                columns=["Execution"],
                errors="ignore"
            )

            st.download_button(
                label="Download Monitoring History CSV",
                data=download_history.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="monitoring_history.csv",
                mime="text/csv",
                key=f"download_history_{selected_folder}"
            )

            st.caption(
                "Each row represents one monitoring execution. "
                "Every project maintains its own history."
            )
