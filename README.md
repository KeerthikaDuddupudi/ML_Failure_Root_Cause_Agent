# ML Failure Root-Cause Agent

**An Agentic Framework for Diagnosing and Mitigating Machine Learning Model Degradation**

## 1. Project Overview

The ML Failure Root-Cause Agent is a Streamlit-based application designed to monitor machine learning models, identify possible data-quality issues, investigate probable causes of model degradation, and recommend suitable mitigation actions.

The application supports:

- Data drift detection
- Missing-value detection
- Outlier detection
- Model prediction generation
- Classification performance monitoring
- Root-cause diagnosis
- Mitigation recommendations
- User-selected missing-value and outlier mitigation
- Before-and-after mitigation validation
- Historical monitoring

The application uses an existing trained classification model. It does not train a new model when running the monitoring workflow.

## 2. Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Joblib
- JSON and CSV
- Statistical methods for monitoring and data-quality analysis

## 3. Project Structure

```text
ML-Failure-Root-Cause-Agent/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── data_descriptions.csv
│   ├── test.csv
│   └── train.csv
│
├── models/
│   ├── baseline_metrics.json
│   ├── churn_metadata.pkl
│   ├── churn_preprocessor.pkl
│   ├── properly_mitigated_preprocessor.pkl
│   ├── random_forest_baseline.pkl
│   ├── random_forest_outlier_mitigated.pkl
│   └── random_forest_properly_mitigated.pkl
│
├── projects/
│   └── Project-specific folders
│
├── reports/
│   └── Generated reports
│
├── src/
│   ├── agent.py
│   ├── drift_detection.py
│   ├── missing_value_detection.py
│   ├── mitigation_engine.py
│   ├── mitigation_validation.py
│   ├── monitoring_pipeline.py
│   ├── outlier_detection.py
│   ├── outlier_mitigation.py
│   ├── performance_monitoring.py
│   └── root_cause_diagnosis.py
│
├── app.py
├── run_agent.py
├── predict.py
├── prepare_evaluation.py
├── requirements.txt
└── .gitignore
```

**Important:** The `venv/` folder should not be pushed to GitHub. Every team member creates their own virtual environment.

## 4. Prerequisites

Install the following before starting:

- Python installed on your computer
- Git
- Visual Studio Code or another Python IDE
- Internet connection for installing Python dependencies

Check Python and Git:

```bash
python --version
git --version
```

## 5. Clone the Repository

Open PowerShell or the VS Code terminal.

```bash
git clone https://github.com/KeerthikaDuddupudi/ML_Failure_Root_Cause_Agent.git
```

Move into the project directory:

```bash
cd YOUR_PROJECT_FOLDER
```

Replace the repository URL and folder name with the actual values.

## 6. Create a Virtual Environment

A virtual environment keeps the project's Python packages separate from other Python projects on your computer.

Create the environment:

```bash
python -m venv venv
```

### Activate the virtual environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
venv\Scripts\activate.bat
```

After activation, you should see `(venv)` at the beginning of your terminal line.

### If PowerShell blocks activation

You can use Command Prompt instead, or run this command in the current PowerShell session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate:

```powershell
.\venv\Scripts\Activate.ps1
```

## 7. Install Project Dependencies

First, upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the exact package versions listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Wait until installation is complete.

Verify the installed packages:

```bash
python -m pip list
```

To check the installed Streamlit version:

```bash
streamlit --version
```

**Important:** Do not independently upgrade NumPy, Pandas, Scikit-learn or other project dependencies. Use the versions specified in `requirements.txt` to maintain compatibility.

## 8. Run the Application

Make sure your virtual environment is activated.

Run:

```bash
streamlit run app.py
```

Streamlit will start the application and display a local URL in the terminal. Open that URL in your browser. It is commonly:

```text
http://localhost:8501
```

Keep the terminal running while using the application.

To stop the application, press:

```text
Ctrl + C
```

## 9. Application Workflow

The application contains the following navigation sections:

1. Dashboard
2. Create New Project
3. Upload Dataset
4. Model Artifacts
5. Model Monitoring
6. Root-Cause Diagnosis
7. Mitigation Results
8. Historical Monitoring

Follow the steps below in order.

### Step 1: Create a New Project

1. Open the application.
2. Select **Create New Project** from the sidebar.
3. Enter the Project Name.
4. Enter a short Project Description.
5. Select the Model Type: Classification.
6. Select the Algorithm: Random Forest.
7. Enter the Target Column name.
8. Enter the ID Column name if your dataset contains one.
9. Click **Create Project**.

Example:

| Field | Example |
|---|---|
| Project Name | Customer Churn Prediction |
| Description | Customer churn model monitoring |
| Model Type | Classification |
| Algorithm | Random Forest |
| Target Column | Churn |
| ID Column | CustomerID |

The project will be created inside the `projects/` directory.

Each project has its own `data/`, `models/` and `reports/` folders.

### Step 2: Upload Datasets

Select **Upload Dataset** from the sidebar.

The application provides three dataset types.

**A. Reference Dataset**

Upload the historical or baseline dataset used as the reference distribution for monitoring.

The application saves it as:

```text
reference_data.csv
```

**B. Current Dataset**

Upload the latest dataset that you want to monitor and generate predictions for.

The application saves it as:

```text
current_data.csv
```

**C. Actual Labels (Optional)**

Upload actual target values separately if they are not already present in the current dataset.

The application saves them as:

```text
actual_labels.csv
```

After selecting a CSV:

1. Check the dataset preview.
2. Verify the row count.
3. Verify the column count.
4. Check the column names.
5. Click **Save Dataset**.

#### Dataset requirements

- Upload CSV files.
- The reference and current datasets must contain the feature columns expected by the uploaded model metadata.
- Column names must match the model's training feature names.
- The current dataset must contain the features required for prediction.
- If actual labels are uploaded separately, the target column must be present.
- If an ID column is configured and available in both datasets, the application uses it to match actual labels.
- If no usable ID column is available, actual labels must have the same number of rows and corresponding row order as the current dataset.

**Note:** Actual labels are optional for prediction and data-quality monitoring, but they are needed to calculate classification performance metrics and validate mitigation performance.

### Step 3: Upload Model Artifacts

Select **Model Artifacts** from the sidebar.

You must upload all four artifacts.

| Application field | Required artifact |
|---|---|
| Trained Model | Your trained classification model (`.pkl` or `.joblib`) |
| Preprocessor | Matching preprocessing object (`.pkl` or `.joblib`) |
| Metadata | Matching metadata file (`.pkl` or `.joblib`) |
| Baseline Metrics | Baseline performance metrics (`.json`) |

For example, the files in your existing `models/` directory may include:

- `random_forest_baseline.pkl`
- `churn_preprocessor.pkl`
- `churn_metadata.pkl`
- `baseline_metrics.json`

Choose the correct matching artifacts for the same model and preprocessing pipeline. Do not assume that similarly named files from different experiments are interchangeable.

After selecting the four files:

1. Click **Save Model Artifacts**.
2. Check the Artifact Status section.
3. Confirm that all four items show Uploaded.

The application stores the uploaded files in the selected project's `models/` folder using these standard filenames:

```text
models/
├── model.pkl
├── preprocessor.pkl
├── metadata.pkl
└── baseline_metrics.json
```

The baseline metrics JSON must contain these keys:

```json
{
    "Accuracy": 0.0,
    "Precision": 0.0,
    "Recall": 0.0,
    "F1_Score": 0.0
}
```

Replace the example values with the actual baseline metric values for your model.

The metadata file must contain:

- `feature_columns`
- `numerical_columns`
- `categorical_columns`

These must match the model and preprocessing pipeline.

### Step 4: Run Failure Analysis

Open **Dashboard**.

Check the Project Readiness section. It should show:

- Reference Dataset: Uploaded
- Current Dataset: Uploaded
- Trained Model: Uploaded
- Preprocessor: Uploaded

The application also checks that the metadata and baseline metrics artifacts are present.

Once everything is ready:

1. Click **Run Failure Analysis**.
2. Wait for the analysis to finish.
3. Check the success or failure message.
4. Open **View Execution Logs** if you want to inspect the execution details.

The application runs the monitoring agent through `run_agent.py`.

The initial analysis generates predictions and examines the reference and current datasets for possible issues. It does not automatically apply mitigation.

### Step 5: Understand the Dashboard

After analysis, the Dashboard displays:

**Prediction Results**

- Total number of predictions
- Number of prediction classes
- Prediction distribution chart
- Prediction table

Click **Download Predictions CSV** to download the prediction results.

Remember: Predictions are model outputs, not confirmed actual outcomes.

**Performance Monitoring**

When actual target labels are available and valid, the application displays:

- Accuracy
- Precision
- Recall
- F1 Score

When actual labels are unavailable or cannot be evaluated, performance is shown as Not Evaluated.

**Final Agent Decision**

Displays the performance status and current mitigation decision.

### Step 6: Model Monitoring

Open **Model Monitoring**.

This section displays:

1. Data Drift Report
2. Missing Values Report
3. Outlier Detection Report
4. Prediction Report

Use these reports to understand changes in the current dataset compared with the reference dataset.

A missing report may be displayed as unavailable if the analysis has not generated it yet.

### Step 7: Root-Cause Diagnosis

Open **Root-Cause Diagnosis**.

This section displays the diagnosis report.

It presents detected issues, affected features and supporting details.

Use this information to understand the possible reasons behind the detected model or data-quality issues.

The diagnosis represents probable causes based on the available evidence, not proof of causation.

### Step 8: Mitigation Results

Open **Mitigation Results**.

First, review the **Mitigation Recommendations** table.

Then check the detected issues and select the supported actions.

The current application supports:

- Apply Missing Value Mitigation
- Apply Outlier Mitigation

Select the appropriate checkbox or checkboxes.

Click:

**Apply Selected Mitigations**

The application creates a separate candidate dataset and saves it as:

```text
reports/mitigated_current_data.csv
```

The original `current_data.csv` is preserved.

The same trained model and preprocessor are used to generate predictions for the original and candidate datasets. The model is not retrained during this process.

**Important:** Data drift and performance degradation may be displayed as issues requiring investigation. They are not direct data-transformation options in the current mitigation interface.

### Step 9: Understand Mitigation Validation

After mitigation, check the **Mitigation Validation** section.

When actual labels are available, the application compares:

- Original Model Metrics
- Mitigated Candidate Metrics
- Performance Changes

The results are displayed in a comparison table and chart.

Possible decisions include:

- Accept Mitigation
- Reject Mitigation
- Not Evaluated

If actual labels are unavailable, the candidate dataset can still be generated, but performance-based validation cannot be completed.

### Step 10: Download Mitigation Results

The Mitigation Results page provides the candidate dataset for download after mitigation.

Click:

**Download Mitigated Dataset**

You can also review the applied mitigation actions and their execution log.

### Step 11: Historical Monitoring

Open **Historical Monitoring**.

This section helps you review previous monitoring executions.

It displays:

- Total monitoring executions
- Latest detected issues
- Latest recommendations
- Latest performance status
- Detected issues over time
- Performance history, when evaluable
- Mitigation decisions
- Monitoring execution history

Click **Download Monitoring History CSV** to download the historical records.

Each project maintains its own monitoring history.

## 10. Important Generated Reports

The reports are stored in the selected project's `reports/` directory.

| Report | Purpose |
|---|---|
| `drift_report.csv` | Data drift findings |
| `missing_values_report.csv` | Missing-value analysis |
| `outlier_report.csv` | Outlier detection findings |
| `predictions.csv` | Model predictions |
| `performance_report.json` | Performance monitoring results |
| `root_cause_diagnosis.csv` | Detected issues and diagnosis details |
| `mitigation_recommendations.csv` | Recommended mitigation actions |
| `mitigated_current_data.csv` | Candidate dataset after selected mitigation |
| `mitigation_log.csv` | Record of applied mitigation actions |
| `mitigation_validation.json` | Before-and-after validation results |
| `final_agent_report.json` | Final agent decision and mitigation information |
| `monitoring_history.csv` | Historical monitoring records |

Reports are generated during the relevant application workflow. Not every report is available immediately after creating a project.

## 11. Running the Agent from the Terminal (Optional)

The application normally runs the agent through the Dashboard.

For developers who want to run the workflow directly, use:

```bash
python run_agent.py --project YOUR_PROJECT_FOLDER
```

To apply selected mitigation actions through the command line:

```bash
python run_agent.py --project YOUR_PROJECT_FOLDER --apply-mitigations --selected-issues "Missing Values,Outliers"
```

Replace `YOUR_PROJECT_FOLDER` with the actual project folder name created inside `projects/`.

## 12. Troubleshooting

**Problem: Python is not recognized**

Check that Python is installed and added to PATH. Restart the terminal and run:

```bash
python --version
```

**Problem: Virtual environment activation is blocked**

Use Command Prompt:

```cmd
venv\Scripts\activate.bat
```

**Problem: ModuleNotFoundError**

Confirm that the virtual environment is activated and install dependencies again:

```bash
python -m pip install -r requirements.txt
```

**Problem: Model artifact not found**

Open Model Artifacts and confirm that all four required artifacts have been uploaded and saved.

**Problem: Missing features error**

Check whether the reference and current datasets contain all the feature columns required by the uploaded metadata.

**Problem: Performance is Not Evaluated**

Check whether actual target labels are available, contain valid values and can be correctly matched to the current dataset.

**Problem: Streamlit command is not recognized**

Run Streamlit through Python:

```bash
python -m streamlit run app.py
```

## 13. Team Collaboration Using Git

Each team member should work on their assigned branch. Do not directly push development changes to `main`.

### Clone the repository

```bash
git clone https://github.com/KeerthikaDuddupudi/ML_Failure_Root_Cause_Agent.git
cd YOUR_PROJECT_FOLDER
```

### Fetch remote branches

```bash
git fetch origin
```

### Switch to your assigned branch

Example:

```bash
git switch name1
```

If Git does not automatically create a local tracking branch:

```bash
git switch --track origin/name1
```

### Get the latest changes from main

```bash
git pull origin main
```

If there are merge conflicts, resolve them before continuing.

### Check your branch and changes

```bash
git branch
git status
```

### Add and commit your changes

```bash
git add .
git commit -m "Describe your changes"
```

### Push your branch

```bash
git push -u origin name1
```

For later pushes:

```bash
git push
```

### Create a Pull Request

1. Open the repository on GitHub.
2. Select **Compare & pull request** for your branch.
3. Set the base branch to `main`.
4. Set the compare branch to your assigned branch.
5. Describe the changes.
6. Create the Pull Request.
7. Wait for the team lead to review the changes.
8. Make any requested corrections.
9. The Team lead will merge the approved Pull Request.

Do not push directly to `main`.

### Commit identity

Configure your own Git identity:

```bash
git config --global user.name "Your Name"
git config --global user.email "Your GitHub Email"
```

Use your own name and email. Do not use another team member's identity.

## 14. Important Team Instructions

- Always work on your assigned branch.
- Do not modify another person's files without coordinating first.
- Do not push directly to `main`.
- Do not upload your `venv/` folder.
- Do not upload unnecessary generated files or large datasets.
- Do not delete existing model artifacts without discussing with the Team Lead.
- Do not replace model and preprocessing files with artifacts from different training runs.
- Test your changes locally before opening a Pull Request.
- Explain what you changed in your Pull Request.
- Keep the original dataset unchanged when working on mitigation functionality.

## 15. Project Execution Summary

```text
Clone GitHub Repository
        |
        v
Create and Activate Virtual Environment
        |
        v
Install requirements.txt
        |
        v
Run app.py
        |
        v
Create New Project
        |
        v
Upload Reference and Current Datasets
        |
        v
Upload Four Model Artifacts
        |
        v
Run Failure Analysis
        |
        v
View Predictions and Monitoring Reports
        |
        v
Review Root-Cause Diagnosis
        |
        v
Select Supported Mitigation Actions
        |
        v
Generate Candidate Dataset
        |
        v
Validate Mitigation (if actual labels are available)
        |
        v
Review and Download Reports
        |
        v
View Historical Monitoring
```

---

**Remember:** Run the project inside the activated virtual environment and use the exact package versions in `requirements.txt`.