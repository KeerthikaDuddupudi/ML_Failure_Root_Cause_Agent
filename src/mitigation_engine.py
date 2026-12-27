
import ast
import pandas as pd


# ============================================================
# 1. GENERATE MITIGATION RECOMMENDATIONS
# ============================================================

def generate_mitigation_recommendations(diagnosis_report):

    recommendations = []

    actions = {
        "Data Drift": (
            "High",
            "Investigate changes in feature distributions. Check data "
            "sources, collection processes and incoming data quality. "
            "If drift persists, evaluate model performance using actual "
            "labels before considering retraining."
        ),

        "Missing Values": (
            "High",
            "Investigate why values are missing. Check whether missingness "
            "is random or systematic. Select a suitable imputation strategy "
            "and validate it before using the modified data."
        ),

        "Outliers": (
            "Medium",
            "Investigate extreme values to determine whether they are "
            "data errors or genuine observations. Consider capping only "
            "when justified and validate the candidate data or model."
        ),

        "Performance Degradation": (
            "High",
            "Investigate prediction errors, data quality, feature drift "
            "and affected segments. Evaluate threshold changes or retraining "
            "using validated labelled data. Compare candidate performance "
            "against the original model before deployment."
        )
    }

    if diagnosis_report is None or diagnosis_report.empty:

        return pd.DataFrame(
            columns=[
                "Detected_Issue",
                "Affected_Features",
                "Priority",
                "Recommended_Action"
            ]
        )

    for _, row in diagnosis_report.iterrows():

        issue = row["Failure_Type"]

        priority, action = actions.get(
            issue,
            (
                "Low",
                "Investigate the detected issue further."
            )
        )

        recommendations.append({
            "Detected_Issue": issue,
            "Affected_Features": row["Affected_Features"],
            "Priority": priority,
            "Recommended_Action": action
        })

    return pd.DataFrame(
        recommendations,
        columns=[
            "Detected_Issue",
            "Affected_Features",
            "Priority",
            "Recommended_Action"
        ]
    )


# ============================================================
# 2. GET AFFECTED FEATURES
# ============================================================

def get_affected_features(value):
    """
    Convert Affected_Features into a Python list.

    Supports:
    - Python lists
    - Tuples and sets
    - Comma-separated strings
    - String representations of Python lists
    - Empty or missing values
    """

    if isinstance(value, list):
        return value

    if isinstance(value, (tuple, set)):
        return list(value)

    if value is None:
        return []

    if not isinstance(value, (str, list, tuple, set)):

        try:

            if pd.isna(value):
                return []

        except (TypeError, ValueError):

            return []

    if isinstance(value, str):

        value = value.strip()

        if not value:
            return []

        try:

            parsed = ast.literal_eval(value)

            if isinstance(parsed, (list, tuple, set)):
                return list(parsed)

        except (ValueError, SyntaxError):

            pass

        return [
            feature.strip()
            for feature in value.split(",")
            if feature.strip()
        ]

    return []


# ============================================================
# 3. APPLY MISSING VALUE MITIGATION
# ============================================================

def apply_missing_value_mitigation(
    candidate_data,
    reference_data,
    features
):
    """
    Fill missing values using statistics calculated
    from the reference dataset.
    """

    logs = []

    for feature in features:

        if feature not in candidate_data.columns:

            logs.append({
                "Feature": feature,
                "Action": "Skipped",
                "Details": "Feature not found in candidate dataset."
            })

            continue

        if feature not in reference_data.columns:

            logs.append({
                "Feature": feature,
                "Action": "Skipped",
                "Details": "Feature not found in reference dataset."
            })

            continue

        missing_count = int(
            candidate_data[feature].isna().sum()
        )

        if missing_count == 0:

            logs.append({
                "Feature": feature,
                "Action": "Skipped",
                "Details": "No missing values found."
            })

            continue

        reference_values = reference_data[feature]

        # Numeric feature: use reference median

        if pd.api.types.is_numeric_dtype(
            candidate_data[feature]
        ):

            reference_values = pd.to_numeric(
                reference_values,
                errors="coerce"
            )

            fill_value = reference_values.median()

        # Categorical feature: use reference mode

        else:

            modes = reference_values.mode(
                dropna=True
            )

            fill_value = (
                modes.iloc[0]
                if not modes.empty
                else None
            )

        if fill_value is None or pd.isna(fill_value):

            logs.append({
                "Feature": feature,
                "Action": "Skipped",
                "Details": (
                    "No valid imputation value found "
                    "in reference dataset."
                )
            })

            continue

        candidate_data[feature] = (
            candidate_data[feature].fillna(fill_value)
        )

        logs.append({
            "Feature": feature,
            "Action": "Missing Value Imputation",
            "Details": (
                f"Filled {missing_count} missing values "
                f"using reference value {fill_value}."
            )
        })

    return candidate_data, logs


# ============================================================
# 4. APPLY OUTLIER MITIGATION
# ============================================================

def apply_outlier_mitigation(
    candidate_data,
    reference_data,
    features
):
    """
    Apply IQR-based capping using reference dataset limits.

    Low-cardinality numerical features are skipped because
    they may represent categorical or encoded values.
    """

    logs = []

    for feature in features:

        if feature not in candidate_data.columns:

            logs.append({
                "Feature": feature,
                "Action": "Skipped",
                "Details": "Feature not found in candidate dataset."
            })

            continue

        if feature not in reference_data.columns:

            logs.append({
                "Feature": feature,
                "Action": "Skipped",
                "Details": "Feature not found in reference dataset."
            })

            continue

        if not pd.api.types.is_numeric_dtype(
            candidate_data[feature]
        ):

            logs.append({
                "Feature": feature,
                "Action": "Skipped",
                "Details": "Feature is not numerical."
            })

            continue

        reference_values = pd.to_numeric(
            reference_data[feature],
            errors="coerce"
        ).dropna()

        if reference_values.empty:

            logs.append({
                "Feature": feature,
                "Action": "Skipped",
                "Details": "No valid numerical reference values."
            })

            continue

        # Skip binary and low-cardinality numerical features

        if reference_values.nunique() <= 10:

            logs.append({
                "Feature": feature,
                "Action": "Skipped",
                "Details": (
                    "Low-cardinality numerical feature. "
                    "IQR capping was not applied."
                )
            })

            continue

        q1 = reference_values.quantile(0.25)

        q3 = reference_values.quantile(0.75)

        iqr = q3 - q1

        if pd.isna(iqr) or iqr <= 0:

            logs.append({
                "Feature": feature,
                "Action": "Skipped",
                "Details": "Invalid or zero IQR."
            })

            continue

        lower_limit = q1 - (1.5 * iqr)

        upper_limit = q3 + (1.5 * iqr)

        original_values = pd.to_numeric(
            candidate_data[feature],
            errors="coerce"
        )

        capped_values = original_values.clip(
            lower=lower_limit,
            upper=upper_limit
        )

        changed_count = int(
            (
                original_values.notna()
                & (
                    original_values != capped_values
                )
            ).sum()
        )

        candidate_data[feature] = capped_values

        logs.append({
            "Feature": feature,
            "Action": "IQR Outlier Capping",
            "Details": (
                f"Capped {changed_count} values. "
                f"Lower limit: {lower_limit:.4f}, "
                f"Upper limit: {upper_limit:.4f}."
            )
        })

    return candidate_data, logs


# ============================================================
# 5. APPLY SELECTED MITIGATIONS
# ============================================================

def apply_mitigations(
    current_data,
    reference_data,
    diagnosis_report,
    selected_issues=None
):
    """
    Apply only user-selected mitigation actions.

    Supported automatic actions:
    1. Missing Values
    2. Outliers

    Data Drift and Performance Degradation are not
    automatically modified.

    Returns:
        candidate_data
        mitigation_log
    """

    # Preserve original dataset

    candidate_data = current_data.copy(
        deep=True
    )

    mitigation_log = []

    if diagnosis_report is None or diagnosis_report.empty:

        return candidate_data, pd.DataFrame(
            columns=[
                "Feature",
                "Action",
                "Details"
            ]
        )

    # Use all diagnosed issues only if selection is not provided

    if selected_issues is None:

        selected_issues = (
            diagnosis_report["Failure_Type"]
            .dropna()
            .unique()
            .tolist()
        )

    selected_issues = set(selected_issues)

    for _, row in diagnosis_report.iterrows():

        issue = row["Failure_Type"]

        if issue not in selected_issues:
            continue

        features = get_affected_features(
            row["Affected_Features"]
        )

        if not features:

            mitigation_log.append({
                "Feature": "Not Available",
                "Action": "Skipped",
                "Details": (
                    f"No affected features available for {issue}."
                )
            })

            continue

        # ----------------------------------------------------
        # MISSING VALUE MITIGATION
        # ----------------------------------------------------

        if issue == "Missing Values":

            candidate_data, logs = (
                apply_missing_value_mitigation(
                    candidate_data,
                    reference_data,
                    features
                )
            )

            mitigation_log.extend(logs)

        # ----------------------------------------------------
        # OUTLIER MITIGATION
        # ----------------------------------------------------

        elif issue == "Outliers":

            candidate_data, logs = (
                apply_outlier_mitigation(
                    candidate_data,
                    reference_data,
                    features
                )
            )

            mitigation_log.extend(logs)

        # ----------------------------------------------------
        # DATA DRIFT
        # ----------------------------------------------------

        elif issue == "Data Drift":

            mitigation_log.append({
                "Feature": ", ".join(
                    map(str, features)
                ),
                "Action": "Not Automatically Applied",
                "Details": (
                    "Data drift requires investigation. "
                    "No automatic data modification was performed."
                )
            })

        # ----------------------------------------------------
        # PERFORMANCE DEGRADATION
        # ----------------------------------------------------

        elif issue == "Performance Degradation":

            mitigation_log.append({
                "Feature": ", ".join(
                    map(str, features)
                ),
                "Action": "Not Automatically Applied",
                "Details": (
                    "Performance degradation requires evaluation "
                    "and possibly retraining using validated "
                    "labelled data."
                )
            })

        else:

            mitigation_log.append({
                "Feature": ", ".join(
                    map(str, features)
                ),
                "Action": "Not Automatically Applied",
                "Details": (
                    f"No automatic mitigation is implemented "
                    f"for issue: {issue}."
                )
            })

    mitigation_log = pd.DataFrame(
        mitigation_log,
        columns=[
            "Feature",
            "Action",
            "Details"
        ]
    )

    return candidate_data, mitigation_log
