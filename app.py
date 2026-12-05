
import streamlit as st
import pandas as pd
import numpy as np
import json
import xgboost as xgb
import shap

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="CI/CD Failure Prediction",
    page_icon="🔍",
    layout="wide"
)

# ---------------------------------
# LOAD PROJECT FILES
# ---------------------------------

@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model("pipeline_failure_model.json")
    return model

@st.cache_data
def load_data():
    data = pd.read_csv("ghalogs_features_step2.zip", compression="zip")
    warnings = pd.read_csv("early_warning_report.csv")
    high_warnings = pd.read_csv("early_warnings_only.csv")
    shap_data = pd.read_csv("shap_global_importance.csv")

    with open("feature_config.json", "r") as f:
        config = json.load(f)

    return data, warnings, high_warnings, shap_data, config

model = load_model()
df, warning_df, high_warning_df, shap_df, config = load_data()

FEATURES = config["features"]
THRESHOLD = config["threshold"]

# ---------------------------------
# VALIDATE DATA
# ---------------------------------

missing_features = [
    col for col in FEATURES if col not in df.columns
]

if missing_features:
    st.error(f"Missing model features: {missing_features}")
    st.stop()

# ---------------------------------
# DASHBOARD HEADER
# ---------------------------------

st.title("🔍 CI/CD Pipeline Failure Prediction")
st.caption(
    "Machine Learning Based Failure Prediction "
    "with Explainable AI and Early Warning"
)

st.success("Model and project datasets loaded successfully!")

# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Overview",
        "Failure Prediction",
        "Historical Analysis",
        "Early Warning Reports",
        "SHAP Explainability"
    ]
)

# ---------------------------------
# OVERVIEW
# ---------------------------------

if page == "Overview":

    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Pipeline Runs", f"{len(df):,}")
    col2.metric("Repositories", f"{df['repo_name'].nunique():,}")
    col3.metric("Actual Failures", f"{int(df['failed'].sum()):,}")
    col4.metric("Model Features", len(FEATURES))

    st.divider()

    st.subheader("Pipeline Outcome Distribution")

    outcome_counts = df["conclusion"].value_counts()

    st.bar_chart(outcome_counts)

    st.subheader("Early Warning Risk Distribution")

    risk_counts = warning_df["risk_level"].value_counts()

    st.bar_chart(risk_counts)

    st.subheader("Prediction Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Low Risk",
        f"{(warning_df['risk_level'] == 'LOW').sum():,}"
    )

    col2.metric(
        "Medium Risk",
        f"{(warning_df['risk_level'] == 'MEDIUM').sum():,}"
    )

    col3.metric(
        "High Risk",
        f"{(warning_df['risk_level'] == 'HIGH').sum():,}"
    )

# ---------------------------------
# FAILURE PREDICTION
# ---------------------------------

elif page == "Failure Prediction":

    st.header("Pipeline Failure Prediction")

    st.write(
        "Select a repository and pipeline run. "
        "The system automatically loads its model features."
    )

    repositories = sorted(warning_df["repo_name"].dropna().unique())

    selected_repo = st.selectbox(
        "Select Repository",
        repositories
    )

    repo_warnings = warning_df[
        warning_df["repo_name"] == selected_repo
    ].copy()

    repo_warnings = repo_warnings.reset_index(drop=True)

    selected_index = st.selectbox(
        "Select Pipeline Run",
        range(len(repo_warnings)),
        format_func=lambda i: (
            f"Run #{repo_warnings.loc[i, 'run_number']} "
            f"| {str(repo_warnings.loc[i, 'head_sha'])[:8]}"
        )
    )

    selected_run = repo_warnings.iloc[selected_index]

    matching_rows = df[
        (df["repo_name"] == selected_run["repo_name"]) &
        (df["run_number"] == selected_run["run_number"]) &
        (df["head_sha"] == selected_run["head_sha"])
    ]

    if matching_rows.empty:

        st.error("Could not find matching feature data for this run.")

    else:

        selected_features = matching_rows.iloc[[0]][FEATURES]

        probability = model.predict_proba(
            selected_features
        )[0][1]

        predicted_status = (
            "LIKELY FAILURE"
            if probability >= THRESHOLD
            else "LIKELY SUCCESS"
        )

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric(
            "Failure Probability",
            f"{probability * 100:.2f}%"
        )

        col2.metric(
            "Predicted Status",
            predicted_status
        )

        st.progress(float(probability))

        st.subheader("Model Explanation")

        st.write(
            "This prediction uses the 35 features "
            "already prepared in the dataset."
        )

        st.write("Repository:", selected_repo)
        st.write("Run Number:", selected_run["run_number"])

        st.subheader("Suggested Action")

        st.write(selected_run["suggested_action"])

        st.subheader("Top Contributing Factors")

        st.write(selected_run["top_factors"])

        with st.expander("View actual outcome (retrospective comparison)"):

            st.write(
                "Actual outcome:",
                "FAILURE" if int(selected_run["actual_failed"]) == 1
                else "SUCCESS"
            )

            st.caption(
                "This is the recorded historical outcome, "
                "not an input to the prediction."
            )

# ---------------------------------
# HISTORICAL ANALYSIS
# ---------------------------------

elif page == "Historical Analysis":

    st.header("Historical Pipeline Analysis")

    repositories = sorted(df["repo_name"].dropna().unique())

    selected_repo = st.selectbox(
        "Choose Repository",
        repositories
    )

    history = df[
        df["repo_name"] == selected_repo
    ].copy()

    history = history.sort_values(
        "created_at"
    )

    st.metric(
        "Total Recorded Runs",
        f"{len(history):,}"
    )

    st.subheader("Historical Pipeline Outcomes")

    st.bar_chart(
        history["conclusion"].value_counts()
    )

    history_columns = [
        "run_number",
        "created_at",
        "conclusion",
        "prev_run_failed",
        "fail_rate_last5",
        "fail_rate_last10",
        "fail_streak",
        "runs_so_far"
    ]

    st.dataframe(
        history[history_columns],
        use_container_width=True
    )

# ---------------------------------
# EARLY WARNING REPORTS
# ---------------------------------

elif page == "Early Warning Reports":

    st.header("Early Warning Reports")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Warnings", f"{len(warning_df):,}")
    col2.metric("High-Risk Records", f"{len(high_warning_df):,}")
    col3.metric(
        "Actual Failures in Report",
        f"{int(warning_df['actual_failed'].sum()):,}"
    )

    st.subheader("Filter by Risk Level")

    risk_filter = st.selectbox(
        "Choose Risk Level",
        ["ALL", "HIGH", "MEDIUM", "LOW"]
    )

    filtered = warning_df.copy()

    if risk_filter != "ALL":
        filtered = filtered[
            filtered["risk_level"] == risk_filter
        ]

    st.dataframe(
        filtered[
            [
                "repo_name",
                "run_number",
                "risk_prob",
                "risk_level",
                "probable_category",
                "suggested_action"
            ]
        ],
        use_container_width=True
    )

    st.download_button(
        "Download Filtered Warnings",
        filtered.to_csv(index=False),
        file_name="filtered_early_warnings.csv",
        mime="text/csv"
    )

# ---------------------------------
# SHAP EXPLAINABILITY
# ---------------------------------

elif page == "SHAP Explainability":

    st.header("Explainable AI - SHAP")

    st.write(
        "Global feature importance shows which features "
        "contribute most to model predictions across the dataset."
    )

    shap_display = shap_df.copy()

    shap_display = shap_display.rename(
        columns={
            "Unnamed: 0": "Feature",
            "mean_abs_shap": "Mean Absolute SHAP"
        }
    )

    shap_display = shap_display.sort_values(
        "Mean Absolute SHAP",
        ascending=False
    )

    st.subheader("Global Feature Importance")

    st.bar_chart(
        shap_display.set_index("Feature")[
            "Mean Absolute SHAP"
        ].head(15)
    )

    st.dataframe(
        shap_display,
        use_container_width=True
    )

    st.caption(
        "SHAP values describe feature contributions "
        "to model predictions; they do not establish causation."
    )

# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Research Project | CI/CD Pipeline Failure Prediction "
    "and Explainable AI"
)
