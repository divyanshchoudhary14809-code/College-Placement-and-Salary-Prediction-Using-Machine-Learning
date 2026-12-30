from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model_utils import RAW_FILENAME, predict_salary, train_project

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / RAW_FILENAME

st.set_page_config(page_title="College Placement & Salary Prediction", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {max-width:1450px;padding-top:1.35rem;padding-bottom:2.5rem;}
.hero {padding:1.45rem 1.65rem;border:1px solid rgba(128,128,128,.24);border-radius:16px;margin-bottom:1.25rem;}
.hero-kicker {font-size:.76rem;letter-spacing:.14em;text-transform:uppercase;opacity:.72;font-weight:700;}
.hero h1 {font-size:2rem;margin:.35rem 0 .3rem 0;}
.hero p {margin:0;opacity:.82;}
div[data-testid="stMetric"] {border:1px solid rgba(128,128,128,.2);border-radius:12px;padding:.8rem 1rem;}
</style>
""", unsafe_allow_html=True)

def lpa(value: float) -> str:
    return f"{value:.2f} LPA"

@st.cache_resource(show_spinner=False)
def load_assets(data_path: str):
    return train_project(data_path)

with st.spinner("Preparing student data and training the salary models…"):
    try:
        assets = load_assets(str(DATA_FILE))
    except Exception as exc:
        st.error("The dashboard could not load the project data or train the model.")
        st.exception(exc)
        st.info(f"Place {RAW_FILENAME} beside app.py and install dependencies from requirements.txt.")
        st.stop()

info = assets["info"]
metrics = assets["holdout_metrics"]
df = assets["raw_engineered"]

with st.sidebar:
    st.title("🎓 Placement Analytics")
    st.caption("College placement · Salary estimation")
    page = st.radio("Navigate", [
        "Overview", "Explore Student Data", "Model Performance",
        "Salary Estimator", "Feature Analysis", "Data Quality",
    ])
    st.divider()
    st.caption("Target: salary package (LPA)")
    st.caption("Final model: tuned Ridge Regression")

st.markdown("""
<div class="hero">
  <div class="hero-kicker">Machine learning · Career analytics</div>
  <h1>College Placement and Salary Prediction</h1>
  <p>Explore student profiles, understand placement-related patterns, compare regression models and estimate salary packages from academic and employability attributes.</p>
</div>
""", unsafe_allow_html=True)

if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unique student records", f"{info['clean_rows']:,}")
    c2.metric("Average salary", lpa(info["mean_salary"]))
    c3.metric("Median salary", lpa(info["median_salary"]))
    c4.metric("Holdout R²", f"{metrics['R2']:.3f}")

    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Project objective")
        st.write(
            "This project studies how academic performance, technical ability, internships, projects, "
            "communication, training and placement attributes relate to student salary packages. "
            "A regression model estimates salary in lakhs per annum (LPA)."
        )
        st.markdown(
            "**Modeling workflow**\n\n"
            "1. Clean duplicate rows and normalize categorical values.\n"
            "2. Explore salary patterns across academic and placement attributes.\n"
            "3. Engineer academic, technical, experience and readiness scores.\n"
            "4. Compare five regression algorithms using cross-validation.\n"
            "5. Tune Ridge Regression and evaluate it on a separate holdout set."
        )
    with right:
        st.subheader("Final tuned Ridge model")
        st.metric("Holdout RMSE", lpa(metrics["RMSE"]))
        st.metric("Holdout MAE", lpa(metrics["MAE"]))
        st.write(f"Selected Ridge alpha: **{assets['best_params']['alpha']:g}**")
        st.caption("The holdout set is kept separate from cross-validation and hyperparameter selection.")

    st.subheader("Salary package distribution")
    fig = px.histogram(
        df, x="salary_lpa", color="placement_status", nbins=24, marginal="box",
        labels={"salary_lpa": "Salary package (LPA)", "placement_status": "Placement status"},
        title="Observed salary distribution by placement status",
    )
    st.plotly_chart(fig, use_container_width=True)
    if info["not_placed_with_positive_salary"]:
        st.warning(
            f"Data consistency note: {info['not_placed_with_positive_salary']} records labelled 'Not Placed' "
            "still contain a positive salary_lpa value. These values were preserved, not silently changed. "
            "Confirm the dataset definition before using this model for placement or compensation decisions."
        )

elif page == "Explore Student Data":
    st.subheader("Student profile and salary patterns")
    c1, c2, c3 = st.columns(3)
    c1.metric("Students", f"{len(df):,}")
    c2.metric("Departments", f"{df['department'].nunique()}")
    c3.metric("Average CGPA", f"{df['cgpa'].mean():.2f}")

    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            df, x="cgpa", y="salary_lpa", color="department", symbol="placement_status",
            hover_data=["internships", "projects", "coding_score"], opacity=.75,
            labels={"cgpa": "CGPA", "salary_lpa": "Salary (LPA)"},
            title="CGPA vs salary package",
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        department = assets["department_summary"].sort_values("average_salary")
        fig = px.bar(
            department, x="average_salary", y="department", orientation="h",
            hover_data=["students", "median_salary"],
            labels={"average_salary": "Average salary (LPA)", "department": "Department"},
            title="Average salary by department",
        )
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        fig = px.box(
            df, x="placement_status", y="salary_lpa", color="placement_status",
            labels={"placement_status": "Placement status", "salary_lpa": "Salary (LPA)"},
            title="Salary distribution by placement status",
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.scatter(
            df, x="coding_score", y="salary_lpa", color="cgpa",
            labels={"coding_score": "Coding score", "salary_lpa": "Salary (LPA)"},
            title="Coding score vs salary package",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Student data preview")
    preview_cols = [
        "student_id", "gender", "department", "cgpa", "attendance_percent", "internships",
        "projects", "coding_score", "placement_status", "salary_lpa",
    ]
    st.dataframe(df[preview_cols].head(30), use_container_width=True, hide_index=True)

elif page == "Model Performance":
    st.subheader("Regression model comparison")
    st.caption("Five-fold cross-validation on the training partition. Lower CV RMSE is better.")
    comparison = assets["comparison"]
    st.dataframe(
        comparison.style.format({
            "CV RMSE": "{:.3f}", "CV RMSE SD": "{:.3f}", "CV MAE": "{:.3f}", "CV R2": "{:.3f}"
        }),
        use_container_width=True, hide_index=True,
    )
    fig = px.bar(
        comparison.sort_values("CV RMSE", ascending=False), x="CV RMSE", y="Model", orientation="h",
        error_x="CV RMSE SD", title="Cross-validated RMSE by model",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Ridge hyperparameter tuning")
    tuning = assets["tuning"].copy()
    st.dataframe(
        tuning.style.format({
            "alpha": "{:g}", "Mean CV RMSE": "{:.4f}",
            "CV RMSE SD": "{:.4f}", "Mean Train RMSE": "{:.4f}"
        }),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Final holdout evaluation")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MSE", f"{metrics['MSE']:.3f}")
    m2.metric("RMSE", lpa(metrics["RMSE"]))
    m3.metric("MAE", lpa(metrics["MAE"]))
    m4.metric("R²", f"{metrics['R2']:.3f}")

    predictions = assets["predictions"]
    fig = px.scatter(
        predictions, x="Actual Salary (LPA)", y="Predicted Salary (LPA)",
        hover_data=["Residual (LPA)"], opacity=.75,
        title="Actual vs predicted salary on untouched holdout data",
    )
    min_value = min(predictions["Actual Salary (LPA)"].min(), predictions["Predicted Salary (LPA)"].min())
    max_value = max(predictions["Actual Salary (LPA)"].max(), predictions["Predicted Salary (LPA)"].max())
    fig.add_trace(go.Scatter(
        x=[min_value, max_value], y=[min_value, max_value],
        mode="lines", name="Ideal prediction",
    ))
    st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(
        predictions, x="Residual (LPA)", nbins=24,
        title="Holdout prediction residuals (actual minus predicted)",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.download_button(
        "Download holdout predictions (CSV)",
        predictions.to_csv(index=False).encode("utf-8"),
        file_name="salary_holdout_predictions.csv",
        mime="text/csv",
        type="primary",
    )
    st.info(
        "The model comparison and alpha tuning use only the training partition. The holdout set is evaluated once "
        "after model selection, which gives a more honest estimate than choosing the model on the test scores."
    )

elif page == "Salary Estimator":
    st.subheader("Estimate a student's salary package")
    st.write(
        "Enter a student's academic, technical and placement profile. The model predicts an estimated salary in LPA. "
        "The estimator derives the project's engineered features from these values."
    )
    departments = sorted(df["department"].dropna().unique().tolist())
    genders = sorted(df["gender"].dropna().unique().tolist())
    statuses = sorted(df["placement_status"].dropna().unique().tolist())

    def median_int(column: str) -> int:
        return int(round(float(df[column].median())))

    def median_float(column: str) -> float:
        return float(df[column].median())

    with st.form("salary_estimator"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", genders, index=genders.index(df["gender"].mode().iloc[0]))
            department = st.selectbox("Department", departments, index=departments.index(df["department"].mode().iloc[0]))
            age = st.number_input("Age", min_value=18, max_value=40, value=median_int("age"), step=1)
            cgpa = st.slider("CGPA", min_value=0.0, max_value=10.0, value=median_float("cgpa"), step=0.05)
            attendance = st.slider("Attendance (%)", min_value=0.0, max_value=100.0, value=median_float("attendance_percent"), step=0.5)
        with col2:
            internships = st.number_input("Internships", min_value=0, max_value=10, value=median_int("internships"), step=1)
            projects = st.number_input("Projects", min_value=0, max_value=20, value=median_int("projects"), step=1)
            certifications = st.number_input("Certifications", min_value=0, max_value=20, value=median_int("certifications"), step=1)
            coding = st.slider("Coding score", min_value=0.0, max_value=100.0, value=median_float("coding_score"), step=0.5)
            aptitude = st.slider("Aptitude score", min_value=0.0, max_value=100.0, value=median_float("aptitude_score"), step=0.5)
        with col3:
            communication = st.slider("Communication score", min_value=0.0, max_value=100.0, value=median_float("communication_score"), step=0.5)
            backlogs = st.number_input("Backlogs", min_value=0, max_value=10, value=median_int("backlogs"), step=1)
            workshops = st.number_input("Workshops attended", min_value=0, max_value=20, value=median_int("workshop_count"), step=1)
            training_hours = st.number_input("Placement training hours", min_value=0, max_value=500, value=median_int("placement_training_hours"), step=5)
            placement_status = st.selectbox("Placement status", statuses, index=statuses.index(df["placement_status"].mode().iloc[0]))
        submitted = st.form_submit_button("Predict salary package", type="primary")

    if submitted:
        student = {
            "gender": gender,
            "age": age,
            "department": department,
            "cgpa": cgpa,
            "attendance_percent": attendance,
            "internships": internships,
            "projects": projects,
            "certifications": certifications,
            "aptitude_score": aptitude,
            "communication_score": communication,
            "coding_score": coding,
            "backlogs": backlogs,
            "workshop_count": workshops,
            "placement_training_hours": training_hours,
            "placement_status": placement_status,
        }
        estimate = predict_salary(assets, student)
        st.success("Salary estimate generated")
        st.metric("Estimated salary package", lpa(estimate))
        st.caption("This is a model estimate from the historical project dataset, not a guaranteed offer or current market quote.")
        if placement_status == "Not Placed":
            st.warning(
                "The source data contains positive salary_lpa values for some students labelled 'Not Placed'. "
                "Interpret estimates for this status cautiously until the meaning of that field is confirmed."
            )

elif page == "Feature Analysis":
    st.subheader("Ridge Regression coefficient analysis")
    st.caption(
        "Coefficients are based on standardized numeric features and one-hot encoded categories in the fitted Ridge pipeline. "
        "They show conditional model direction and magnitude; they do not establish causal effects."
    )
    effects = assets["feature_effects"].copy()
    positive = effects.head(12).sort_values("Coefficient")
    negative = effects.sort_values("Coefficient").head(12)
    left, right = st.columns(2)
    with left:
        fig = px.bar(positive, x="Coefficient", y="Feature", orientation="h", title="Largest positive Ridge coefficients")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.bar(negative, x="Coefficient", y="Feature", orientation="h", title="Largest negative Ridge coefficients")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(effects.head(30), use_container_width=True, hide_index=True)
    st.download_button(
        "Download Ridge coefficients (CSV)", effects.to_csv(index=False).encode("utf-8"),
        file_name="feature_importance_ridge.csv", mime="text/csv",
    )

elif page == "Data Quality":
    st.subheader("Dataset cleaning and consistency")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw rows", f"{info['initial_rows']:,}")
    c2.metric("Exact duplicate rows removed", f"{info['duplicates_before']:,}")
    c3.metric("Clean student rows", f"{info['clean_rows']:,}")
    c4.metric("Unique student IDs", f"{info['unique_ids_after']:,}")

    st.write("**Cleaning steps**")
    st.markdown(
        "- Removed exact duplicate rows.\n"
        "- Trimmed whitespace and standardized gender, department and placement-status values.\n"
        "- Excluded student ID from model inputs.\n"
        "- Kept missing predictor values until the train/test split; median/mode imputation happens inside each training pipeline.\n"
        "- Removed target-derived salary category and duplicate numeric encoding of placement status from the predictor matrix."
    )

    st.write("**Missing values retained for pipeline imputation**")
    if info["missing_after"]:
        missing = pd.DataFrame(
            [(k, v) for k, v in info["missing_after"].items()],
            columns=["Column", "Missing values"],
        )
        st.dataframe(missing, use_container_width=True, hide_index=True)
    else:
        st.success("No missing predictor values were found in this dataset.")

    st.write("**Placement/salary consistency check**")
    status_check = assets["placement_summary"].copy()
    status_check["average_salary"] = status_check["average_salary"].map(lambda v: f"{v:.2f} LPA")
    status_check["median_salary"] = status_check["median_salary"].map(lambda v: f"{v:.2f} LPA")
    st.dataframe(status_check, use_container_width=True, hide_index=True)
    if info["not_placed_with_positive_salary"]:
        st.error(
            f"{info['not_placed_with_positive_salary']} cleaned records are labelled 'Not Placed' but have a positive salary_lpa. "
            "The application preserves these source values and does not infer that they should be zero. Confirm the data dictionary/business meaning."
        )

    st.write("**Modeling limitations**")
    st.markdown(
        "- The dataset contains 1,000 unique student records after exact duplicates are removed.\n"
        "- Salary prediction uses a random holdout split; a future cohort/time-based test would better measure generalization.\n"
        "- Placement status is included as an input feature. For use before placement status is known, a separate model without that field should be evaluated.\n"
        "- The data is project-provided historical data and should not be interpreted as a live salary benchmark."
    )

st.divider()
st.caption("College placement and salary estimation · Historical project dataset · Decision-support demonstration only")
