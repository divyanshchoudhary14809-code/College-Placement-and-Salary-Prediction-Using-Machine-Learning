from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
RAW_FILENAME = "intrnforte_college_placement_dataset.csv"
NUMERIC_COLUMNS = [
    "age", "cgpa", "attendance_percent", "internships", "projects",
    "certifications", "aptitude_score", "communication_score", "coding_score",
    "backlogs", "workshop_count", "placement_training_hours",
]
DROP_FROM_MODEL = ["student_id", "salary_lpa", "salary_category", "placement_status_numeric"]


def clean_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize text and remove exact duplicates; leave predictor imputation to each training fold."""
    data = frame.copy()
    initial_rows, initial_columns = data.shape
    duplicates_before = int(data.duplicated().sum())
    unique_ids_before = int(data["student_id"].nunique()) if "student_id" in data else None
    missing_before = data.isna().sum()

    for col in ["gender", "placement_status"]:
        if col in data:
            data[col] = data[col].astype("string").str.strip().str.title()
    if "department" in data:
        data["department"] = data["department"].astype("string").str.strip().str.upper()

    for col in NUMERIC_COLUMNS + ["salary_lpa"]:
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.drop_duplicates().dropna(subset=["salary_lpa"]).reset_index(drop=True)
    info = {
        "initial_rows": int(initial_rows),
        "initial_columns": int(initial_columns),
        "duplicates_before": duplicates_before,
        "clean_rows": int(len(data)),
        "unique_ids_before": unique_ids_before,
        "unique_ids_after": int(data["student_id"].nunique()) if "student_id" in data else None,
        "missing_before": missing_before[missing_before > 0].to_dict(),
        "missing_after": data.isna().sum()[data.isna().sum() > 0].to_dict(),
        "department_values": sorted(data["department"].dropna().unique().tolist()),
        "placement_counts": data["placement_status"].value_counts(dropna=False).to_dict(),
    }
    return data, info


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic features used in the project."""
    data = frame.copy()
    data["academic_score"] = data["cgpa"] * 10
    data["technical_skill_score"] = (data["coding_score"] + data["aptitude_score"]) / 2
    data["employability_score"] = (data["communication_score"] + data["technical_skill_score"]) / 2
    data["experience_score"] = data["internships"] * 10 + data["projects"] * 5
    data["training_score"] = (
        data["certifications"] * 10
        + data["workshop_count"] * 5
        + data["placement_training_hours"] / 10
    )
    data["backlog_penalty"] = data["backlogs"] * 10
    data["placement_readiness_score"] = (
        data["academic_score"] * 0.30
        + data["technical_skill_score"] * 0.25
        + data["employability_score"] * 0.20
        + data["experience_score"] * 0.15
        + data["training_score"] * 0.10
        - data["backlog_penalty"] * 0.10
    )
    data["placement_status_numeric"] = data["placement_status"].map({"Not Placed": 0, "Placed": 1})
    data["cgpa_category"] = pd.cut(
        data["cgpa"], bins=[0, 6, 7, 8, 10],
        labels=["Low", "Average", "Good", "Excellent"], include_lowest=True,
    ).astype("object")
    data["attendance_category"] = pd.cut(
        data["attendance_percent"], bins=[0, 60, 75, 90, 100],
        labels=["Low", "Moderate", "Good", "Excellent"], include_lowest=True,
    ).astype("object")
    if "salary_lpa" in data:
        data["salary_category"] = pd.cut(
            data["salary_lpa"], bins=[0, 8, 10, 12, 20],
            labels=["Low", "Medium", "High", "Very High"], include_lowest=True,
        ).astype("object")
    return data


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


def make_model_frame(engineered: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = engineered.drop(columns=DROP_FROM_MODEL, errors="ignore")
    y = engineered["salary_lpa"].astype(float)
    return X, y


def load_project_data(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path.name}. Place {RAW_FILENAME} beside app.py.")
    raw = pd.read_csv(path)
    if "salary_lpa" not in raw.columns:
        raise ValueError("The source CSV must contain the 'salary_lpa' target column.")
    cleaned, info = clean_data(raw)
    engineered = engineer_features(cleaned)
    not_placed = cleaned["placement_status"].eq("Not Placed")
    info["not_placed_with_positive_salary"] = int((not_placed & cleaned["salary_lpa"].gt(0)).sum())
    info["not_placed_mean_salary"] = (
        float(cleaned.loc[not_placed, "salary_lpa"].mean()) if not_placed.any() else None
    )
    info["mean_salary"] = float(cleaned["salary_lpa"].mean())
    info["median_salary"] = float(cleaned["salary_lpa"].median())
    info["placed_mean_salary"] = (
        float(cleaned.loc[cleaned["placement_status"].eq("Placed"), "salary_lpa"].mean())
        if cleaned["placement_status"].eq("Placed").any() else None
    )
    return engineered, info


def train_project(csv_path: str | Path) -> dict[str, Any]:
    """Compare models with CV on training data, tune Ridge, and evaluate one untouched holdout."""
    engineered, info = load_project_data(csv_path)
    X, y = make_model_frame(engineered)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
    }
    comparison_rows = []
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", make_preprocessor(X_train)),
            ("model", estimator),
        ])
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
                "mae": "neg_mean_absolute_error",
            },
            n_jobs=1, return_train_score=False,
        )
        comparison_rows.append({
            "Model": name,
            "CV RMSE": float(-scores["test_rmse"].mean()),
            "CV RMSE SD": float(scores["test_rmse"].std()),
            "CV MAE": float(-scores["test_mae"].mean()),
            "CV R2": float(scores["test_r2"].mean()),
        })
    comparison = pd.DataFrame(comparison_rows).sort_values("CV RMSE").reset_index(drop=True)

    ridge_pipeline = Pipeline([
        ("preprocessor", make_preprocessor(X_train)),
        ("model", Ridge()),
    ])
    ridge_search = GridSearchCV(
        ridge_pipeline,
        param_grid={"model__alpha": [0.01, 0.1, 1, 10, 50, 100]},
        cv=cv, scoring="neg_root_mean_squared_error",
        n_jobs=1, return_train_score=True,
    )
    ridge_search.fit(X_train, y_train)
    best_model = ridge_search.best_estimator_

    # The holdout partition is evaluated once after model selection is complete.
    test_predictions = best_model.predict(X_test)
    mse = mean_squared_error(y_test, test_predictions)
    holdout_metrics = {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_test, test_predictions)),
        "R2": float(r2_score(y_test, test_predictions)),
    }
    prediction_results = pd.DataFrame({
        "Actual Salary (LPA)": y_test.to_numpy(),
        "Predicted Salary (LPA)": np.round(test_predictions, 2),
    })
    prediction_results["Residual (LPA)"] = (
        prediction_results["Actual Salary (LPA)"] - prediction_results["Predicted Salary (LPA)"]
    )

    cv_results = pd.DataFrame(ridge_search.cv_results_)[[
        "param_model__alpha", "mean_test_score", "std_test_score", "mean_train_score"
    ]].copy()
    cv_results.columns = ["alpha", "Mean CV RMSE", "CV RMSE SD", "Mean Train RMSE"]
    cv_results["Mean CV RMSE"] = -cv_results["Mean CV RMSE"]
    cv_results["Mean Train RMSE"] = -cv_results["Mean Train RMSE"]
    tuning = cv_results.sort_values("Mean CV RMSE").reset_index(drop=True)

    fitted_preprocessor = best_model.named_steps["preprocessor"]
    ridge = best_model.named_steps["model"]
    feature_effects = pd.DataFrame({
        "Feature": fitted_preprocessor.get_feature_names_out(),
        "Coefficient": np.asarray(ridge.coef_).reshape(-1),
    })
    feature_effects["Absolute_Coefficient"] = feature_effects["Coefficient"].abs()
    feature_effects = feature_effects.sort_values(
        "Absolute_Coefficient", ascending=False
    ).reset_index(drop=True)
    feature_effects["Feature"] = (
        feature_effects["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    # Fit a separate copy on all labelled rows for the interactive estimator.
    deployment_model = clone(best_model)
    deployment_model.fit(X, y)

    department_summary = engineered.groupby("department", dropna=False).agg(
        students=("salary_lpa", "size"),
        average_salary=("salary_lpa", "mean"),
        median_salary=("salary_lpa", "median"),
    ).reset_index().sort_values("average_salary", ascending=False)
    placement_summary = engineered.groupby("placement_status", dropna=False).agg(
        students=("salary_lpa", "size"),
        average_salary=("salary_lpa", "mean"),
        median_salary=("salary_lpa", "median"),
    ).reset_index()
    return {
        "raw_engineered": engineered,
        "info": info,
        "comparison": comparison,
        "tuning": tuning,
        "best_params": {"alpha": float(ridge_search.best_params_["model__alpha"])},
        "cv_best_rmse": float(-ridge_search.best_score_),
        "holdout_metrics": holdout_metrics,
        "predictions": prediction_results,
        "feature_effects": feature_effects,
        "model_for_estimation": deployment_model,
        "model_features": X.columns.tolist(),
        "department_summary": department_summary,
        "placement_summary": placement_summary,
    }


def predict_salary(assets: dict[str, Any], student: dict[str, Any]) -> float:
    row = pd.DataFrame([student])
    engineered = engineer_features(row)
    X = engineered.reindex(columns=assets["model_features"])
    return float(assets["model_for_estimation"].predict(X)[0])
