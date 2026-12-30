# College Placement and Salary Prediction Using Machine Learning

A regression project that estimates student salary packages (LPA) from academic performance, technical skills, practical experience, training and placement-related attributes. The workflow includes data cleaning, exploratory analysis, feature engineering, regression model comparison, hyperparameter tuning and salary estimation.

## Streamlit dashboard

The application contains six sections:

1. **Overview** — dataset summary, salary distribution and final model metrics.
2. **Explore Student Data** — salary patterns by CGPA, department, coding score and placement status.
3. **Model Performance** — five-fold model comparison, Ridge tuning, holdout evaluation and prediction diagnostics.
4. **Salary Estimator** — enter student attributes and estimate a salary package in LPA.
5. **Feature Analysis** — inspect positive and negative coefficients from the tuned Ridge model.
6. **Data Quality** — review duplicate removal, missing-value handling and source-data inconsistencies.

## Run locally

1. Clone or download this repository.
2. Install packages:
   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`
3. Start Streamlit from the repository root:
   \`\`\`bash
   streamlit run app.py
   \`\`\`

The application reads intrnforte_college_placement_dataset.csv, retrains the model pipeline and caches the fitted model for the session.

## Deploy with Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and connect your GitHub account.
2. Select this repository and the main branch.
3. Set the app file path to app.py.
4. Deploy. Keep app.py, model_utils.py, requirements.txt and the source CSV in the repository root.

## Modeling approach

- The source CSV contains 1,012 rows. Removing 12 exact duplicate rows leaves 1,000 student records with 1,000 unique student IDs.
- Categorical text is normalized (for example, department names are trimmed and uppercased).
- Missing predictor values are retained during cleaning and imputed inside the model pipeline after the train/test split.
- Engineered features include academic, technical-skill, employability, experience, training, backlog-penalty and placement-readiness scores, along with CGPA and attendance categories.
- student_id, target-derived salary_category and the duplicate numeric encoding of placement status are excluded from model inputs.
- Linear Regression, Ridge Regression, Random Forest, Gradient Boosting and Extra Trees are compared using five-fold cross-validation on the training partition.
- Ridge alpha is tuned using cross-validation on the training partition. The holdout test partition is reserved for final evaluation.
- Ridge coefficients show conditional model direction and magnitude. They should not be interpreted as causal effects.

## Current evaluation snapshot

Using the corrected pipeline and fixed random split:

- Selected model: tuned Ridge Regression (alpha=50).
- Five-fold training CV RMSE: approximately **1.252 LPA**.
- Holdout RMSE: approximately **1.247 LPA**.
- Holdout MAE: approximately **0.998 LPA**.
- Holdout R²: approximately **0.369**.

These results describe this small project dataset and split; they are not a guarantee of performance on future student cohorts.

## Important data-quality note

The source data contains records labelled Not Placed that still have positive salary_lpa values. The cleaned data has 71 such records. The dashboard flags this issue but does not change those records automatically. Confirm the meaning of these values in the source data before relying on the model for placement or compensation decisions.

The dataset is project-provided historical data, not a live salary benchmark. Placement status is included as a model input; for use before placement status is known, a separate model without that field should be evaluated.

## Repository files

- intrnforte_college_placement_dataset.csv — original source dataset.
- intrnforte_college_placement_cleaned.csv — earlier cleaned export; rerun notebook Step 1 to refresh it with the leakage-safe handling now used.
- intrnforte_college_placement_feature_engineered.csv — earlier engineered export; rerun notebook Step 3 to refresh it with the latest source.
- Assignment.ipynb — step-by-step analysis, cross-validation, tuning and final evaluation.
- final_model_predictions.csv — earlier prediction snapshot; rerun notebook Step 6 for the corrected holdout predictions.
- model_comparison_cv.csv — current five-fold comparison of five regressors.
- ridge_alpha_tuning_cv.csv — current Ridge alpha tuning results.
- feature_importance_ridge.csv — current Ridge coefficient table.
- report.docx and ppt.pptx — supporting report and presentation.
- app.py and model_utils.py — Streamlit interface and reusable training pipeline.
- requirements.txt — application and notebook dependencies.

## Technologies

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly and Streamlit.
