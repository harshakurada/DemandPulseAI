"""
Real facts about the trained model and its training run, taken directly from
data/DF_PROJECT.ipynb's saved outputs. Nothing here is invented — if a value
isn't in the notebook, it isn't shown as a number.

Notebook quirk (documented, not silently corrected): the training loop compared
6 models and identified Gradient Boosting as best by RMSE, but the final
`joblib.dump(model, ...)` call saved the *loop variable* `model` — which after
the loop held the last-trained model, LightGBM — instead of `best_model`
(Gradient Boosting). models/best_model.pkl is therefore a LightGBMRegressor.
This app always describes the deployed model as what it actually is.
"""

from __future__ import annotations

PROBLEM_TYPE = "Regression"
TARGET_VARIABLE = "Item_Outlet_Sales"
TARGET_DESCRIPTION = (
    "Historical sales value for a given item at a given outlet (BigMart dataset). "
    "The model predicts this sales value directly; unit demand shown elsewhere in "
    "this app is derived by dividing the predicted sales value by Item_MRP."
)

DEPLOYED_MODEL_NAME = "LightGBM Regressor (LGBMRegressor)"

DEPLOYED_MODEL_NOTE = (
    "The training notebook ranked Gradient Boosting as the best model by RMSE, but a "
    "variable-naming bug in the notebook's final save step persisted LightGBM (the last "
    "model trained in the comparison loop) instead. models/best_model.pkl is a LightGBM "
    "model — this page describes it accurately rather than repeating the notebook's README claim."
)

# Exact comparison table from the notebook's results_df output (test-set RMSE/MAE), sorted by RMSE.
MODEL_COMPARISON = [
    {"model": "Gradient Boosting", "rmse": 1035.73, "mae": 721.67},
    {"model": "XGBoost", "rmse": 1061.31, "mae": 736.86},
    {"model": "LightGBM", "rmse": 1070.63, "mae": 745.80},
    {"model": "Random Forest", "rmse": 1082.06, "mae": 755.16},
    {"model": "Linear Regression", "rmse": 1136.37, "mae": 855.24},
    {"model": "Decision Tree", "rmse": 1513.38, "mae": 1048.49},
]

DEPLOYED_MODEL_METRICS = next(m for m in MODEL_COMPARISON if m["model"] == "LightGBM")

INPUT_FEATURES = [
    ("Item_Weight", "Numeric", "Product weight"),
    ("Item_Fat_Content", "Categorical (label-encoded)", "Raw dataset spelling preserved — see Demand Forecast page"),
    ("Item_Visibility", "Numeric", "Shelf display area ratio"),
    ("Item_Type", "Categorical (label-encoded)", "16 product categories"),
    ("Item_MRP", "Numeric", "Maximum retail price"),
    ("Outlet_Identifier", "Categorical (label-encoded)", "10 real outlets in the training data"),
    ("Outlet_Establishment_Year", "Numeric", "Year the outlet opened"),
    ("Outlet_Size", "Categorical (label-encoded)", "High / Medium / Small"),
    ("Outlet_Location_Type", "Categorical (label-encoded)", "Tier 1 / 2 / 3"),
    ("Outlet_Type", "Categorical (label-encoded)", "Grocery Store / Supermarket Type 1-3"),
    ("Outlet_Years", "Numeric (derived)", "2026 minus Outlet_Establishment_Year, matching the training notebook's fixed reference year"),
]

TRAINING_ROWS = 6818
TEST_ROWS = 1705
