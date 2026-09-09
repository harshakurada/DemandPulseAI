# DemandPulse AI
### Forecast. Optimize. Perform.

Retail Demand Forecasting & Inventory Intelligence System — an end-to-end
retail analytics application: a trained regression model predicts
item-outlet sales, and that forecast drives a deterministic inventory
reorder-point engine, rule-based AI business insights, what-if scenario
analysis, and forecast explanation — all on top of the **existing trained
model**, with no retraining performed as part of this upgrade.

This is an upgraded, restructured version of
[Retail-Demand-Forecasting-ML-system](https://github.com/harshakurada/Retail-Demand-Forecasting-ML-system).
The trained model (`models/best_model.pkl`) and its feature list
(`models/columns.pkl`) are carried over unchanged.

---

## What changed vs. the original app — and why

Inspecting the original repo surfaced two real issues, fixed here without
touching the trained model:

1. **The deployed model is LightGBM, not Gradient Boosting.** The training
   notebook (`data/DF_PROJECT.ipynb`) compares 6 models and picks Gradient
   Boosting as best by RMSE, but the final `joblib.dump(model, ...)` call saves
   the loop variable `model` — which after the comparison loop holds the *last*
   model trained, LightGBM — instead of `best_model`. `best_model.pkl` requires
   the `lightgbm` package to load and is an `LGBMRegressor`. This app's About
   Model page states this plainly instead of repeating the original README's
   claim.
2. **The original app only asked for 3 of the model's 11 features**
   (`Item_MRP`, `Item_Visibility`, `Item_Weight`) and silently zero-filled the
   other 8 (`Item_Fat_Content`, `Item_Type`, `Outlet_Identifier`,
   `Outlet_Establishment_Year`, `Outlet_Size`, `Outlet_Location_Type`,
   `Outlet_Type`, `Outlet_Years`) via `reindex(..., fill_value=0)`. That
   silently distorted every prediction. This app collects all 11 features and
   encodes the categorical ones exactly as the training notebook's
   `LabelEncoder` did (see `src/preprocessing.py` for the derivation).
3. **Inventory logic previously derived "current stock" from a formula over
   MRP/visibility/weight**, so every input landed in only 2 of 3 possible
   statuses. Current stock is now a separate, user-supplied number — matching
   how demand forecasting and inventory management are actually separate
   concerns in a real business — and inventory status runs through a standard
   lead-time/safety-stock/reorder-point calculation (`src/inventory_engine.py`).

No ML metrics, feature importances, or business figures are fabricated
anywhere in this app. Where a number isn't available from the training
notebook, the UI says so rather than inventing one.

---

LIVE LINK: https://demandpulseai-joct5lfduxjbhwavnpjfks.streamlit.app/

## Project Structure

```
retail-demand-intelligence/
├── app.py                     # Entry point: page config, CSS, session state, routing
├── requirements.txt
├── README.md
├── .streamlit/config.toml     # Theme
│
├── models/
│   ├── best_model.pkl         # Trained LightGBM model (unchanged from original repo)
│   └── columns.pkl            # Feature column order the model was trained on
│
├── src/
│   ├── prediction.py          # Model loading (@st.cache_resource) + predict_sales()
│   ├── preprocessing.py       # Label-encoding maps, outlet metadata, feature row builder
│   ├── inventory_engine.py    # Deterministic reorder-point / safety-stock logic
│   ├── analytics.py           # Rule-based insights, what-if, sensitivity, optional SHAP/LLM
│   ├── model_info.py          # Real facts from the training notebook (metrics, features)
│   └── utils.py                # safe_divide, formatting helpers
│
├── components/
│   ├── sidebar.py              # Navigation + inventory policy settings
│   ├── dashboard.py            # Page renderers (Overview, Forecast, Inventory, AI, Analytics, About)
│   └── charts.py                # Plotly chart builders
│
├── assets/
│   └── style.css
│
└── data/
    ├── Train.csv                # Original training data (used for Analytics page + outlet metadata)
    └── DF_PROJECT.ipynb          # Original training notebook, unmodified
```

---

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional (not required for the app to run):

```bash
pip install shap        # enables real SHAP explanations on the AI Insights page
pip install anthropic   # enables the optional LLM-enhanced insight button
export ANTHROPIC_API_KEY=...   # only if you installed anthropic and want to use it
```

Without either optional package, the app falls back to a clearly-labeled,
deterministic sensitivity analysis and rule-based insights — it never
requires an API key.

---

## Deploying to Streamlit Cloud

1. Push this folder as the repository root (or set it as the app's working
   directory) so `models/best_model.pkl` and `data/Train.csv` are included —
   both are small (~550 KB and ~850 KB) and safe to commit.
2. Set the app's main file to `app.py`.
3. No secrets are required. If you want the optional LLM insight feature,
   add `ANTHROPIC_API_KEY` under the app's Secrets — otherwise leave it unset.

---

## Model Details

See the **About Model** page in the app for the full, notebook-sourced
breakdown (target variable, feature list, and the actual training/test RMSE
and MAE for all 6 compared models). Summary:

- **Problem type:** Regression
- **Target:** `Item_Outlet_Sales`
- **Deployed model:** LightGBM Regressor (`LGBMRegressor`)
- **Test-set metrics (from the training notebook):** RMSE 1070.63, MAE 745.80
