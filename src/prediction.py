"""Model loading and prediction. Wraps models/best_model.pkl exactly as trained —
no retraining, no architecture changes here."""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import streamlit as st

from src.preprocessing import ProductInputs, build_feature_row

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
COLUMNS_PATH = MODELS_DIR / "columns.pkl"


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_columns():
    if not COLUMNS_PATH.exists():
        return None
    try:
        return list(joblib.load(COLUMNS_PATH))
    except Exception:
        return None


def model_is_ready() -> bool:
    return load_model() is not None


def predict_sales(inputs: ProductInputs) -> float:
    """Run the real trained model on a fully-specified, correctly-encoded feature row.

    Returns predicted Item_Outlet_Sales (the model's actual regression target),
    clamped at 0 since negative sales are not meaningful.
    """
    model = load_model()
    if model is None:
        raise RuntimeError(f"Model file not found at {MODEL_PATH}")

    columns = load_columns()
    feature_row = build_feature_row(inputs)

    if columns is not None:
        missing = set(columns) - set(feature_row.columns)
        if missing:
            raise RuntimeError(
                f"Trained model expects columns {sorted(missing)} that this app does not "
                "currently produce — columns.pkl may not match src/preprocessing.py."
            )
        feature_row = feature_row.reindex(columns=columns)

    prediction = float(model.predict(feature_row)[0])
    return max(prediction, 0.0)
