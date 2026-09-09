"""
Feature encoding for the trained BigMart LightGBM model.

The training notebook (data/DF_PROJECT.ipynb) fit a scikit-learn ``LabelEncoder``
on each categorical column *before* saving the model. Those encoder objects were
never persisted, so this module reconstructs their exact mapping: ``LabelEncoder``
assigns integer codes 0..N-1 in the sorted order of each column's unique values.
The mappings below were derived directly from data/Train.csv and verified against
models/columns.pkl (11 features, no one-hot columns) — reproducing them here is
the only way to feed the model features it will interpret correctly, since the
column only ever saw plain LabelEncoder integers, not one-hot vectors.

IMPORTANT: Item_Fat_Content contains 5 raw spellings in the source data
(LF, Low Fat, Regular, low fat, reg) that were never cleaned before training.
That is a data-quality flaw in the original dataset, not something we introduce
here — we preserve it faithfully so predictions stay consistent with the model
as it was actually trained, and surface it to the user transparently instead of
silently "fixing" it (which would make predictions diverge from the trained model).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# The exact column order the model was trained on (models/columns.pkl).
MODEL_FEATURE_ORDER = [
    "Item_Weight",
    "Item_Fat_Content",
    "Item_Visibility",
    "Item_Type",
    "Item_MRP",
    "Outlet_Identifier",
    "Outlet_Establishment_Year",
    "Outlet_Size",
    "Outlet_Location_Type",
    "Outlet_Type",
    "Outlet_Years",
]

# Reference year used by the training notebook for Outlet_Years = year - Outlet_Establishment_Year.
REFERENCE_YEAR = 2026

# Sorted-unique category lists = the exact order LabelEncoder assigns codes 0..N-1 in.
CATEGORY_OPTIONS = {
    "Item_Fat_Content": ["LF", "Low Fat", "Regular", "low fat", "reg"],
    "Item_Type": [
        "Baking Goods", "Breads", "Breakfast", "Canned", "Dairy", "Frozen Foods",
        "Fruits and Vegetables", "Hard Drinks", "Health and Hygiene", "Household",
        "Meat", "Others", "Seafood", "Snack Foods", "Soft Drinks", "Starchy Foods",
    ],
    "Outlet_Identifier": [
        "OUT010", "OUT013", "OUT017", "OUT018", "OUT019",
        "OUT027", "OUT035", "OUT045", "OUT046", "OUT049",
    ],
    "Outlet_Size": ["High", "Medium", "Small"],
    "Outlet_Location_Type": ["Tier 1", "Tier 2", "Tier 3"],
    "Outlet_Type": ["Grocery Store", "Supermarket Type1", "Supermarket Type2", "Supermarket Type3"],
}

# Human-friendly labels for the two Item_Fat_Content variants that mean the same thing,
# used only to group choices in the UI — the underlying raw value sent to the model
# is whatever the user actually picks from CATEGORY_OPTIONS.
FAT_CONTENT_HELP = (
    "The source dataset recorded fat content with 5 inconsistent spellings "
    "(LF / Low Fat / low fat all mean 'Low Fat'; Regular / reg mean 'Regular'). "
    "The model was trained on these raw values, so they're kept as-is here "
    "for prediction fidelity."
)

# Real Outlet_Identifier -> fixed store attributes, exactly as they appear in Train.csv
# (Outlet_Size NaNs were filled with the training-time mode, 'Medium', matching the notebook).
OUTLET_METADATA = {
    "OUT010": {"Outlet_Establishment_Year": 1998, "Outlet_Size": "Medium", "Outlet_Location_Type": "Tier 3", "Outlet_Type": "Grocery Store"},
    "OUT013": {"Outlet_Establishment_Year": 1987, "Outlet_Size": "High", "Outlet_Location_Type": "Tier 3", "Outlet_Type": "Supermarket Type1"},
    "OUT017": {"Outlet_Establishment_Year": 2007, "Outlet_Size": "Medium", "Outlet_Location_Type": "Tier 2", "Outlet_Type": "Supermarket Type1"},
    "OUT018": {"Outlet_Establishment_Year": 2009, "Outlet_Size": "Medium", "Outlet_Location_Type": "Tier 3", "Outlet_Type": "Supermarket Type2"},
    "OUT019": {"Outlet_Establishment_Year": 1985, "Outlet_Size": "Small", "Outlet_Location_Type": "Tier 1", "Outlet_Type": "Grocery Store"},
    "OUT027": {"Outlet_Establishment_Year": 1985, "Outlet_Size": "Medium", "Outlet_Location_Type": "Tier 3", "Outlet_Type": "Supermarket Type3"},
    "OUT035": {"Outlet_Establishment_Year": 2004, "Outlet_Size": "Small", "Outlet_Location_Type": "Tier 2", "Outlet_Type": "Supermarket Type1"},
    "OUT045": {"Outlet_Establishment_Year": 2002, "Outlet_Size": "Medium", "Outlet_Location_Type": "Tier 2", "Outlet_Type": "Supermarket Type1"},
    "OUT046": {"Outlet_Establishment_Year": 1997, "Outlet_Size": "Small", "Outlet_Location_Type": "Tier 1", "Outlet_Type": "Supermarket Type1"},
    "OUT049": {"Outlet_Establishment_Year": 1999, "Outlet_Size": "Medium", "Outlet_Location_Type": "Tier 1", "Outlet_Type": "Supermarket Type1"},
}

# Realistic slider bounds, taken from Train.csv's observed ranges.
FEATURE_RANGES = {
    "Item_Weight": {"min": 4.5, "max": 21.5, "default": 12.9},
    "Item_Visibility": {"min": 0.0, "max": 0.33, "default": 0.07},
    "Item_MRP": {"min": 30.0, "max": 270.0, "default": 140.0},
}


@dataclass
class ProductInputs:
    item_weight: float
    item_fat_content: str
    item_visibility: float
    item_type: str
    item_mrp: float
    outlet_identifier: str
    outlet_establishment_year: int
    outlet_size: str
    outlet_location_type: str
    outlet_type: str


def encode_category(column: str, value: str) -> int:
    """Reproduce sklearn LabelEncoder's integer code for `value` in `column`."""
    options = CATEGORY_OPTIONS[column]
    try:
        return options.index(value)
    except ValueError as exc:
        raise ValueError(f"Unknown value {value!r} for {column}; expected one of {options}") from exc


def build_feature_row(inputs: ProductInputs, reference_year: int = REFERENCE_YEAR) -> pd.DataFrame:
    """Build a single-row DataFrame in the exact column order the model expects."""
    outlet_years = reference_year - inputs.outlet_establishment_year

    row = {
        "Item_Weight": inputs.item_weight,
        "Item_Fat_Content": encode_category("Item_Fat_Content", inputs.item_fat_content),
        "Item_Visibility": inputs.item_visibility,
        "Item_Type": encode_category("Item_Type", inputs.item_type),
        "Item_MRP": inputs.item_mrp,
        "Outlet_Identifier": encode_category("Outlet_Identifier", inputs.outlet_identifier),
        "Outlet_Establishment_Year": inputs.outlet_establishment_year,
        "Outlet_Size": encode_category("Outlet_Size", inputs.outlet_size),
        "Outlet_Location_Type": encode_category("Outlet_Location_Type", inputs.outlet_location_type),
        "Outlet_Type": encode_category("Outlet_Type", inputs.outlet_type),
        "Outlet_Years": outlet_years,
    }
    return pd.DataFrame([row], columns=MODEL_FEATURE_ORDER)


def default_inputs_for_outlet(outlet_identifier: str) -> dict:
    """Look up the fixed store attributes for a real outlet (still user-overridable)."""
    return dict(OUTLET_METADATA.get(outlet_identifier, next(iter(OUTLET_METADATA.values()))))
