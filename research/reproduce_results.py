"""
Regenerates every empirical number quoted in research/MATHEMATICAL_FOUNDATIONS.md
from data/Train.csv and models/best_model.pkl.

Run from the repository root:
    python research/reproduce_results.py

The preprocessing below mirrors data/DF_PROJECT.ipynb exactly (same imputation,
same LabelEncoder, same split seed), so the test set is identical to the one
the notebook evaluated on.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import ProductInputs, build_feature_row  # noqa: E402

CAT_COLS = ["Item_Fat_Content", "Item_Type", "Outlet_Identifier",
            "Outlet_Size", "Outlet_Location_Type", "Outlet_Type"]


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    raw = pd.read_csv(ROOT / "data" / "Train.csv")
    model = joblib.load(ROOT / "models" / "best_model.pkl")

    # --- §2 preprocessing (mirrors the notebook) ---
    section("§2 Preprocessing")
    df = raw.copy()
    print("missing:", df[["Item_Weight", "Outlet_Size"]].isna().sum().to_dict())
    df["Item_Weight"] = df["Item_Weight"].fillna(df["Item_Weight"].mean())
    df["Outlet_Size"] = df["Outlet_Size"].fillna(df["Outlet_Size"].mode()[0])
    print(f"Item_Weight imputation mean: {df['Item_Weight'].mean():.3f}")
    df["Outlet_Years"] = 2026 - df["Outlet_Establishment_Year"]
    for c in CAT_COLS:
        df[c] = LabelEncoder().fit_transform(df[c])
    X = df.drop(columns=["Item_Identifier", "Item_Outlet_Sales"])
    y = df["Item_Outlet_Sales"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"train={len(X_tr)} test={len(X_te)}")

    # --- §3 target ---
    section("§3 Target distribution")
    print(y.describe().round(2).to_dict())
    print(f"skew={y.skew():.3f}  skew(log1p)={np.log1p(y).skew():.3f}")

    # --- §5/§6 model ---
    section("§5-6 Deployed model")
    print(type(model).__name__, {k: v for k, v in model.get_params().items()
                                 if k in ("n_estimators", "learning_rate", "num_leaves", "max_depth",
                                          "min_child_samples", "reg_lambda", "reg_alpha", "min_split_gain")})
    print(f"F0 = mean(y_train) = {y_tr.mean():.6f}")
    booster = model.booster_
    splits = booster.feature_importance("split")
    gain = booster.feature_importance("gain")
    imp = pd.DataFrame({"splits": splits, "gain_pct": 100 * gain / gain.sum()},
                       index=booster.feature_name()).sort_values("gain_pct", ascending=False)
    print(imp.round(2).to_string())
    print("total splits:", int(splits.sum()))
    print(f"corr(MRP, sales) = {raw['Item_MRP'].corr(raw['Item_Outlet_Sales']):.3f}")

    # --- §7 metrics ---
    section("§7 Metrics")
    p_te = model.predict(X_te)
    e = y_te.values - p_te  # unclamped, exactly as the notebook scored it
    rmse = math.sqrt(np.mean(e ** 2))
    mae = float(np.mean(np.abs(e)))
    r2 = 1 - np.sum(e ** 2) / np.sum((y_te - y_te.mean()) ** 2)
    train_rmse = math.sqrt(np.mean((y_tr - model.predict(X_tr)) ** 2))
    print(f"test RMSE={rmse:.2f} MAE={mae:.2f} R2={r2:.3f} train RMSE={train_rmse:.2f}")
    print(f"RMSE/MAE={rmse / mae:.3f}  (Gaussian {math.sqrt(math.pi / 2):.3f}, Laplace {math.sqrt(2):.3f})")
    print(f"residual excess kurtosis={pd.Series(e).kurt():.2f}")

    # --- §8 unit demand ---
    section("§8 Unit demand")
    u = raw["Item_Outlet_Sales"] / raw["Item_MRP"]
    print(f"terciles={u.quantile([1/3, 2/3]).round(2).tolist()}  cross-sectional CV={u.std() / u.mean():.3f}")

    # --- §9 range / confidence ---
    section("§9 Forecast range")
    MAE_APP = 745.80
    print(f"theory: Gaussian ±MAE coverage={2 * norm.cdf(math.sqrt(2 / math.pi)) - 1:.3f}, "
          f"Laplace={1 - math.exp(-1):.3f}")
    print(f"empirical coverage ±MAE={np.mean(np.abs(e) <= MAE_APP):.3f}  "
          f"±RMSE={np.mean(np.abs(e) <= rmse):.3f}  ±2RMSE={np.mean(np.abs(e) <= 2 * rmse):.3f}")
    abs_by_q = pd.Series(np.abs(e)).groupby(pd.qcut(p_te, 5), observed=True).mean()
    print("mean |error| by predicted quintile:\n", abs_by_q.round(0).to_string())
    rel = MAE_APP / np.maximum(p_te, 1e-9) * 100
    print(f"confidence shares: High={np.mean(rel < 20):.3f} Moderate={np.mean((rel >= 20) & (rel < 40)):.3f} "
          f"Low={np.mean(rel >= 40):.3f}")

    # --- §14 worked example (also §11, §12.1) ---
    section("§14 Worked example")
    base = ProductInputs(12.9, "Low Fat", 0.07, "Dairy", 140.0, "OUT049", 1999,
                         "Medium", "Tier 1", "Supermarket Type1")
    f = lambda inp: max(float(model.predict(build_feature_row(inp))[0]), 0.0)  # noqa: E731
    y_hat = f(base)
    units = y_hat / base.item_mrp
    T, L, cv, z, k = 30, 7, 0.30, 1.65, 2.5
    d = units / T
    ltd = d * L
    ss = z * cv * d * math.sqrt(L)
    rop = ltd + ss
    print(f"y_hat={y_hat:.2f} units={units:.2f} range=[{max(y_hat - MAE_APP, 0):.2f}, {y_hat + MAE_APP:.2f}] "
          f"rel_err={MAE_APP / y_hat * 100:.1f}%")
    print(f"d={d:.4f} LTD={ltd:.3f} SS={ss:.3f} ROP={rop:.3f} overstock={k * rop:.2f}")
    for S in (3, 5):
        print(f"P_stockout(S={S}) = {1 - norm.cdf((S - ltd) / (cv * d * math.sqrt(L))):.4f}")

    section("§11-12 Sensitivity / elasticity")
    for feat in ("item_mrp", "item_visibility", "item_weight"):
        v = getattr(base, feat)
        print(feat, [round(f(replace(base, **{feat: max(v * (1 + dl), 0.0)})), 1) for dl in (-.2, -.1, 0, .1, .2)])
    y_up = f(replace(base, item_mrp=154.0))
    eps_y = ((y_up - y_hat) / y_hat) / 0.10
    print(f"elasticity of sales value={eps_y:.2f}, of unit demand={eps_y - 1:.2f}")


if __name__ == "__main__":
    main()
