# Research: Mathematical Foundations

This folder holds the theory and derivations behind DemandPulse AI, prepared as supporting material for a research paper.

| File | Contents |
|---|---|
| [`MATHEMATICAL_FOUNDATIONS.md`](MATHEMATICAL_FOUNDATIONS.md) | Full derivations: preprocessing, empirical risk minimisation, gradient boosting and the LightGBM split-gain and leaf-weight derivation, evaluation metrics, sales-to-units conversion, forecast-interval coverage, safety stock and reorder point, implied price elasticity, SHAP, a worked example, and threats to validity |
| [`reproduce_results.py`](reproduce_results.py) | Recomputes every empirical number in the document from `data/Train.csv` and `models/best_model.pkl` |

Run from the repository root:

```bash
python research/reproduce_results.py
```

It needs the packages in `requirements.txt` plus `scipy`.
