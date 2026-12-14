# DemandPulse AI: Mathematical Foundations and Mechanisms

This document sets out the mathematics behind every computational stage of DemandPulse AI, from raw data to the inventory recommendation shown to the user. Each section first states what the code does, with a pointer to the file, then gives the theory and derivation behind it.

Every number quoted here was measured on the artifacts in this repository (`data/Train.csv`, `models/best_model.pkl`). None comes from the literature or is assumed. The script [`reproduce_results.py`](reproduce_results.py) regenerates all of them.

---

## Contents

1. [System overview and notation](#1-system-overview-and-notation)
2. [Data preprocessing](#2-data-preprocessing)
3. [The learning problem](#3-the-learning-problem)
4. [Candidate models](#4-candidate-models)
5. [Gradient boosting: full derivation](#5-gradient-boosting-full-derivation)
6. [LightGBM specifics (the deployed model)](#6-lightgbm-specifics-the-deployed-model)
7. [Evaluation metrics and model selection](#7-evaluation-metrics-and-model-selection)
8. [From sales value to unit demand](#8-from-sales-value-to-unit-demand)
9. [Forecast range and confidence heuristic](#9-forecast-range-and-confidence-heuristic)
10. [Inventory intelligence: safety stock and reorder point](#10-inventory-intelligence-safety-stock-and-reorder-point)
11. [What-if analysis and implied price elasticity](#11-what-if-analysis-and-implied-price-elasticity)
12. [Explainability: sensitivity scan and SHAP](#12-explainability-sensitivity-scan-and-shap)
13. [Rule-based classification layer](#13-rule-based-classification-layer)
14. [Worked end-to-end example](#14-worked-end-to-end-example)
15. [Threats to validity](#15-threats-to-validity)
16. [References](#16-references)

---

## 1. System overview and notation

```mermaid
flowchart LR
    A[Raw product + outlet attributes] --> B[Imputation & label encoding]
    B --> C["LightGBM regressor f(x)"]
    C --> D["Predicted sales value ŷ"]
    D --> E["Unit demand û = ŷ / p"]
    E --> F[Safety stock & reorder point]
    F --> G[Inventory status + recommendations]
    C --> H[What-if, sensitivity, SHAP]
```

| Symbol | Meaning |
|---|---|
| $n$ | number of observations ($n = 8523$) |
| $\mathbf{x}_i \in \mathbb{R}^{d}$ | feature vector of observation $i$ ($d = 11$) |
| $y_i$ | target: `Item_Outlet_Sales` (sales value, currency units) |
| $f(\mathbf{x})$, $\hat y$ | model prediction of sales value |
| $p$ | `Item_MRP`, the item's maximum retail price |
| $\hat u$ | derived unit demand |
| $T$ | demand period, in days (default 30) |
| $\bar d$ | mean daily demand |
| $L$ | supplier lead time, in days (default 7) |
| $c_v$ | coefficient of variation of daily demand (default 0.30) |
| $z$ | standard-normal quantile for the service level (default 1.65) |
| $S$ | current on-hand stock (user-supplied) |
| $\Phi(\cdot)$ | standard normal CDF |

---

## 2. Data preprocessing

*Code:* `data/DF_PROJECT.ipynb` (training) and `src/preprocessing.py` (inference-time reconstruction).

### 2.1 Missing-value imputation

Two columns have missing values: `Item_Weight` (1463 missing) and `Outlet_Size` (2410 missing).

**Mean imputation (numeric).** For the set of observed indices $\mathcal{O}$,

```math
\tilde x_{i,\text{weight}} =
\begin{cases}
x_{i,\text{weight}} & i \in \mathcal{O} \\[2pt]
\bar x_{\text{weight}} = \dfrac{1}{|\mathcal{O}|}\sum_{j\in\mathcal{O}} x_{j,\text{weight}} = 12.858 & i \notin \mathcal{O}
\end{cases}
```

The mean is the constant that minimises squared error over the observed values, since $\arg\min_c \sum_{j}(x_j-c)^2 = \bar x$. Mean imputation therefore keeps the column mean unchanged. It does shrink the variance by a factor of about $|\mathcal{O}|/n$, because the imputed points add zero deviation.

**Mode imputation (categorical).** $\tilde x_{i,\text{size}} = \arg\max_k \#\{j : x_{j,\text{size}} = k\}$, which here is `Medium`. This is the categorical analogue: it minimises the 0–1 loss $\sum_j \mathbb{1}[x_j \neq c]$.

### 2.2 Derived feature: outlet age

```math
\text{Outlet\_Years} = 2026 - \text{Outlet\_Establishment\_Year}
```

This is an exact affine transformation of an existing feature. A decision tree splits on thresholds, so a split $\text{Year} \le \tau$ is the same partition as $\text{Years} \ge 2026 - \tau$. The two features are perfectly redundant for a tree model. The saved booster confirms this: `Outlet_Years` is used in **0 of 6000 splits** and has **0 gain**, so the model ignores it entirely (see §6.5).

### 2.3 Label encoding

Each categorical column with sorted unique values $v_0 < v_1 < \dots < v_{K-1}$ (lexicographic order) is mapped by

```math
\operatorname{enc}(v_k) = k, \qquad k \in \{0, \dots, K-1\}.
```

This is a bijection, so no information is lost. It does, however, impose an **arbitrary ordinal structure**: a tree split $\operatorname{enc}(v) \le \tau$ can only separate categories that are contiguous in *alphabetical* order. For example, `Item_Type` "Dairy" (4) and "Seafood" (12) cannot be grouped by a single split unless every category between them alphabetically goes with them. Deep enough ensembles get around this with several splits, at some cost in efficiency. One-hot or target encoding would remove the artefact (see §15).

The encoders were never saved during training. Because `LabelEncoder` is deterministic (codes are sorted order), `src/preprocessing.py` rebuilds the exact mapping from the training data. This is what lets inference stay consistent with training.

### 2.4 Train/test split

A uniform random partition with seed 42 gives $|\mathcal{D}_{\text{train}}| = 6818$ and $|\mathcal{D}_{\text{test}}| = 1705$ (an 80/20 split).

---

## 3. The learning problem

The task is **cross-sectional regression**: learn $f : \mathbb{R}^{11} \to \mathbb{R}$ that predicts the sales value of an item–outlet pair from static attributes. The data has no time index. "Forecasting" here means *predicting the expected sales level* of a product configuration, not extrapolating a time series.

Training is empirical risk minimisation under squared loss:

```math
\hat f = \arg\min_{f \in \mathcal{F}} \; \frac{1}{n}\sum_{i=1}^{n} \ell\big(y_i, f(\mathbf{x}_i)\big), \qquad \ell(y, \hat y) = \tfrac12 (y-\hat y)^2 .
```

**Why squared loss estimates the conditional mean.** For a fixed $\mathbf{x}$, minimise $\mathbb{E}[(Y-c)^2 \mid \mathbf{x}]$ over $c$:

```math
\frac{\partial}{\partial c}\,\mathbb{E}[(Y-c)^2\mid\mathbf{x}] = -2\big(\mathbb{E}[Y\mid\mathbf{x}] - c\big) = 0
\;\;\Longrightarrow\;\; c^\star = \mathbb{E}[Y\mid\mathbf{x}].
```

So $\hat f(\mathbf{x})$ estimates the **expected** sales value. The downstream inventory model treats it as the mean demand (§10), and this is why that treatment is justified.

**Bias–variance decomposition.** With $Y = f^\star(\mathbf{x}) + \varepsilon$, $\mathbb{E}[\varepsilon]=0$ and $\operatorname{Var}(\varepsilon)=\sigma^2$:

```math
\mathbb{E}\big[(Y - \hat f(\mathbf{x}))^2\big] = \underbrace{\big(f^\star(\mathbf{x}) - \mathbb{E}\hat f(\mathbf{x})\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\big(\hat f(\mathbf{x})\big)}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible}} .
```

The six candidate models (§4) occupy different points on this trade-off.

**Target distribution.** $y$ is right-skewed: skewness 1.18, mean 2181, median 1794, range 33 to 13 087. The notebook looked at $\log(1+y)$, which brings the skewness to −0.88, but the deployed model was trained on raw $y$.

---

## 4. Candidate models

The notebook compares six regressors. Their mechanisms, briefly:

**4.1 Linear regression (OLS).** $f(\mathbf{x}) = \mathbf{x}^\top\boldsymbol\beta + \beta_0$. Setting the gradient of $\lVert \mathbf{y} - X\boldsymbol\beta\rVert^2$ to zero gives the normal equations $X^\top X\boldsymbol\beta = X^\top \mathbf{y}$, so $\hat{\boldsymbol\beta} = (X^\top X)^{-1}X^\top\mathbf{y}$. Note that $X^\top X$ is singular here, because `Outlet_Years` and `Outlet_Establishment_Year` are collinear (§2.2). The solver returns the minimum-norm solution through the pseudo-inverse $X^{+}$. OLS has high bias: it cannot represent interactions such as price × outlet type.

**4.2 Decision tree (CART).** A tree partitions feature space into regions $R_1,\dots,R_J$ and predicts the region mean $\bar y_{R_j}$. A node $R$ is split on feature $k$ at threshold $\tau$ by choosing the split that maximises the reduction in squared error:

```math
\Delta(k,\tau) = \sum_{i\in R}(y_i-\bar y_R)^2 - \Big[\sum_{i\in R_L}(y_i-\bar y_{R_L})^2 + \sum_{i\in R_R}(y_i-\bar y_{R_R})^2\Big].
```

An unpruned tree has low bias and very high variance. That fits its last place: RMSE 1513.

**4.3 Random forest.** This averages $B$ trees, each grown on a bootstrap sample with random feature subsets. If each tree has variance $\sigma^2$ and the pairwise correlation is $\rho$:

```math
\operatorname{Var}\!\Big(\frac1B\sum_{b=1}^{B} T_b(\mathbf{x})\Big) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2 .
```

Averaging removes the second term as $B\to\infty$. Feature subsampling lowers $\rho$, which reduces the first.

**4.4 Gradient boosting / XGBoost / LightGBM.** These build trees *sequentially*. Each new tree corrects the errors of the current ensemble, which reduces bias, while shrinkage controls variance. They are derived in full in §5 and §6.

---

## 5. Gradient boosting: full derivation

### 5.1 Additive model

```math
F_M(\mathbf{x}) = F_0 + \sum_{m=1}^{M} \eta\, h_m(\mathbf{x}),
```

where each $h_m$ is a regression tree, $\eta \in (0,1]$ is the learning rate and $M$ is the number of trees.

### 5.2 Initialisation

$F_0 = \arg\min_c \sum_i \ell(y_i, c)$. For squared loss this is $F_0 = \bar y_{\text{train}}$.

*Empirical check:* the training log prints `Start training from score 2202.365232`, and the mean of $y$ over the reproduced training split is exactly **2202.3652**.

### 5.3 Boosting as functional gradient descent

Treat the predictions $\mathbf{F} = (F(\mathbf{x}_1),\dots,F(\mathbf{x}_n))$ as the parameters. The steepest-descent direction of the total loss is the negative gradient, also called the *pseudo-residual*:

```math
r_{im} = -\left[\frac{\partial\, \ell(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)}\right]_{F=F_{m-1}} .
```

For $\ell = \tfrac12(y-F)^2$ this gives $r_{im} = y_i - F_{m-1}(\mathbf{x}_i)$, **the ordinary residual**. Each tree $h_m$ is fitted to the residuals of the ensemble so far. The tree is a regression model of "what the current model still gets wrong."

### 5.4 Second-order (Newton) formulation used by XGBoost and LightGBM

Expand the loss to second order around $F_{m-1}$:

```math
\ell\big(y_i, F_{m-1}(\mathbf{x}_i) + h(\mathbf{x}_i)\big) \approx \ell(y_i, F_{m-1}(\mathbf{x}_i)) + g_i\,h(\mathbf{x}_i) + \tfrac12 h_i^{\,\prime\prime}\,h(\mathbf{x}_i)^2,
```

with $g_i = \partial_F \ell$ and $h_i'' = \partial_F^2 \ell$. For squared loss, $g_i = F_{m-1}(\mathbf{x}_i) - y_i$ and $h_i''=1$.

A tree with leaves $j=1..J$ assigns a constant weight $w_j$ to every point in leaf $I_j$. With L2 regularisation $\tfrac{\lambda}{2}\sum_j w_j^2$ and leaf penalty $\gamma J$, dropping constants leaves the objective

```math
\tilde{\mathcal{L}}(w) = \sum_{j=1}^{J}\Big[G_j w_j + \tfrac12 (H_j + \lambda) w_j^2\Big] + \gamma J,
\qquad G_j = \sum_{i\in I_j} g_i,\;\; H_j = \sum_{i\in I_j} h_i'' .
```

This is a sum of independent quadratics in each $w_j$. Setting $\partial\tilde{\mathcal{L}}/\partial w_j = G_j + (H_j+\lambda)w_j = 0$ gives:

```math
\boxed{\,w_j^\star = -\frac{G_j}{H_j + \lambda}\,}
\qquad\Longrightarrow\qquad
\tilde{\mathcal{L}}^\star = -\frac12\sum_{j=1}^{J}\frac{G_j^2}{H_j+\lambda} + \gamma J .
```

**Split gain.** Splitting a leaf $I$ into $I_L \cup I_R$ changes the objective by

```math
\text{Gain} = \frac12\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma .
```

**Specialisation to the deployed model.** The deployed model uses squared loss with $\lambda=0$ (`reg_lambda=0.0`) and $\gamma=0$ (`min_split_gain=0.0`). Then $H_j = |I_j|$ and $G_j = -\sum_{i\in I_j} r_i$, so

```math
w_j^\star = \frac{1}{|I_j|}\sum_{i\in I_j} r_i \quad(\text{the mean residual in the leaf}),
\qquad
\text{Gain} = \tfrac12\Big[|I_L|\,\bar r_L^{\,2} + |I_R|\,\bar r_R^{\,2} - |I|\,\bar r^{\,2}\Big].
```

Algebra shows this gain equals half the CART variance reduction $\Delta$ of §4.2 applied to the residuals. For squared loss, Newton boosting and classic gradient boosting give the same trees.

### 5.5 Shrinkage

Each tree's contribution is scaled by $\eta = 0.1$. A smaller $\eta$ takes smaller steps along the functional gradient. It needs more trees, but it regularises: the training/test gap narrows, and the ensemble averages over more, weaker learners. Here the train RMSE is 804 and the test RMSE is 1071, a gap that shows moderate overfitting.

---

## 6. LightGBM specifics (the deployed model)

Hyperparameters read directly from `models/best_model.pkl`:

| Parameter | Value | Role in the derivation |
|---|---|---|
| `boosting_type` | `gbdt` | standard gradient boosting (§5) |
| `n_estimators` | 200 | $M$ |
| `learning_rate` | 0.1 | $\eta$ |
| `num_leaves` | 31 | max $J$ per tree |
| `max_depth` | −1 | no depth limit |
| `min_child_samples` | 20 | minimum $\lvert I_j\rvert$ |
| `reg_lambda`, `reg_alpha` | 0, 0 | $\lambda = 0$, no L1 |
| `min_split_gain` | 0 | $\gamma = 0$ |
| `subsample`, `colsample_bytree` | 1.0, 1.0 | no row or column subsampling |

### 6.1 Leaf-wise (best-first) growth

XGBoost grows a tree level by level. LightGBM instead always splits **the leaf with the largest Gain** (§5.4) until it has `num_leaves` = 31 leaves. For the same number of leaves, leaf-wise growth reaches a lower training loss, because each split is the greedy best one available anywhere in the tree. The price is deeper, asymmetric trees, which overfit more easily on small data. Here this is held back only by `min_child_samples = 20`, since `max_depth` is unlimited.

### 6.2 Histogram-based split finding

Each continuous feature is discretised into at most $B$ bins (the log reports `Total Bins 801` across all features). Split search then accumulates $(G, H)$ per bin and scans the bin boundaries, at a cost of $O(n)$ to build the histogram and $O(B)$ per feature to scan, compared with $O(n \log n)$ for exact pre-sorted search. A further trick is histogram subtraction: a child's histogram equals the parent's minus its sibling's, so only the smaller child needs to be built.

### 6.3 Exclusive Feature Bundling (EFB)

Features that are rarely non-zero at the same time can be merged into a single feature with offset bin ranges. This cuts the number of histograms to build. It matters little here ($d = 11$, mostly dense).

### 6.4 Final predictor

```math
\hat f(\mathbf{x}) = 2202.365 + 0.1\sum_{m=1}^{200}\sum_{j=1}^{31} w_{mj}\,\mathbb{1}[\mathbf{x}\in R_{mj}] .
```

This is a **piecewise-constant** function of $\mathbf{x}$. It is flat almost everywhere and jumps at split thresholds, and this property shapes the explainability methods in §12.

### 6.5 Learned global feature importance

Split counts and total gain (§5.4) summed over all 200 trees:

| Feature | Splits | Gain share (%) |
|---|---:|---:|
| Item_MRP | 1955 | **48.86** |
| Outlet_Type | 129 | **24.91** |
| Outlet_Establishment_Year | 414 | 11.30 |
| Item_Visibility | 1345 | 5.86 |
| Item_Weight | 973 | 3.85 |
| Item_Type | 510 | 2.36 |
| Outlet_Identifier | 330 | 1.48 |
| Item_Fat_Content | 182 | 0.77 |
| Outlet_Size | 86 | 0.32 |
| Outlet_Location_Type | 76 | 0.29 |
| Outlet_Years | 0 | 0.00 |

Split counts and gain disagree. `Item_Visibility` and `Item_Weight` are split on often but contribute little gain, which suggests the model is fitting noise in those continuous features. `Outlet_Type` is split on rarely, but each split carries large gain. Price and outlet format together explain about 74% of the total loss reduction. This matches the raw correlation between `Item_MRP` and sales, $r = 0.568$.

---

## 7. Evaluation metrics and model selection

*Code:* `src/model_info.py`.

```math
\text{RMSE} = \sqrt{\frac1n\sum_{i}(y_i-\hat y_i)^2}, \qquad
\text{MAE} = \frac1n\sum_i|y_i-\hat y_i|, \qquad
R^2 = 1 - \frac{\sum_i (y_i-\hat y_i)^2}{\sum_i (y_i-\bar y)^2}.
```

**Relationship between the metrics.** By the power-mean (or Cauchy–Schwarz) inequality, $\text{MAE} \le \text{RMSE} \le \sqrt{n}\,\text{MAE}$. The ratio RMSE/MAE describes the shape of the error distribution:

- Gaussian errors: $\text{MAE} = \sigma\sqrt{2/\pi}$, so RMSE/MAE $= \sqrt{\pi/2} \approx 1.253$.
- Laplace errors with scale $b$: MAE $= b$ and RMSE $= \sqrt2\, b$, so the ratio is $\sqrt2 \approx 1.414$.

For the deployed model the ratio is **1.436**, and the residual excess kurtosis is **2.79** (Laplace: 3; Gaussian: 0). The errors are therefore heavy-tailed and close to Laplace-distributed, which bears directly on §9.

**Test-set results** (from the notebook, reproduced exactly):

| Model | RMSE | MAE |
|---|---:|---:|
| Gradient Boosting | 1035.73 | 721.67 |
| XGBoost | 1061.31 | 736.86 |
| **LightGBM (deployed)** | **1070.63** | **745.80** |
| Random Forest | 1082.06 | 755.16 |
| Linear Regression | 1136.37 | 855.24 |
| Decision Tree | 1513.38 | 1048.49 |

Deployed-model test $R^2 = 0.578$.

**Note on the deployed model.** The notebook selects Gradient Boosting as best, but `joblib.dump(model, ...)` saved the loop variable, which by then held LightGBM. The app reports the deployed model accurately. The RMSE gap between the two is 3.4%.

---

## 8. From sales value to unit demand

*Code:* `components/dashboard.py`, `src/analytics.py::run_what_if`.

The model predicts sales *value*. The inventory layer needs *units*. Using the identity value = price × quantity:

```math
\hat u = \frac{\hat y}{p}.
```

This assumes that `Item_Outlet_Sales` is recorded at MRP, with no discounting.

**Error propagation.** If $\hat y$ has error standard deviation $\sigma_y$, and price is exact, then

```math
\sigma_{\hat u} = \frac{\sigma_y}{p}.
```

The **absolute** unit error is therefore inversely proportional to price, while the **relative** error $\sigma_{\hat u}/\hat u = \sigma_y/\hat y$ is unchanged by the conversion. Cheap items carry proportionally larger unit-count uncertainty for the same value error.

**Demand-level terciles.** Across the dataset, $u_i = y_i/p_i$ has empirical quantiles $Q_{1/3} = 11.03$ and $Q_{2/3} = 18.87$. The app rounds these to (11, 19) and classifies Low if $\hat u < 11$, Moderate if $11 \le \hat u < 19$, and High otherwise. By construction, each class holds about one third of the historical item–outlet pairs.

---

## 9. Forecast range and confidence heuristic

*Code:* `components/dashboard.py`.

The app shows the range $[\max(\hat y - \text{MAE}, 0),\; \hat y + \text{MAE}]$, where MAE = 745.80 is the test-set value, and a confidence label based on the relative error

```math
\epsilon_{\text{rel}} = \frac{\text{MAE}}{\hat y}\times 100\%, \qquad
\text{label} = \begin{cases}\text{High} & \epsilon_{\text{rel}} < 20\\ \text{Moderate} & 20 \le \epsilon_{\text{rel}} < 40\\ \text{Low} & \epsilon_{\text{rel}} \ge 40\end{cases}
```

### 9.1 What coverage does a ±MAE band imply?

The band is a fixed-width heuristic, not a per-prediction prediction interval. Its expected coverage depends on the shape of the error distribution:

- **Gaussian errors.** $P(|e| \le \text{MAE}) = P\big(|Z| \le \sqrt{2/\pi}\big) = 2\Phi(0.798) - 1 \approx \mathbf{57.5\%}$.
- **Laplace errors** with density $\frac{1}{2b}e^{-|e|/b}$ and MAE $= b$. Then
  ```math
  P(|e|\le b) = \int_{-b}^{b}\frac{1}{2b}e^{-|e|/b}\,de = 1 - e^{-1} \approx \mathbf{63.2\%}.
  ```

**Empirical coverage** on the reproduced test set is **64.0%**, close to the Laplace prediction. This agrees with the kurtosis evidence in §7. For comparison, ±RMSE covers 75.4% and ±2·RMSE covers 93.7%.

### 9.2 Heteroscedasticity

The width is constant, but the error is not. Mean absolute error by quintile of predicted value:

| Predicted-value quintile | Mean abs. error |
|---|---:|
| lowest (≤ 809) | 196 |
| 2nd | 460 |
| 3rd | 737 |
| 4th | 994 |
| highest (> 3214) | 1341 |

The absolute error grows roughly in proportion to $\hat y$, which is the usual pattern for multiplicative noise. A fixed ±MAE band (745.80) is therefore too wide for low predictions, where the typical error is about 196, and too narrow for high ones, where it is about 1341. The confidence label is affected the same way: $\epsilon_{\text{rel}} = \text{MAE}/\hat y$ is too pessimistic for low predictions and too optimistic for high ones. On the test set, 12.5% of predictions are labelled High confidence, 41.9% Moderate and 45.6% Low. Quantile regression or conformal prediction would give calibrated, input-dependent intervals (see §15).

---

## 10. Inventory intelligence: safety stock and reorder point

*Code:* `src/inventory_engine.py`. This layer is fully deterministic: the same inputs always give the same outputs.

### 10.1 Model assumptions

Let $D_t$ be the demand on day $t$. Assume:

1. **(A1)** $D_t$ are independent and identically distributed with mean $\bar d$ and variance $\sigma_d^2$.
2. **(A2)** $D_t \sim \mathcal{N}(\bar d, \sigma_d^2)$, or the lead-time sum is approximately normal by the CLT.
3. **(A3)** The lead time $L$ is deterministic.
4. **(A4)** Demand variability is proportional to the mean: $\sigma_d = c_v\,\bar d$.

The mean daily demand comes from the model: $\bar d = \hat u / T$, with $T = 30$.

### 10.2 Lead-time demand

Demand during the replenishment lead time is $D_L = \sum_{t=1}^{L} D_t$. By linearity of expectation, and since variances add for independent variables:

```math
\mathbb{E}[D_L] = L\,\bar d, \qquad
\operatorname{Var}(D_L) = L\,\sigma_d^2 \;\;\Longrightarrow\;\; \sigma_{D_L} = \sigma_d\sqrt{L}.
```

The standard deviation grows as $\sqrt{L}$, not as $L$, because daily fluctuations partly cancel. This is the square-root law behind safety stock.

### 10.3 Deriving the reorder point

A reorder placed when stock falls to the reorder point $\text{ROP}$ avoids a stockout during the lead time if and only if $D_L \le \text{ROP}$. Requiring a **cycle service level** $\alpha$ means $P(D_L \le \text{ROP}) = \alpha$. Standardising:

```math
P\!\left(\frac{D_L - L\bar d}{\sigma_d\sqrt L} \le \frac{\text{ROP} - L\bar d}{\sigma_d\sqrt L}\right) = \Phi\!\left(\frac{\text{ROP} - L\bar d}{\sigma_d\sqrt L}\right) = \alpha
```

```math
\Longrightarrow\;\; \text{ROP} = L\bar d + z_\alpha\,\sigma_d\sqrt{L}, \qquad z_\alpha = \Phi^{-1}(\alpha).
```

Substituting (A4), $\sigma_d = c_v\bar d$, gives exactly the expressions implemented in code:

```math
\boxed{\;\text{LTD} = L\,\bar d,\qquad \text{SS} = z\,c_v\,\bar d\,\sqrt{L},\qquad \text{ROP} = \text{LTD} + \text{SS} = \bar d\big(L + z\,c_v\sqrt{L}\big)\;}
```

With the default $z = 1.65$, $\alpha = \Phi(1.65) = 0.9505$, a 95% cycle service level. The UI slider spans $z \in [0.5, 3.0]$, i.e. $\alpha \in [69.1\%, 99.87\%]$.

**Sensitivities** (useful for a parameter study):

```math
\frac{\partial\,\text{SS}}{\partial z} = c_v\bar d\sqrt L,\qquad
\frac{\partial\,\text{SS}}{\partial L} = \frac{z\,c_v\,\bar d}{2\sqrt L},\qquad
\frac{\partial\,\text{SS}}{\partial c_v} = z\,\bar d\sqrt L .
```

Safety stock is linear in $z$, $c_v$ and $\bar d$, and concave in $L$. Reaching higher service levels costs more and more stock, because $z_\alpha = \Phi^{-1}(\alpha)$ grows without bound as $\alpha \to 1$.

### 10.4 Days of inventory and the inventory gap

```math
\text{DOI} = \frac{S}{\bar d}\quad(\infty \text{ if } \bar d = 0,\, S>0), \qquad \text{Gap} = S - \text{ROP}.
```

### 10.5 Status classification as a partition of the stock axis

Since $\text{SS} \ge 0$ and the overstock multiplier $k > 1$, we have $0 \le \text{LTD} \le \text{ROP} < k\,\text{ROP}$. The non-negative stock axis therefore splits into disjoint intervals:

| Interval for $S$ | Status | Risk |
|---|---|---|
| $S \le \text{LTD}$ | Critical stockout risk | HIGH |
| $\text{LTD} < S < \text{ROP}$ | Low stock / reorder required | MEDIUM-HIGH |
| $\text{ROP} \le S \le k\cdot\text{ROP}$ | Healthy | LOW |
| $S > k\cdot\text{ROP}$ | Overstock ($k = 2.5$ by default) | MEDIUM |

plus the degenerate case $\bar d = 0,\ S = 0$, labelled "No demand signal".

**Interpretation of the boundaries.** Under (A1)–(A3), the probability of running out during one lead time when starting with stock $S$ and no incoming order is

```math
P_{\text{stockout}}(S) = P(D_L > S) = 1 - \Phi\!\left(\frac{S - L\bar d}{c_v\,\bar d\sqrt L}\right).
```

At $S = \text{LTD}$ this equals $1 - \Phi(0) = 50\%$, and at $S = \text{ROP}$ it equals $1-\alpha = 5\%$. The discrete statuses are therefore thresholds on a continuous stockout probability: Critical means a stockout is at least as likely as not, and Low means it lies between 5% and 50%. The paper can report $P_{\text{stockout}}(S)$ as a continuous risk score alongside the label.

### 10.6 Possible extension: stochastic lead time

If $L$ is random with mean $\bar L$ and variance $\sigma_L^2$, independent of demand, the law of total variance gives

```math
\operatorname{Var}(D_L) = \mathbb{E}[\operatorname{Var}(D_L\mid L)] + \operatorname{Var}(\mathbb{E}[D_L\mid L]) = \bar L\,\sigma_d^2 + \bar d^{\,2}\sigma_L^2,
```

so $\text{SS} = z\sqrt{\bar L\sigma_d^2 + \bar d^2\sigma_L^2}$. This is **not implemented**. It is the natural generalisation if lead-time data becomes available.

### 10.7 Calibrating $c_v$

The default $c_v = 0.30$ is an **assumed** policy parameter. The dataset cannot estimate the within-item, day-to-day variability that §10.2 requires, because it has no time dimension. The cross-sectional CV of $u_i = y_i/p_i$ across all item–outlet pairs is 0.596. That figure measures *between-product* dispersion, not temporal demand noise, and should not be substituted for $c_v$.

---

## 11. What-if analysis and implied price elasticity

*Code:* `src/analytics.py::run_what_if`.

For an original input $\mathbf{x}$ and a modified input $\mathbf{x}'$:

```math
\Delta y = \hat f(\mathbf{x}') - \hat f(\mathbf{x}), \qquad
\%\Delta y = \frac{\Delta y}{|\hat f(\mathbf{x})|}\times 100, \qquad
\Delta u = \frac{\hat f(\mathbf{x}')}{p'} - \frac{\hat f(\mathbf{x})}{p}.
```

**Implied price elasticity of unit demand.** Since $u(p) = f(p)/p$, using the quotient rule:

```math
\varepsilon_{u,p} = \frac{\partial u}{\partial p}\cdot\frac{p}{u}
= \frac{f'(p)\,p - f(p)}{p^2}\cdot\frac{p^2}{f(p)}
= \underbrace{\frac{f'(p)\,p}{f(p)}}_{\varepsilon_{y,p}} - 1 .
```

The price elasticity of **unit demand** is the elasticity of **sales value** minus one. Because $\hat f$ is piecewise constant (§6.4), $f'(p) = 0$ almost everywhere, so the derivative has to be estimated with a finite difference over a price change $\Delta p$:

```math
\hat\varepsilon_{y,p} \approx \frac{\Delta y / y}{\Delta p / p}.
```

*Example (base case of §14).* Raising MRP by 10% (140 → 154) moves predicted sales from 1738.4 to 2122.3, so $\hat\varepsilon_{y,p} = 0.2208/0.10 = 2.21$ and $\hat\varepsilon_{u,p} \approx 1.21$. Taken at face value, a positive unit elasticity runs against the law of demand. It shows that the model has learned a **cross-sectional association**: higher-MRP items sell more value, because MRP is confounded with product category and size. It has not learned a causal price response. A what-if on price should therefore be read as "items like this at a higher price point", not "this item, repriced".

---

## 12. Explainability: sensitivity scan and SHAP

*Code:* `src/analytics.py`.

### 12.1 One-at-a-time (OAT) sensitivity scan (fallback)

For each numeric feature $k \in \{\text{MRP}, \text{Visibility}, \text{Weight}\}$ and each relative perturbation $\delta \in \{-0.2, -0.1, 0, 0.1, 0.2\}$:

```math
y_k(\delta) = \hat f\big(\mathbf{x}_{-k},\; \max(x_k(1+\delta), 0)\big).
```

All other features are held fixed. This is a **local, one-dimensional slice** of $\hat f$. It ignores interactions and does not measure global importance. Because $\hat f$ is piecewise constant, the response curve is a step function: it may be flat over some intervals and jump at split thresholds. The response is also non-monotonic in this model. In the base case, visibility gives 1885 → 1756 → 1738 → 1807 → 2016 as $\delta$ goes from −20% to +20%.

### 12.2 SHAP (TreeSHAP), when installed

The Shapley value of feature $j$ for input $\mathbf{x}$ comes from cooperative game theory, with value function $v(S) = \mathbb{E}[\hat f(\mathbf{X}) \mid \mathbf{X}_S = \mathbf{x}_S]$:

```math
\phi_j(\mathbf{x}) = \sum_{S \subseteq \{1..d\}\setminus\{j\}} \frac{|S|!\,(d-|S|-1)!}{d!}\Big[v(S\cup\{j\}) - v(S)\Big].
```

It is the unique attribution that satisfies four axioms: **efficiency** ($\sum_j \phi_j = \hat f(\mathbf{x}) - \mathbb{E}[\hat f]$), **symmetry**, **dummy** (a feature never used gets $\phi_j = 0$) and **additivity** across trees. Two consequences follow for this model. By *dummy*, `Outlet_Years` always receives $\phi = 0$ (§6.5). By *additivity*, the SHAP values of the ensemble equal $0.1\times$ the sum of the per-tree SHAP values.

Computing this naively costs $O(2^d)$ model evaluations. TreeSHAP computes it exactly for tree ensembles in $O(T\,L\,D^2)$, with $T = 200$ trees, $L \le 31$ leaves and depth $D$, by tracking the proportion of subsets that flow down each path. SHAP is **local and exact** for the model. The sensitivity scan in §12.1 is local and approximate.

---

## 13. Rule-based classification layer

*Code:* `src/analytics.py`.

**Min–max position.** For a numeric input with training range $[a, b]$:

```math
\pi(x) = \frac{x - a}{b - a} \in [0,1], \qquad
\text{level}(x) = \begin{cases}\text{Low} & \pi < 1/3\\ \text{Moderate} & 1/3 \le \pi < 2/3\\ \text{High} & \pi \ge 2/3\end{cases}
```

The ranges are MRP $[30, 270]$, visibility $[0, 0.33]$ and weight $[4.5, 21.5]$. These are equal-*width* bins on the range. The demand levels of §8, by contrast, are equal-*frequency* bins (terciles).

**Recommendations** are a deterministic function $\mathcal{R}: (\text{status}, \text{demand level}, \text{MRP level}) \to$ set of actions, i.e. a lookup over the $5 \times 3 \times 3$ product space. Each recommendation can be traced to the condition that triggered it, so the system is fully auditable.

---

## 14. Worked end-to-end example

**Input:** a Dairy item, Low Fat, weight 12.9, visibility 0.07, MRP ₹140, at outlet OUT049 (est. 1999, Medium, Tier 1, Supermarket Type1).

| Step | Computation | Value |
|---|---|---|
| Encoding | Fat=1, Type=4, Outlet=9, Size=1, Loc=0, OType=1, Years=2026−1999 | 27 |
| Model | $\hat y = \hat f(\mathbf{x})$ | **₹1738.39** |
| Units (30 days) | $\hat u = 1738.39 / 140$ | **12.42** → Moderate (11 ≤ û < 19) |
| Range | $1738.39 \pm 745.80$ | ₹992.59 – ₹2484.19 |
| Confidence | $745.80 / 1738.39$ | 42.9% → **Low** |
| Daily demand | $\bar d = 12.42 / 30$ | 0.4139 |
| Lead-time demand | $7 \times 0.4139$ | 2.897 |
| Safety stock | $1.65 \times 0.30 \times 0.4139 \times \sqrt7$ | 0.542 |
| Reorder point | $2.897 + 0.542$ | **3.44 units** |
| Overstock threshold | $2.5 \times 3.44$ | 8.60 units |

With on-hand stock $S = 5$ the status is **Healthy** ($3.44 \le 5 \le 8.60$), and $P_{\text{stockout}}(5) = 1 - \Phi\big((5 - 2.897)/0.3285\big) \approx 1 - \Phi(6.40) \approx 0$. With $S = 3$ the status is **Low stock / reorder** and $P_{\text{stockout}} = 1-\Phi(0.31) \approx 37.7\%$.

---

## 15. Threats to validity

These are stated plainly so the paper can either address them or list them as limitations.

1. **No temporal dimension.** The model performs cross-sectional regression, not time-series forecasting. Seasonality, trend and autocorrelation are not modelled.
2. **Model selection on the test set.** All six models were compared on the same held-out set that reports the final metrics, with no separate validation set or cross-validation. The reported error of the "best" model is therefore biased downward (a winner's-curse effect). K-fold CV with a final untouched test set would fix this.
3. **Imputation before splitting.** The `Item_Weight` mean and `Outlet_Size` mode were computed on the full dataset before the split, which leaks a small amount of test information into training.
4. **Ordinal label encoding** of nominal categories (§2.3).
5. **Uncleaned categories.** `Item_Fat_Content` has 5 spellings for 2 underlying classes. The app keeps them for fidelity to the trained model.
6. **Zero visibility.** 526 rows have `Item_Visibility = 0`, which is physically implausible for an item on sale. These are probably missing values coded as zero.
7. **Redundant feature.** `Outlet_Years` duplicates `Outlet_Establishment_Year` (§2.2).
8. **Deployed ≠ selected model.** LightGBM is deployed while Gradient Boosting was selected (§7).
9. **Heuristic uncertainty.** The ±MAE band is not calibrated per prediction (§9).
10. **Assumed inventory parameters.** $T$, $L$, $c_v$ and $z$ are policy inputs, not estimated from data (§10.7).
11. **Associational, not causal.** What-if price effects are not causal price elasticities (§11).

---

## 16. References

1. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
2. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proc. KDD*, 785–794.
3. Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS 30*.
4. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
5. Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). *Classification and Regression Trees*. Wadsworth.
6. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
7. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
8. Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
9. Silver, E. A., Pyke, D. F., & Thomas, D. J. (2016). *Inventory and Production Management in Supply Chains* (4th ed.). CRC Press.
10. Nahmias, S., & Olsen, T. L. (2015). *Production and Operations Analysis* (7th ed.). Waveland Press.
11. Shapley, L. S. (1953). A value for n-person games. In *Contributions to the Theory of Games II*, 307–317.
