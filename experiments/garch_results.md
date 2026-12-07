# GARCH-X Results: VVIX/VIX Ratio as External Variance Predictor

**Data:** 2018-01-01 to 2026-12-04  
**Factor:** VVIX/VIX ratio, lagged 1 day  
**Method A (mean-eq GARCH-X):** `arch_model(returns, x=ratio_L1, vol='Garch', p=1, q=1)` — ratio enters the conditional mean equation with GARCH(1,1) residuals.  
**Method B (auxiliary variance regression):** OLS of GARCH(1,1) conditional variance on lagged ratio (HC3 robust SEs).  
**LR test:** `2*(LL_X - LL_base)` ~ χ²(1).

---

## A. Mean-Equation GARCH-X

| Equity | γ | t-stat | p-value | Sig | LR stat | LR p | Sig | ΔAIC | ΔBIC |
|--------|---|--------|---------|-----|---------|------|-----|------|------|
| NVDA | -0.0758 | -1.48 | 0.1391 | ns | 2.162 | 0.1415 | ns | -0.16 | 5.55 |
| SMCI | -0.1544 | -1.73 | 0.0829 | ns | 4.42 | 0.0355 | * | -2.42 | 3.29 |
| AMD | 0.0302 | 0.46 | 0.6462 | ns | 0.237 | 0.6262 | ns | 1.76 | 7.47 |

---

## B. Auxiliary Variance Regression

OLS: `GARCH(1,1) conditional variance ~ α + γ·ratio_L1`

| Equity | γ (var) | t-stat | p-value | Sig | R² |
|--------|---------|--------|---------|-----|----|
| NVDA | -3.1979 | -14.39 | 0.0 | *** | 0.1525 |
| SMCI | -1.5592 | -5.47 | 0.0 | *** | 0.0086 |
| AMD | -1.7884 | -14.1 | 0.0 | *** | 0.0987 |

---

## Interpretation

**Method A (mean-eq GARCH-X):** Tests whether the VVIX/VIX ratio carries incremental predictive power for *returns* beyond the GARCH conditional variance filter. A significant γ means ratio helps predict the sign/magnitude of returns even after controlling for time-varying vol.

**Method B (auxiliary variance):** Tests whether the VVIX/VIX ratio explains *conditional variance* beyond GARCH(1,1) itself. This is the variance-equation GARCH-X hypothesis — does equity fear (ratio↑) predict future GPU-proxy vol beyond return history? A significant γ here with positive sign confirms the Granger causality result in a vol-forecasting framework.

**LR test:** Formal model comparison — GARCH-X improves fit over base GARCH only if LR p < 0.05.

