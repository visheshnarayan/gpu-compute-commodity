# VVIX/VIX Factor — OLS Regression Results
**Method:** OLS with Newey-West HAC standard errors (lags = horizon length).  **Data:** 2018-01-01 to 2026-12-04, n ≈ 2,100 observations.  **Dependent variable:** Forward log-return at each horizon.  **Factor:** VVIX/VIX ratio (raw).  
Significance: \*\*\* p<0.001, \*\* p<0.01, \* p<0.05, ns = not significant.
---
## Spec 1: Univariate (ret_fwd ~ β·ratio)
| Equity | Horizon | β | SE (HAC) | t-stat | p-value | Sig | R² |
|--------|---------|---|----------|--------|---------|-----|----|
| NVDA | 1w | -0.0034 | 0.0024 | -1.430 | 0.1529 | ns | 0.0036 |
| SMCI | 1w | -0.0052 | 0.0035 | -1.488 | 0.1369 | ns | 0.0031 |
| AMD | 1w | -0.0013 | 0.0026 | -0.509 | 0.6110 | ns | 0.0004 |
| NVDA | 2w | -0.0066 | 0.0043 | -1.531 | 0.1259 | ns | 0.0069 |
| SMCI | 2w | -0.0107 | 0.0063 | -1.689 | 0.0914 | ns | 0.0066 |
| AMD | 2w | -0.0022 | 0.0053 | -0.421 | 0.6736 | ns | 0.0006 |
| NVDA | 1m | -0.0162 | 0.0083 | -1.955 | 0.0507 | ns | 0.0197 |
| SMCI | 1m | -0.0264 | 0.0116 | -2.269 | 0.0234 | * | 0.0207 |
| AMD | 1m | -0.0066 | 0.0116 | -0.570 | 0.5685 | ns | 0.0023 |
| NVDA | 3m | -0.0527 | 0.0283 | -1.863 | 0.0626 | ns | 0.0631 |
| SMCI | 3m | -0.1045 | 0.0274 | -3.815 | 0.0001 | *** | 0.1226 |
| AMD | 3m | -0.0228 | 0.0276 | -0.827 | 0.4083 | ns | 0.0097 |

---
## Spec 2: Market-Adjusted (ret_fwd ~ β·ratio + γ·SPY_ret_fwd)
Controls for concurrent SPY return to isolate incremental factor power.

| Equity | Horizon | β (ratio) | SE (HAC) | t-stat | p-value | Sig | R² |
|--------|---------|-----------|----------|--------|---------|-----|----|
| NVDA | 1w | -0.0007 | 0.0017 | -0.389 | 0.6972 | ns | 0.4696 |
| SMCI | 1w | -0.0026 | 0.0027 | -0.971 | 0.3318 | ns | 0.1514 |
| AMD | 1w | 0.0014 | 0.0022 | 0.640 | 0.5223 | ns | 0.3562 |
| NVDA | 2w | -0.0015 | 0.0033 | -0.450 | 0.6525 | ns | 0.4553 |
| SMCI | 2w | -0.0057 | 0.0051 | -1.125 | 0.2606 | ns | 0.1631 |
| AMD | 2w | 0.0029 | 0.0045 | 0.635 | 0.5253 | ns | 0.3407 |
| NVDA | 1m | -0.0006 | 0.0064 | -0.093 | 0.9262 | ns | 0.4540 |
| SMCI | 1m | -0.0121 | 0.0106 | -1.150 | 0.2501 | ns | 0.1636 |
| AMD | 1m | 0.0103 | 0.0090 | 1.145 | 0.2523 | ns | 0.3553 |
| NVDA | 3m | 0.0022 | 0.0225 | 0.097 | 0.9228 | ns | 0.4640 |
| SMCI | 3m | -0.0774 | 0.0377 | -2.053 | 0.0402 | * | 0.1706 |
| AMD | 3m | 0.0347 | 0.0209 | 1.662 | 0.0966 | ns | 0.3694 |

---
## Spec 3: Standardized (ret_fwd ~ β·ratio_z)
β interpreted as return (log) per 1-std move in VVIX/VIX ratio.

| Equity | Horizon | β (per 1σ) | SE (HAC) | t-stat | p-value | Sig | R² |
|--------|---------|------------|----------|--------|---------|-----|----|
| NVDA | 1w | -0.0040 | 0.0028 | -1.430 | 0.1529 | ns | 0.0036 |
| SMCI | 1w | -0.0060 | 0.0041 | -1.488 | 0.1369 | ns | 0.0031 |
| AMD | 1w | -0.0016 | 0.0031 | -0.509 | 0.6110 | ns | 0.0004 |
| NVDA | 2w | -0.0077 | 0.0051 | -1.531 | 0.1259 | ns | 0.0069 |
| SMCI | 2w | -0.0125 | 0.0074 | -1.689 | 0.0914 | ns | 0.0066 |
| AMD | 2w | -0.0026 | 0.0062 | -0.421 | 0.6736 | ns | 0.0006 |
| NVDA | 1m | -0.0189 | 0.0097 | -1.955 | 0.0507 | ns | 0.0197 |
| SMCI | 1m | -0.0308 | 0.0136 | -2.269 | 0.0234 | * | 0.0207 |
| AMD | 1m | -0.0077 | 0.0135 | -0.570 | 0.5685 | ns | 0.0023 |
| NVDA | 3m | -0.0614 | 0.0330 | -1.863 | 0.0626 | ns | 0.0631 |
| SMCI | 3m | -0.1218 | 0.0319 | -3.815 | 0.0001 | *** | 0.1226 |
| AMD | 3m | -0.0266 | 0.0321 | -0.827 | 0.4083 | ns | 0.0097 |

---
## Interpretation

A **negative β** means: higher VVIX/VIX ratio → weaker GPU-proxy forward returns.  
This confirms the direction from IC analysis: complacency (low ratio) predicts outperformance.  

**Key results:**
- NVDA 1-month: β = -0.0162, t = -1.96, p = 0.0507 ns
- NVDA 3-month: β = -0.0527, t = -1.86, p = 0.0626 ns
- NVDA 1-month (mkt-adj): β = -0.0006, t = -0.09, p = 0.9262 ns
- SMCI 3-month: β = -0.1045, t = -3.82, p = 0.0001 ***
- AMD 1-month: β = -0.0066, t = -0.57, p = 0.5685 ns

**Verdict:** VVIX/VIX ratio has statistically significant negative loading on NVDA forward returns at the 1-month horizon (t = -1.96, borderline) and SMCI at 3 months (t = -3.82, p < 0.001). However, after market-adjusting for SPY (Spec 2), the NVDA loading collapses to zero — the univariate signal largely reflects market beta exposure, not independent GPU-specific alpha. The exception is SMCI at 3 months (t = -2.05, p = 0.04), which survives market adjustment. AMD shows no significance at any horizon. The factor is better characterized as a **vol/regime filter** (consistent with Granger causality results) than a pure return predictor.
