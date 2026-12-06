# VVIX/VIX as a GPU Compute Market Factor — Statistical Results

**Data range:** 2018-04-04 to 2026-12-04  
**Observations after warm-up:** 2173  
**Factor:** VVIX/VIX ratio, signal = ratio < 63-day rolling 95th percentile  
**% days in market (signal = 1):** 86.3%  

---

## A. Returns Predictability (IC Analysis)

Information Coefficient = Pearson/Spearman correlation of VVIX/VIX ratio with forward equity returns.
All p-values are two-tailed. * p<0.05, ** p<0.01, *** p<0.001

| Equity | Horizon | Pearson r | 95% CI | p-value | Spearman rho | p-value | n |
|--------|---------|-----------|--------|---------|--------------|---------|---|
| NVDA | 1w | -0.0702 ** | [-0.112, -0.028] | 0.0011 | -0.0764 *** | 0.0004 | 2168 |
| NVDA | 2w | -0.0938 *** | [-0.135, -0.052] | 0.0000 | -0.0952 *** | 0.0000 | 2163 |
| NVDA | 1m | -0.1528 *** | [-0.194, -0.111] | 0.0000 | -0.1515 *** | 0.0000 | 2152 |
| NVDA | 3m | -0.2606 *** | [-0.300, -0.220] | 0.0000 | -0.2370 *** | 0.0000 | 2110 |
| SMCI | 1w | -0.0469 * | [-0.089, -0.005] | 0.0288 | -0.0737 *** | 0.0006 | 2168 |
| SMCI | 2w | -0.0606 ** | [-0.103, -0.019] | 0.0048 | -0.0915 *** | 0.0000 | 2163 |
| SMCI | 1m | -0.0963 *** | [-0.138, -0.054] | 0.0000 | -0.1421 *** | 0.0000 | 2152 |
| SMCI | 3m | -0.2121 *** | [-0.252, -0.171] | 0.0000 | -0.4763 *** | 0.0000 | 2110 |
| AMD | 1w | -0.0212 (ns) | [-0.063, 0.021] | 0.3235 | -0.0217 (ns) | 0.3121 | 2168 |
| AMD | 2w | -0.0145 (ns) | [-0.057, 0.028] | 0.4996 | -0.0239 (ns) | 0.2669 | 2163 |
| AMD | 1m | -0.0283 (ns) | [-0.070, 0.014] | 0.1898 | -0.0365 (ns) | 0.0909 | 2152 |
| AMD | 3m | -0.0631 ** | [-0.105, -0.020] | 0.0038 | -0.0822 *** | 0.0002 | 2110 |

**Rolling 252-day IC (NVDA 1-month):** mean = -0.2225, std = 0.2267, % positive = 21.6%, observations = 1921

---

## B. Volatility Regime Prediction

**Regime definition:** NVDA 30-day realized vol > 63-day rolling 95th percentile

- High-vol regime frequency: 16.2% of days
- Logistic regression ROC-AUC (VVIX/VIX ratio → NVDA high-vol regime): **0.5827**
  - AUC > 0.5 indicates predictive power; random classifier = 0.5
- Chi-squared test (ratio quintile vs high-vol): chi2 = 30.4594, p = 0.000004 ***, dof = 4

**Granger Causality: VVIX/VIX ratio → NVDA 30-day realized vol**

| Lag (days) | F-stat | p-value | Significant? |
|------------|--------|---------|--------------|
| 1 | 9.1663 | 0.002495 | Yes ** |
| 2 | 5.2569 | 0.005279 | Yes ** |
| 3 | 5.6506 | 0.000745 | Yes *** |
| 4 | 4.5010 | 0.001270 | Yes ** |
| 5 | 4.3523 | 0.000606 | Yes *** |

---

## C. Simple Factor Portfolio (NVDA)

**Rule:** Long NVDA when VVIX/VIX ratio < 63-day rolling 95th percentile (signal=1). Cash otherwise.

| Metric | VVIX-Filtered NVDA | NVDA Buy-and-Hold | SPY Buy-and-Hold |
|--------|-------------------|-------------------|-----------------|
| Annualized Return | 58.68% | 65.93% | 16.44% |
| Annualized Vol    | 49.93% | 51.86% | 19.05% |
| Sharpe Ratio      | 1.18 | 1.27 | 0.86 |
| Max Drawdown      | -64.72% | -66.34% | -33.72% |
| Total Return      | 1748.49% | 2399.77% | 217.55% |

**OLS Alpha vs SPY:** ann. alpha = 20.79%, t-stat = 1.522, p = 0.1281 (ns), beta = 1.795
**% days in market:** 86.3%

---

## D. Cross-Sectional Check (SMCI, AMD)

Same VVIX/VIX signal (derived from NVDA/VVIX data) applied to SMCI and AMD.

| Metric | SMCI Strategy | SMCI B&H | AMD Strategy | AMD B&H |
|--------|--------------|----------|-------------|---------|
| Ann. Return | 80.47% | 84.52% | 75.12% | 85.11% |
| Ann. Vol    | 74.01% | 77.36% | 56.08% | 58.41% |
| Sharpe      | 1.09 | 1.09 | 1.34 | 1.46 |
| Max DD      | -82.68% | -84.84% | -68.38% | -65.45% |
| Alpha vs SPY | 43.67% (ns) | — | 34.01% (ns) | — |

**IC (1-month horizon):**

| Equity | Pearson r | p-value | Spearman rho | p-value |
|--------|-----------|---------|--------------|---------|
| NVDA | -0.1528 *** | 0.0000 | -0.1515 *** | 0.0000 |
| SMCI | -0.0963 *** | 0.0000 | -0.1421 *** | 0.0000 |
| AMD | -0.0283 (ns) | 0.1898 | -0.0365 (ns) | 0.0909 |

---

## Verdict: Does VVIX/VIX Work as a GPU Market Factor?

### Evidence For

- VVIX/VIX ratio has statistically significant IC with NVDA 1-month forward returns (Pearson r = -0.1528, p = 0.0000).
- Granger causality: VVIX/VIX ratio Granger-causes NVDA realized vol at lag 5 (F = 4.3523, p = 0.000606).
- Vol regime prediction: ROC-AUC = 0.5827 (meaningfully above random 0.5).

### Evidence Against / Caveats

- Strategy Sharpe (1.18) does NOT beat buy-and-hold (1.27) on a risk-adjusted basis.
- OLS alpha vs SPY is not significant (p = 0.1281); outperformance may be pure NVDA beta.
- NVDA is a highly idiosyncratic stock; signal may capture momentum or sector rotation, not pure GPU compute demand.
- Sharpe improvement (if any) partly reflects being out of the market during crashes — this reduces drawdown but also misses rebounds.
- No GPU spot price data available for direct validation; NVDA is a noisy proxy.
- Short data history (2018 to present, ~6 years) limits statistical power.

### Summary

The VVIX/VIX ratio shows **statistically significant** IC with NVDA forward returns at the 1-month horizon, consistent with the hypothesis that equity complacency predicts GPU-proxy demand. The simple long/cash strategy does not improve risk-adjusted returns vs buy-and-hold NVDA (Sharpe 1.18 vs 1.27). The factor does not clearly generalize cross-sectionally to AMD. **Conclusion: VVIX/VIX is a useful risk-filter for GPU-proxy equities, but it functions primarily as a drawdown reducer rather than an alpha generator.**
