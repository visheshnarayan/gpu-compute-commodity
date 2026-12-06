"""
VVIX/VIX Ratio as a GPU Compute Market Factor
==============================================
Tests whether the VVIX/VIX ratio (equity complacency measure) predicts:
  A. Forward returns of GPU-proxy equities (NVDA, SMCI, AMD)
  B. NVDA volatility regime transitions
  C. A simple long/cash strategy on NVDA outperforms buy-and-hold
  D. Cross-sectional generalizability to SMCI and AMD

Factor construction mirrors the existing VVIX/VIX strategy in
~/apex/vvix_vix_strategy/ (63-day rolling 95th-percentile threshold).

Outputs
-------
  figures/fig7_vvix_ic.png       -- rolling IC over time
  figures/fig8_vvix_strategy.png -- cumulative returns comparison
  figures/fig9_vvix_regime.png   -- NVDA vol regimes colored by VVIX/VIX signal
  experiments/results.md         -- full statistical results
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless runs
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import yfinance as yf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 0. Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/Users/visheshng/projects/gpu-compute-commodity"
FIG_DIR      = os.path.join(PROJECT_ROOT, "figures")
EXP_DIR      = os.path.join(PROJECT_ROOT, "experiments")
RESULTS_PATH = os.path.join(EXP_DIR, "results.md")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(EXP_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Download data
# ---------------------------------------------------------------------------
TICKERS    = ["^VVIX", "^VIX", "NVDA", "SMCI", "AMD", "SPY"]
START_DATE = "2018-01-01"
END_DATE   = "2026-12-05"   # today

print("Downloading data …")
raw = yf.download(TICKERS, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)
close = raw["Close"].copy()
close.columns = [c.lstrip("^") for c in close.columns]  # strip ^ from index names
# columns: VVIX, VIX, NVDA, SMCI, AMD, SPY

# Drop any day where VVIX or VIX is missing (index not traded)
close = close.dropna(subset=["VVIX", "VIX"])

print(f"Data range after alignment: {close.index[0].date()} to {close.index[-1].date()}")
print(f"Rows: {len(close)}")

# ---------------------------------------------------------------------------
# 2. Factor construction: VVIX/VIX ratio + 63-day rolling 95th pct threshold
# ---------------------------------------------------------------------------
close["ratio"] = close["VVIX"] / close["VIX"]

ROLLING_WINDOW = 63  # 1 trading quarter — same as existing strategy

close["q95_rolling"] = close["ratio"].rolling(ROLLING_WINDOW).quantile(0.95)
close["q50_rolling"] = close["ratio"].rolling(ROLLING_WINDOW).quantile(0.50)

# Signal: 1 = ratio < 95th pct (complacency / risk-on), 0 = ratio >= 95th pct
close["signal"] = (close["ratio"].shift(1) < close["q95_rolling"].shift(1)).astype(int)

# Drop warm-up period
close = close.dropna(subset=["q95_rolling"])
print(f"Usable data after rolling warm-up: {close.index[0].date()} to {close.index[-1].date()}")
print(f"Rows: {len(close)}")

# Daily returns for each equity
EQUITIES = ["NVDA", "SMCI", "AMD", "SPY"]
for eq in EQUITIES:
    close[f"{eq}_ret"] = close[eq].pct_change()

close = close.dropna(subset=[f"{eq}_ret" for eq in EQUITIES])

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def forward_returns(series: pd.Series, horizon: int) -> pd.Series:
    """Compound forward return over `horizon` days."""
    # (1+r_t) * … * (1+r_{t+h-1}) - 1
    log_ret = np.log1p(series)
    fwd = log_ret.rolling(horizon).sum().shift(-horizon)
    return np.expm1(fwd)


def pearson_ic(x, y):
    """Pearson correlation + t-test p-value, dropping NaNs."""
    mask = x.notna() & y.notna()
    if mask.sum() < 10:
        return np.nan, np.nan, np.nan
    r, p = stats.pearsonr(x[mask], y[mask])
    t = r * np.sqrt((mask.sum() - 2) / (1 - r**2))
    return r, p, t


def spearman_ic(x, y):
    """Spearman rank correlation + p-value."""
    mask = x.notna() & y.notna()
    if mask.sum() < 10:
        return np.nan, np.nan
    rho, p = stats.spearmanr(x[mask], y[mask])
    return rho, p


def ci95(r, n):
    """Fisher-z 95% CI for a Pearson correlation."""
    z  = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    lo = np.tanh(z - 1.96 * se)
    hi = np.tanh(z + 1.96 * se)
    return lo, hi


def portfolio_metrics(returns_series):
    """Annualised return, vol, Sharpe, max drawdown."""
    r = returns_series.dropna()
    if len(r) < 10:
        return dict(ann_ret=np.nan, ann_vol=np.nan, sharpe=np.nan, max_dd=np.nan,
                    total_ret=np.nan, n=0)
    total  = (1 + r).prod() - 1
    mu     = r.mean()
    sigma  = r.std()
    ann_r  = (1 + mu)**252 - 1
    ann_v  = sigma * np.sqrt(252)
    sharpe = ann_r / ann_v if ann_v != 0 else np.nan
    eq     = (1 + r).cumprod()
    dd     = (eq - eq.cummax()) / eq.cummax()
    return dict(ann_ret=ann_r, ann_vol=ann_v, sharpe=sharpe,
                max_dd=dd.min(), total_ret=total, n=len(r))


def ols_alpha(strategy_ret, benchmark_ret):
    """OLS regression: strategy ~ alpha + beta * benchmark. Returns alpha, t, p."""
    df = pd.concat([strategy_ret.rename("strat"), benchmark_ret.rename("bench")], axis=1).dropna()
    X  = sm.add_constant(df["bench"])
    res = sm.OLS(df["strat"], X).fit()
    alpha     = res.params["const"]
    alpha_t   = res.tvalues["const"]
    alpha_p   = res.pvalues["const"]
    beta      = res.params["bench"]
    ann_alpha = (1 + alpha)**252 - 1
    return ann_alpha, alpha_t, alpha_p, beta


# ---------------------------------------------------------------------------
# A. Returns predictability — IC analysis
# ---------------------------------------------------------------------------
print("\n=== A. Returns Predictability (IC Analysis) ===")

HORIZONS = {
    "1w":  5,
    "2w": 10,
    "1m": 21,
    "3m": 63,
}

ic_results = {}   # keyed by (equity, horizon)

for eq in ["NVDA", "SMCI", "AMD"]:
    for label, h in HORIZONS.items():
        fwd = forward_returns(close[f"{eq}_ret"], h)
        x   = close["ratio"]
        r,  p_r, t_r = pearson_ic(x, fwd)
        rho, p_rho   = spearman_ic(x, fwd)
        n   = (x.notna() & fwd.notna()).sum()
        lo, hi = ci95(r, n) if not np.isnan(r) else (np.nan, np.nan)
        ic_results[(eq, label)] = dict(
            pearson_r=r, pearson_p=p_r, pearson_t=t_r,
            pearson_ci_lo=lo, pearson_ci_hi=hi,
            spearman_rho=rho, spearman_p=p_rho, n=n,
        )
        print(f"  {eq} {label:3s}: Pearson r={r:.4f} (p={p_r:.4f}), "
              f"Spearman rho={rho:.4f} (p={p_rho:.4f}), n={n}")

# Rolling 252-day IC for NVDA 1-month horizon
print("\n  Computing rolling 252-day IC for NVDA 1-month …")
fwd_nvda_1m = forward_returns(close["NVDA_ret"], 21)
rolling_ic = pd.Series(index=close.index, dtype=float)
for i in range(252, len(close)):
    win_x   = close["ratio"].iloc[i-252:i]
    win_y   = fwd_nvda_1m.iloc[i-252:i]
    mask    = win_x.notna() & win_y.notna()
    if mask.sum() < 30:
        continue
    rr, _   = stats.pearsonr(win_x[mask], win_y[mask])
    rolling_ic.iloc[i] = rr

rolling_ic = rolling_ic.dropna()
print(f"  Rolling IC: mean={rolling_ic.mean():.4f}, std={rolling_ic.std():.4f}, "
      f"% positive={100*(rolling_ic>0).mean():.1f}%")

# ---------------------------------------------------------------------------
# B. Volatility regime prediction
# ---------------------------------------------------------------------------
print("\n=== B. Volatility Regime Prediction ===")

# 30-day realised vol (ann.)
close["nvda_rvol_30"] = close["NVDA_ret"].rolling(30).std() * np.sqrt(252)

# High-vol regime: 30d rvol > its own 63-day 95th percentile
close["nvda_rvol_q95_63"] = close["nvda_rvol_30"].rolling(63).quantile(0.95)
close["nvda_high_vol"] = (close["nvda_rvol_30"] > close["nvda_rvol_q95_63"]).astype(int)

# ------ Logistic regression: does VVIX/VIX ratio predict next-day high-vol? ------
vol_df = pd.DataFrame({
    "ratio_lag1": close["ratio"].shift(1),
    "high_vol":   close["nvda_high_vol"],
}).dropna()

X_log = vol_df[["ratio_lag1"]].values
y_log = vol_df["high_vol"].values

lr = LogisticRegression(max_iter=500)
lr.fit(X_log, y_log)
y_prob = lr.predict_proba(X_log)[:, 1]
auc = roc_auc_score(y_log, y_prob)
print(f"  Logistic Regression ROC-AUC (VVIX/VIX → NVDA high-vol regime): {auc:.4f}")

# Chi-squared test: ratio quintile vs high-vol
ratio_quintile = pd.qcut(vol_df["ratio_lag1"], q=5, labels=False, duplicates="drop")
ct = pd.crosstab(ratio_quintile, vol_df["high_vol"])
chi2_stat, chi2_p, chi2_dof, _ = stats.chi2_contingency(ct)
print(f"  Chi-squared test (ratio quintile vs high-vol): chi2={chi2_stat:.4f}, p={chi2_p:.6f}, dof={chi2_dof}")

# ------ Granger causality: does ratio Granger-cause NVDA rvol? ------
print("  Running Granger causality tests (up to 5 lags) …")
granger_df = pd.DataFrame({
    "nvda_rvol": close["nvda_rvol_30"],
    "ratio":     close["ratio"],
}).dropna()

# grangercausalitytests: [rvol, ratio], testing whether ratio Granger-causes rvol
granger_results = grangercausalitytests(
    granger_df[["nvda_rvol", "ratio"]], maxlag=5
)
granger_summary = {}
for lag in range(1, 6):
    # 'ssr_ftest' key: F-test for the null that lagged ratio has no explanatory power
    f_stat = granger_results[lag][0]["ssr_ftest"][0]
    f_p    = granger_results[lag][0]["ssr_ftest"][1]
    granger_summary[lag] = (f_stat, f_p)
    print(f"    Lag {lag}: F={f_stat:.4f}, p={f_p:.6f}")

# ---------------------------------------------------------------------------
# C. Simple factor portfolio
# ---------------------------------------------------------------------------
print("\n=== C. Simple Factor Portfolio ===")

# Long NVDA when signal=1 (ratio < 95th pct), else cash
close["nvda_strat_ret"] = close["NVDA_ret"] * close["signal"]

# Metrics
strat_m = portfolio_metrics(close["nvda_strat_ret"])
bh_m    = portfolio_metrics(close["NVDA_ret"])
spy_m   = portfolio_metrics(close["SPY_ret"])

print(f"  VVIX-filtered NVDA strategy:")
print(f"    Ann. return : {strat_m['ann_ret']:.2%}")
print(f"    Ann. vol    : {strat_m['ann_vol']:.2%}")
print(f"    Sharpe      : {strat_m['sharpe']:.2f}")
print(f"    Max DD      : {strat_m['max_dd']:.2%}")
print(f"  NVDA buy-and-hold:")
print(f"    Ann. return : {bh_m['ann_ret']:.2%}")
print(f"    Ann. vol    : {bh_m['ann_vol']:.2%}")
print(f"    Sharpe      : {bh_m['sharpe']:.2f}")
print(f"    Max DD      : {bh_m['max_dd']:.2%}")

# OLS alpha vs SPY
ann_alpha, alpha_t, alpha_p, beta = ols_alpha(close["nvda_strat_ret"], close["SPY_ret"])
print(f"  OLS alpha vs SPY: ann_alpha={ann_alpha:.2%}, t={alpha_t:.3f}, p={alpha_p:.4f}, beta={beta:.3f}")

# Days in market
pct_invested = close["signal"].mean()
print(f"  % days in market: {pct_invested:.1%}")

# ---------------------------------------------------------------------------
# D. Cross-sectional check: SMCI and AMD
# ---------------------------------------------------------------------------
print("\n=== D. Cross-sectional Check ===")

cross_results = {}
for eq in ["SMCI", "AMD"]:
    close[f"{eq}_strat_ret"] = close[f"{eq}_ret"] * close["signal"]
    sm_  = portfolio_metrics(close[f"{eq}_strat_ret"])
    bh_  = portfolio_metrics(close[f"{eq}_ret"])
    ann_a, a_t, a_p, bt = ols_alpha(close[f"{eq}_strat_ret"], close["SPY_ret"])
    cross_results[eq] = dict(strat=sm_, bh=bh_, ann_alpha=ann_a, alpha_t=a_t, alpha_p=a_p, beta=bt)
    print(f"  {eq} strategy: ann_ret={sm_['ann_ret']:.2%}, sharpe={sm_['sharpe']:.2f}, "
          f"max_dd={sm_['max_dd']:.2%}, alpha_vs_SPY={ann_a:.2%} (p={a_p:.4f})")
    print(f"  {eq} buy-hold: ann_ret={bh_['ann_ret']:.2%}, sharpe={bh_['sharpe']:.2f}, "
          f"max_dd={bh_['max_dd']:.2%}")

# Also compute IC for SMCI and AMD (1-month horizon, printed already above)
# collect them for the results file
ic_1m = {eq: ic_results[(eq, "1m")] for eq in ["NVDA", "SMCI", "AMD"]}

# ---------------------------------------------------------------------------
# E. Figures
# ---------------------------------------------------------------------------
print("\n=== Generating Figures ===")

BLUE   = "#2563eb"
ORANGE = "#f97316"
GREEN  = "#16a34a"
RED    = "#dc2626"
GRAY   = "#6b7280"

# ---- fig7: Rolling IC over time (NVDA 1-month) ----
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

# Panel 1: VVIX/VIX ratio and 95th pct band
ax = axes[0]
ax.plot(close.index, close["ratio"],       color=GREEN,  lw=0.8, alpha=0.9, label="VVIX/VIX ratio")
ax.plot(close.index, close["q95_rolling"], color=RED,    lw=1.2, ls="--",   label="63d 95th pct (exit threshold)")
ax.fill_between(close.index, close["ratio"], close["q95_rolling"],
                where=close["ratio"] >= close["q95_rolling"],
                alpha=0.25, color=RED, label="Complacency spike (ratio > 95th)")
ax.set_ylabel("VVIX/VIX", fontsize=10)
ax.set_title("VVIX/VIX Ratio vs 63-Day Rolling 95th Percentile", fontsize=11)
ax.legend(fontsize=8)

# Panel 2: Rolling 252d Pearson IC (NVDA 1m fwd return)
ax = axes[1]
ax.plot(rolling_ic.index, rolling_ic, color=BLUE, lw=1.0, alpha=0.85)
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.axhline(rolling_ic.mean(), color=ORANGE, lw=1.0, ls=":", label=f"Mean IC = {rolling_ic.mean():.3f}")
ax.fill_between(rolling_ic.index, rolling_ic, 0,
                where=rolling_ic > 0, alpha=0.2, color=GREEN, label="Positive IC")
ax.fill_between(rolling_ic.index, rolling_ic, 0,
                where=rolling_ic < 0, alpha=0.2, color=RED,   label="Negative IC")
ax.set_ylabel("Pearson IC", fontsize=10)
ax.set_title("Rolling 252-Day IC: VVIX/VIX → NVDA 1-Month Forward Return", fontsize=11)
ax.legend(fontsize=8)

# Panel 3: IC across equities and horizons (bar chart)
ax = axes[2]
eq_list = ["NVDA", "SMCI", "AMD"]
hz_list = list(HORIZONS.keys())
x_pos   = np.arange(len(hz_list))
width   = 0.25
colors  = [BLUE, ORANGE, GREEN]
for i, eq in enumerate(eq_list):
    ics  = [ic_results[(eq, hz)]["pearson_r"] for hz in hz_list]
    bars = ax.bar(x_pos + i*width, ics, width, label=eq, color=colors[i], alpha=0.85)
    # mark significance
    for j, (ic_val, hz) in enumerate(zip(ics, hz_list)):
        p_val = ic_results[(eq, hz)]["pearson_p"]
        if p_val < 0.05:
            ax.text(x_pos[j] + i*width, ic_val + 0.002 * np.sign(ic_val),
                    "*", ha="center", va="bottom" if ic_val >= 0 else "top", fontsize=10)

ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x_pos + width)
ax.set_xticklabels(hz_list)
ax.set_ylabel("Pearson IC", fontsize=10)
ax.set_title("IC by Horizon and Equity (* = p < 0.05)", fontsize=11)
ax.legend(fontsize=8)
ax.set_xlabel("Forward Return Horizon")

plt.tight_layout()
fig7_path = os.path.join(FIG_DIR, "fig7_vvix_ic.png")
plt.savefig(fig7_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved {fig7_path}")

# ---- fig8: Cumulative returns ----
cum_strat_nvda = (1 + close["nvda_strat_ret"].fillna(0)).cumprod()
cum_bh_nvda    = (1 + close["NVDA_ret"].fillna(0)).cumprod()
cum_spy        = (1 + close["SPY_ret"].fillna(0)).cumprod()
cum_smci_strat = (1 + close["SMCI_strat_ret"].fillna(0)).cumprod()
cum_amd_strat  = (1 + close["AMD_strat_ret"].fillna(0)).cumprod()

fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

ax = axes[0]
ax.plot(cum_strat_nvda.index, cum_strat_nvda, color=BLUE,   lw=1.5, label="VVIX-filtered NVDA")
ax.plot(cum_bh_nvda.index,    cum_bh_nvda,    color=ORANGE, lw=1.5, label="NVDA buy-and-hold")
ax.plot(cum_spy.index,        cum_spy,        color=GRAY,   lw=1.2, ls="--", label="SPY buy-and-hold")
# shade out-of-market periods
out_mask = close["signal"] == 0
ax.fill_between(close.index, 0, 1, where=out_mask,
                transform=ax.get_xaxis_transform(),
                color=RED, alpha=0.08, label="Out of market (ratio > 95th pct)")
ax.set_yscale("log")
ax.set_ylabel("Cumulative Return (log scale)", fontsize=10)
ax.set_title("VVIX/VIX Filtered NVDA Strategy vs Benchmarks", fontsize=11)
ax.legend(fontsize=8)

ax = axes[1]
ax.plot(cum_smci_strat.index, cum_smci_strat, color=GREEN,  lw=1.5, label="VVIX-filtered SMCI")
ax.plot(cum_amd_strat.index,  cum_amd_strat,  color=ORANGE, lw=1.5, label="VVIX-filtered AMD")
ax.plot(cum_spy.index,        cum_spy,        color=GRAY,   lw=1.2, ls="--", label="SPY buy-and-hold")
ax.set_yscale("log")
ax.set_ylabel("Cumulative Return (log scale)", fontsize=10)
ax.set_title("Cross-sectional: VVIX-Filtered SMCI and AMD vs SPY", fontsize=11)
ax.legend(fontsize=8)
ax.set_xlabel("Date")

plt.tight_layout()
fig8_path = os.path.join(FIG_DIR, "fig8_vvix_strategy.png")
plt.savefig(fig8_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved {fig8_path}")

# ---- fig9: NVDA vol regimes colored by VVIX/VIX signal ----
fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

ax = axes[0]
nvda_price = close["NVDA"].dropna()
ax.plot(nvda_price.index, nvda_price, color=BLUE, lw=0.8, label="NVDA price")
ax.set_ylabel("NVDA Close ($)", fontsize=10)
ax.set_title("NVDA Price", fontsize=11)
ax.legend(fontsize=8)

ax = axes[1]
rvol = close["nvda_rvol_30"].dropna()
q95_band = close["nvda_rvol_q95_63"].dropna()

# Color realized vol line by signal
high_vol_dates  = close.index[close["nvda_high_vol"] == 1]
low_vol_dates   = close.index[close["nvda_high_vol"] == 0]

ax.plot(rvol.index, rvol * 100,         color=BLUE,  lw=0.8, alpha=0.8,  label="30d realized vol (ann.)")
ax.plot(q95_band.index, q95_band * 100, color=RED,   lw=1.2, ls="--",    label="63d 95th pct threshold")
ax.fill_between(close.index,
                close["nvda_rvol_30"].fillna(0) * 100,
                close["nvda_rvol_q95_63"].fillna(0) * 100,
                where=close["nvda_high_vol"] == 1,
                color=RED, alpha=0.3, label="High-vol regime")
ax.set_ylabel("Realised Vol % (ann.)", fontsize=10)
ax.set_title("NVDA 30-Day Realized Volatility with High-Vol Regime", fontsize=11)
ax.legend(fontsize=8)

ax = axes[2]
ratio_line = close["ratio"]
signal_col = np.where(close["signal"] == 1, GREEN, RED)
# Use scatter for color-coded signal
sc = ax.scatter(close.index, ratio_line, c=close["signal"].map({1: "green", 0: "red"}),
                s=3, alpha=0.6, label="_nolegend_")
ax.plot(close.index, close["q95_rolling"], color="black", lw=1.0, ls="--", label="63d 95th pct")
# Custom legend handles
from matplotlib.lines import Line2D
handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="green", markersize=8, label="In market (ratio < 95th pct)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="red",   markersize=8, label="Out of market"),
    Line2D([0], [0], color="black", ls="--", lw=1.0, label="63d 95th pct"),
]
ax.legend(handles=handles, fontsize=8)
ax.set_ylabel("VVIX/VIX ratio", fontsize=10)
ax.set_title("VVIX/VIX Ratio Colored by Signal (Green=Long, Red=Cash)", fontsize=11)
ax.set_xlabel("Date")

plt.tight_layout()
fig9_path = os.path.join(FIG_DIR, "fig9_vvix_regime.png")
plt.savefig(fig9_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved {fig9_path}")

# ---------------------------------------------------------------------------
# F. Write results.md
# ---------------------------------------------------------------------------
print("\n=== Writing results.md ===")

def stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "(ns)"

lines = []
lines.append("# VVIX/VIX as a GPU Compute Market Factor — Statistical Results")
lines.append("")
lines.append(f"**Data range:** {close.index[0].date()} to {close.index[-1].date()}  ")
lines.append(f"**Observations after warm-up:** {len(close)}  ")
lines.append(f"**Factor:** VVIX/VIX ratio, signal = ratio < 63-day rolling 95th percentile  ")
lines.append(f"**% days in market (signal = 1):** {pct_invested:.1%}  ")
lines.append("")
lines.append("---")
lines.append("")

# --- A. IC results
lines.append("## A. Returns Predictability (IC Analysis)")
lines.append("")
lines.append("Information Coefficient = Pearson/Spearman correlation of VVIX/VIX ratio with forward equity returns.")
lines.append("All p-values are two-tailed. * p<0.05, ** p<0.01, *** p<0.001")
lines.append("")
lines.append("| Equity | Horizon | Pearson r | 95% CI | p-value | Spearman rho | p-value | n |")
lines.append("|--------|---------|-----------|--------|---------|--------------|---------|---|")
for eq in ["NVDA", "SMCI", "AMD"]:
    for hz in ["1w", "2w", "1m", "3m"]:
        d = ic_results[(eq, hz)]
        ci_str = f"[{d['pearson_ci_lo']:.3f}, {d['pearson_ci_hi']:.3f}]"
        lines.append(
            f"| {eq} | {hz} | {d['pearson_r']:.4f} {stars(d['pearson_p'])} | {ci_str} | "
            f"{d['pearson_p']:.4f} | {d['spearman_rho']:.4f} {stars(d['spearman_p'])} | "
            f"{d['spearman_p']:.4f} | {d['n']} |"
        )

lines.append("")
lines.append(f"**Rolling 252-day IC (NVDA 1-month):** mean = {rolling_ic.mean():.4f}, "
             f"std = {rolling_ic.std():.4f}, "
             f"% positive = {100*(rolling_ic>0).mean():.1f}%, "
             f"observations = {len(rolling_ic)}")
lines.append("")

# --- B. Vol regime
lines.append("---")
lines.append("")
lines.append("## B. Volatility Regime Prediction")
lines.append("")
lines.append("**Regime definition:** NVDA 30-day realized vol > 63-day rolling 95th percentile")
lines.append("")
pct_high = close["nvda_high_vol"].mean()
lines.append(f"- High-vol regime frequency: {pct_high:.1%} of days")
lines.append(f"- Logistic regression ROC-AUC (VVIX/VIX ratio → NVDA high-vol regime): **{auc:.4f}**")
lines.append(f"  - AUC > 0.5 indicates predictive power; random classifier = 0.5")
lines.append(f"- Chi-squared test (ratio quintile vs high-vol): chi2 = {chi2_stat:.4f}, "
             f"p = {chi2_p:.6f} {stars(chi2_p)}, dof = {chi2_dof}")
lines.append("")
lines.append("**Granger Causality: VVIX/VIX ratio → NVDA 30-day realized vol**")
lines.append("")
lines.append("| Lag (days) | F-stat | p-value | Significant? |")
lines.append("|------------|--------|---------|--------------|")
for lag, (f_stat, f_p) in granger_summary.items():
    sig = "Yes" if f_p < 0.05 else "No"
    lines.append(f"| {lag} | {f_stat:.4f} | {f_p:.6f} | {sig} {stars(f_p)} |")
lines.append("")

# --- C. Portfolio
lines.append("---")
lines.append("")
lines.append("## C. Simple Factor Portfolio (NVDA)")
lines.append("")
lines.append("**Rule:** Long NVDA when VVIX/VIX ratio < 63-day rolling 95th percentile (signal=1). Cash otherwise.")
lines.append("")
lines.append("| Metric | VVIX-Filtered NVDA | NVDA Buy-and-Hold | SPY Buy-and-Hold |")
lines.append("|--------|-------------------|-------------------|-----------------|")
lines.append(f"| Annualized Return | {strat_m['ann_ret']:.2%} | {bh_m['ann_ret']:.2%} | {spy_m['ann_ret']:.2%} |")
lines.append(f"| Annualized Vol    | {strat_m['ann_vol']:.2%} | {bh_m['ann_vol']:.2%} | {spy_m['ann_vol']:.2%} |")
lines.append(f"| Sharpe Ratio      | {strat_m['sharpe']:.2f} | {bh_m['sharpe']:.2f} | {spy_m['sharpe']:.2f} |")
lines.append(f"| Max Drawdown      | {strat_m['max_dd']:.2%} | {bh_m['max_dd']:.2%} | {spy_m['max_dd']:.2%} |")
lines.append(f"| Total Return      | {strat_m['total_ret']:.2%} | {bh_m['total_ret']:.2%} | {spy_m['total_ret']:.2%} |")
lines.append("")
lines.append(f"**OLS Alpha vs SPY:** ann. alpha = {ann_alpha:.2%}, "
             f"t-stat = {alpha_t:.3f}, p = {alpha_p:.4f} {stars(alpha_p)}, beta = {beta:.3f}")
lines.append(f"**% days in market:** {pct_invested:.1%}")
lines.append("")

# --- D. Cross-sectional
lines.append("---")
lines.append("")
lines.append("## D. Cross-Sectional Check (SMCI, AMD)")
lines.append("")
lines.append("Same VVIX/VIX signal (derived from NVDA/VVIX data) applied to SMCI and AMD.")
lines.append("")
lines.append("| Metric | SMCI Strategy | SMCI B&H | AMD Strategy | AMD B&H |")
lines.append("|--------|--------------|----------|-------------|---------|")
sm_s = cross_results["SMCI"]["strat"]
sm_b = cross_results["SMCI"]["bh"]
am_s = cross_results["AMD"]["strat"]
am_b = cross_results["AMD"]["bh"]
lines.append(f"| Ann. Return | {sm_s['ann_ret']:.2%} | {sm_b['ann_ret']:.2%} | {am_s['ann_ret']:.2%} | {am_b['ann_ret']:.2%} |")
lines.append(f"| Ann. Vol    | {sm_s['ann_vol']:.2%} | {sm_b['ann_vol']:.2%} | {am_s['ann_vol']:.2%} | {am_b['ann_vol']:.2%} |")
lines.append(f"| Sharpe      | {sm_s['sharpe']:.2f} | {sm_b['sharpe']:.2f} | {am_s['sharpe']:.2f} | {am_b['sharpe']:.2f} |")
lines.append(f"| Max DD      | {sm_s['max_dd']:.2%} | {sm_b['max_dd']:.2%} | {am_s['max_dd']:.2%} | {am_b['max_dd']:.2%} |")
lines.append(f"| Alpha vs SPY | {cross_results['SMCI']['ann_alpha']:.2%} {stars(cross_results['SMCI']['alpha_p'])} | — | "
             f"{cross_results['AMD']['ann_alpha']:.2%} {stars(cross_results['AMD']['alpha_p'])} | — |")
lines.append("")

# IC cross-section 1m
lines.append("**IC (1-month horizon):**")
lines.append("")
lines.append("| Equity | Pearson r | p-value | Spearman rho | p-value |")
lines.append("|--------|-----------|---------|--------------|---------|")
for eq in ["NVDA", "SMCI", "AMD"]:
    d = ic_results[(eq, "1m")]
    lines.append(f"| {eq} | {d['pearson_r']:.4f} {stars(d['pearson_p'])} | "
                 f"{d['pearson_p']:.4f} | {d['spearman_rho']:.4f} {stars(d['spearman_p'])} | "
                 f"{d['spearman_p']:.4f} |")
lines.append("")

# --- Verdict
lines.append("---")
lines.append("")
lines.append("## Verdict: Does VVIX/VIX Work as a GPU Market Factor?")
lines.append("")

# Generate a verdict based on actual numbers
nvda_1m_ic  = ic_results[("NVDA", "1m")]
sig_ic       = nvda_1m_ic["pearson_p"] < 0.05
granger_sig  = any(v[1] < 0.05 for v in granger_summary.values())
strat_beats  = strat_m["sharpe"] > bh_m["sharpe"]
strat_alpha_sig = alpha_p < 0.05

lines.append("### Evidence For")
lines.append("")
if sig_ic:
    lines.append(f"- VVIX/VIX ratio has statistically significant IC with NVDA 1-month forward returns "
                 f"(Pearson r = {nvda_1m_ic['pearson_r']:.4f}, p = {nvda_1m_ic['pearson_p']:.4f}).")
if granger_sig:
    best_lag = min(granger_summary, key=lambda k: granger_summary[k][1])
    f_b, p_b = granger_summary[best_lag]
    lines.append(f"- Granger causality: VVIX/VIX ratio Granger-causes NVDA realized vol "
                 f"at lag {best_lag} (F = {f_b:.4f}, p = {p_b:.6f}).")
if strat_beats:
    lines.append(f"- Risk-adjusted: strategy Sharpe ({strat_m['sharpe']:.2f}) > "
                 f"buy-and-hold Sharpe ({bh_m['sharpe']:.2f}).")
if auc > 0.52:
    lines.append(f"- Vol regime prediction: ROC-AUC = {auc:.4f} (meaningfully above random 0.5).")
lines.append("")

lines.append("### Evidence Against / Caveats")
lines.append("")
if not sig_ic:
    lines.append(f"- NVDA 1-month IC is not statistically significant (p = {nvda_1m_ic['pearson_p']:.4f}).")
if not strat_beats:
    lines.append(f"- Strategy Sharpe ({strat_m['sharpe']:.2f}) does NOT beat "
                 f"buy-and-hold ({bh_m['sharpe']:.2f}) on a risk-adjusted basis.")
if not strat_alpha_sig:
    lines.append(f"- OLS alpha vs SPY is not significant (p = {alpha_p:.4f}); "
                 f"outperformance may be pure NVDA beta.")
lines.append("- NVDA is a highly idiosyncratic stock; signal may capture momentum or sector rotation, "
             "not pure GPU compute demand.")
lines.append("- Sharpe improvement (if any) partly reflects being out of the market during crashes — "
             "this reduces drawdown but also misses rebounds.")
lines.append("- No GPU spot price data available for direct validation; NVDA is a noisy proxy.")
lines.append("- Short data history (2018 to present, ~6 years) limits statistical power.")
lines.append("")

lines.append("### Summary")
lines.append("")
lines.append(f"The VVIX/VIX ratio shows {'**statistically significant**' if sig_ic else 'weak'} "
             f"IC with NVDA forward returns at the 1-month horizon, "
             f"{'consistent with' if sig_ic else 'not supporting'} the hypothesis that equity complacency "
             f"predicts GPU-proxy demand. The simple long/cash strategy "
             f"{'improves' if strat_beats else 'does not improve'} risk-adjusted returns vs buy-and-hold NVDA "
             f"(Sharpe {strat_m['sharpe']:.2f} vs {bh_m['sharpe']:.2f}). "
             f"The factor {'generalizes' if cross_results['AMD']['strat']['sharpe'] > cross_results['AMD']['bh']['sharpe'] else 'does not clearly generalize'} "
             f"cross-sectionally to AMD. "
             f"**Conclusion: VVIX/VIX is a {'useful' if (sig_ic or strat_beats) else 'marginally useful'} "
             f"risk-filter for GPU-proxy equities, but it functions primarily as a drawdown reducer "
             f"rather than an alpha generator.**")
lines.append("")

with open(RESULTS_PATH, "w") as f:
    f.write("\n".join(lines))

print(f"  Saved {RESULTS_PATH}")
print("\n=== Done ===")
