"""
GARCH-X experiment: VVIX/VIX ratio as external variance regressor.

Two tests:
  A) GARCH-X (mean): arch_model with x=lagged_ratio in the mean equation.
     Tests whether ratio has incremental predictive power for returns
     beyond GARCH conditional variance.
  B) Variance auxiliary regression: OLS of GARCH(1,1) conditional variance
     on lagged ratio.  Tests whether ratio explains variance clustering
     beyond GARCH itself — the variance-equation GARCH-X hypothesis.
  C) Likelihood-ratio test comparing GARCH(1,1) vs GARCH-X(mean) log-likelihoods.

Output:
  figures/fig11_garch.png
  experiments/garch_results.md
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf
import statsmodels.api as sm
from scipy.stats import chi2
from arch import arch_model

# ── 1. Download data ───────────────────────────────────────────────────────────

print("Downloading data...")
tickers = ["NVDA", "SMCI", "AMD", "^VVIX", "^VIX"]
raw = yf.download(tickers, start="2018-01-01", auto_adjust=True, progress=False)["Close"]
raw.columns = ["AMD", "NVDA", "SMCI", "VIX", "VVIX"]
raw = raw.dropna()

raw["ratio"]   = raw["VVIX"] / raw["VIX"]
# Lag by 1 to avoid lookahead in variance forecasting
raw["ratio_L1"] = raw["ratio"].shift(1)

equities = ["NVDA", "SMCI", "AMD"]
results  = []

SCALE = 100  # arch works better on percentage returns

# ── 2. Per-equity models ───────────────────────────────────────────────────────

fit_store = {}  # store fitted models for plotting

for eq in equities:
    print(f"\n--- {eq} ---")
    series = raw[eq].dropna()
    ret    = np.log(series).diff().dropna()

    # Align with factor
    combined = pd.concat([ret, raw["ratio_L1"]], axis=1).dropna()
    combined.columns = ["ret", "ratio_L1"]

    y_pct   = combined["ret"] * SCALE
    x_ratio = combined["ratio_L1"].values.reshape(-1, 1)

    # ── A) Base GARCH(1,1) ──────────────────────────────────────────────
    am_base = arch_model(y_pct, vol="Garch", p=1, q=1, mean="Constant", dist="normal")
    res_base = am_base.fit(disp="off")

    ll_base = res_base.loglikelihood
    aic_base = res_base.aic
    bic_base = res_base.bic
    cond_vol_base = res_base.conditional_volatility  # annualised? No — same units as y_pct

    print(f"  GARCH(1,1):  LL={ll_base:.2f}  AIC={aic_base:.2f}  BIC={bic_base:.2f}")
    print(f"  Params: {dict(zip(res_base.params.index, res_base.params.round(4)))}")

    # ── B) GARCH-X: ratio in mean equation ─────────────────────────────
    am_x = arch_model(y_pct, x=x_ratio, vol="Garch", p=1, q=1, mean="ARX", dist="normal")
    res_x = am_x.fit(disp="off")

    ll_x    = res_x.loglikelihood
    aic_x   = res_x.aic
    bic_x   = res_x.bic

    # gamma is the x[0] coefficient in the mean equation
    param_names = list(res_x.params.index)
    gamma_key   = [k for k in param_names if "x" in k.lower() or "ratio" in k.lower()]
    if not gamma_key:
        # fall back — it's the last mean param before omega
        gamma_key = [param_names[1]]  # Constant + x coefficient
    gamma_key = gamma_key[0]

    gamma_val  = res_x.params[gamma_key]
    gamma_se   = res_x.std_err[gamma_key]
    gamma_t    = res_x.tvalues[gamma_key]
    gamma_p    = res_x.pvalues[gamma_key]

    print(f"  GARCH-X(1,1): LL={ll_x:.2f}  AIC={aic_x:.2f}  BIC={bic_x:.2f}")
    print(f"  gamma={gamma_val:.4f}  t={gamma_t:.2f}  p={gamma_p:.4f}")

    # ── C) Likelihood-ratio test ────────────────────────────────────────
    lr_stat = 2 * (ll_x - ll_base)
    lr_p    = chi2.sf(lr_stat, df=1)
    print(f"  LR test: LR={lr_stat:.4f}  p={lr_p:.4f}")

    # ── D) Auxiliary variance regression ───────────────────────────────
    # Regress GARCH(1,1) conditional variance on lagged ratio
    cond_var = cond_vol_base.values ** 2  # squared conditional vol
    idx      = cond_vol_base.index

    aux_df   = pd.DataFrame({"cond_var": cond_var}, index=idx).join(
                   combined["ratio_L1"], how="inner").dropna()

    X_aux  = sm.add_constant(aux_df["ratio_L1"])
    Y_aux  = aux_df["cond_var"]
    aux_res = sm.OLS(Y_aux, X_aux).fit(cov_type="HC3")

    aux_gamma   = aux_res.params["ratio_L1"]
    aux_t       = aux_res.tvalues["ratio_L1"]
    aux_p       = aux_res.pvalues["ratio_L1"]
    aux_r2      = aux_res.rsquared

    print(f"  Aux var reg: gamma={aux_gamma:.4f}  t={aux_t:.2f}  p={aux_p:.4f}  R²={aux_r2:.4f}")

    cond_vol_x = res_x.conditional_volatility

    fit_store[eq] = {
        "y_pct":     y_pct,
        "ratio_L1":  combined["ratio_L1"],
        "cond_vol_base": cond_vol_base,
        "cond_vol_x":    cond_vol_x,
        "gamma_val": gamma_val,
        "gamma_se":  gamma_se,
        "gamma_t":   gamma_t,
        "gamma_p":   gamma_p,
        "lr_stat":   lr_stat,
        "lr_p":      lr_p,
        "aux_gamma": aux_gamma,
        "aux_t":     aux_t,
        "aux_p":     aux_p,
        "aux_r2":    aux_r2,
        "ll_base":   ll_base,
        "ll_x":      ll_x,
        "aic_base":  aic_base,
        "aic_x":     aic_x,
        "bic_base":  bic_base,
        "bic_x":     bic_x,
    }

    def _sig(p):
        if p < 0.001: return "***"
        if p < 0.01:  return "**"
        if p < 0.05:  return "*"
        return "ns"

    results.append({
        "Equity":    eq,
        "γ (mean)":  round(gamma_val, 4),
        "t (mean)":  round(gamma_t, 2),
        "p (mean)":  round(gamma_p, 4),
        "Sig (mean)": _sig(gamma_p),
        "LR stat":   round(lr_stat, 3),
        "LR p":      round(lr_p, 4),
        "Sig (LR)":  _sig(lr_p),
        "γ (var)":   round(aux_gamma, 4),
        "t (var)":   round(aux_t, 2),
        "p (var)":   round(aux_p, 4),
        "Sig (var)": _sig(aux_p),
        "Var R²":    round(aux_r2, 4),
        "ΔAIC":      round(aic_x - aic_base, 2),
        "ΔBIC":      round(bic_x - bic_base, 2),
    })

# ── 3. Figure ──────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(3, 3, figsize=(16, 12))
fig.suptitle("GARCH-X: VVIX/VIX ratio as variance predictor (2018–2026)",
             fontsize=14, fontweight="bold", y=0.98)

colors = {"NVDA": "steelblue", "SMCI": "darkorange", "AMD": "seagreen"}

for col_idx, eq in enumerate(equities):
    d = fit_store[eq]
    c = colors[eq]

    # Row 0: Returns
    ax = axes[0, col_idx]
    ax.plot(d["y_pct"].index, d["y_pct"].values, color=c, alpha=0.5, linewidth=0.5)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_title(f"{eq} daily returns (%)", fontsize=10)
    ax.set_ylabel("Return (%)" if col_idx == 0 else "")

    # Row 1: Conditional vol comparison
    ax = axes[1, col_idx]
    ax.plot(d["cond_vol_base"].index, d["cond_vol_base"].values,
            color="gray", linewidth=0.8, label="GARCH(1,1)", alpha=0.7)
    ax.plot(d["cond_vol_x"].index, d["cond_vol_x"].values,
            color=c, linewidth=0.8, label="GARCH-X", alpha=0.9)
    ax.set_title(f"{eq} conditional vol", fontsize=10)
    ax.set_ylabel("σ_t (% units)" if col_idx == 0 else "")
    ax.legend(fontsize=7, loc="upper right")

    # Annotate LR result
    sig_lr = "***" if d["lr_p"] < 0.001 else ("**" if d["lr_p"] < 0.01 else
              ("*" if d["lr_p"] < 0.05 else "ns"))
    ax.annotate(f"LR={d['lr_stat']:.2f} ({sig_lr})", xy=(0.02, 0.92),
                xycoords="axes fraction", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

    # Row 2: Coefficient γ (mean-eq) and aux-var γ with CI
    ax = axes[2, col_idx]
    specs  = ["Mean eq\n(γ)", "Var aux\n(γ)"]
    vals   = [d["gamma_val"], d["aux_gamma"]]
    t_vals = [d["gamma_t"],   d["aux_t"]]
    ps     = [d["gamma_p"],   d["aux_p"]]
    # rough CI from t-stat (95%)
    ses    = [abs(d["gamma_val"] / d["gamma_t"]) if d["gamma_t"] != 0 else 0,
              abs(d["aux_gamma"] / d["aux_t"])   if d["aux_t"]   != 0 else 0]
    cis    = [1.96 * s for s in ses]

    bar_colors = [c if p < 0.05 else "lightgray" for p in ps]
    bars = ax.bar(specs, vals, color=bar_colors, edgecolor="black", linewidth=0.8)
    ax.errorbar(specs, vals, yerr=cis, fmt="none", color="black", capsize=4, linewidth=1.2)

    for i, (v, t, p) in enumerate(zip(vals, t_vals, ps)):
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        ax.annotate(f"t={t:.2f}\n({sig})", xy=(i, v + (0.0003 if v >= 0 else -0.0008)),
                    ha="center", fontsize=8)

    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_title(f"{eq} γ coefficients", fontsize=10)
    ax.set_ylabel("γ value" if col_idx == 0 else "")

plt.tight_layout(rect=[0, 0, 1, 0.97])
out_fig = "figures/fig11_garch.png"
plt.savefig(out_fig, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved {out_fig}")

# ── 4. Markdown results ────────────────────────────────────────────────────────

md_lines = [
    "# GARCH-X Results: VVIX/VIX Ratio as External Variance Predictor",
    "",
    "**Data:** 2018-01-01 to 2026-12-04  ",
    "**Factor:** VVIX/VIX ratio, lagged 1 day  ",
    "**Method A (mean-eq GARCH-X):** `arch_model(returns, x=ratio_L1, vol='Garch', p=1, q=1)` — ratio enters the conditional mean equation with GARCH(1,1) residuals.  ",
    "**Method B (auxiliary variance regression):** OLS of GARCH(1,1) conditional variance on lagged ratio (HC3 robust SEs).  ",
    "**LR test:** `2*(LL_X - LL_base)` ~ χ²(1).",
    "",
    "---",
    "",
    "## A. Mean-Equation GARCH-X",
    "",
    "| Equity | γ | t-stat | p-value | Sig | LR stat | LR p | Sig | ΔAIC | ΔBIC |",
    "|--------|---|--------|---------|-----|---------|------|-----|------|------|",
]
for r in results:
    md_lines.append(
        f"| {r['Equity']} | {r['γ (mean)']} | {r['t (mean)']} | {r['p (mean)']} | "
        f"{r['Sig (mean)']} | {r['LR stat']} | {r['LR p']} | {r['Sig (LR)']} | "
        f"{r['ΔAIC']} | {r['ΔBIC']} |"
    )

md_lines += [
    "",
    "---",
    "",
    "## B. Auxiliary Variance Regression",
    "",
    "OLS: `GARCH(1,1) conditional variance ~ α + γ·ratio_L1`",
    "",
    "| Equity | γ (var) | t-stat | p-value | Sig | R² |",
    "|--------|---------|--------|---------|-----|----|",
]
for r in results:
    md_lines.append(
        f"| {r['Equity']} | {r['γ (var)']} | {r['t (var)']} | {r['p (var)']} | "
        f"{r['Sig (var)']} | {r['Var R²']} |"
    )

md_lines += [
    "",
    "---",
    "",
    "## Interpretation",
    "",
    "**Method A (mean-eq GARCH-X):** Tests whether the VVIX/VIX ratio carries incremental predictive power for *returns* beyond the GARCH conditional variance filter. A significant γ means ratio helps predict the sign/magnitude of returns even after controlling for time-varying vol.",
    "",
    "**Method B (auxiliary variance):** Tests whether the VVIX/VIX ratio explains *conditional variance* beyond GARCH(1,1) itself. This is the variance-equation GARCH-X hypothesis — does equity fear (ratio↑) predict future GPU-proxy vol beyond return history? A significant γ here with positive sign confirms the Granger causality result in a vol-forecasting framework.",
    "",
    "**LR test:** Formal model comparison — GARCH-X improves fit over base GARCH only if LR p < 0.05.",
    "",
]

out_md = "experiments/garch_results.md"
with open(out_md, "w") as f:
    f.write("\n".join(md_lines) + "\n")
print(f"Saved {out_md}")

print("\nDone.")
