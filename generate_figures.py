"""
generate_figures.py

Runs all analysis and saves figures to figures/ for the white paper.
Live vast.ai data is fetched at runtime; simulation outputs are
deterministic (seed=42) so figures are reproducible.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import requests
from scipy import stats
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
import os

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)

STYLE = {
    "figure.figsize": (12, 5),
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
}
plt.rcParams.update(STYLE)

RUNPOD_PRICES = {
    "H200": 4.59, "H100 NVL": 3.19, "H100 SXM": 3.49,
    "A100 SXM": 1.59, "L40S": 1.09, "RTX 4090": 0.74, "RTX 3090": 0.50,
}

# ── 1. Live data ──────────────────────────────────────────────────────────────

def fetch_vastai_offers():
    url = "https://console.vast.ai/api/v0/bundles/?q={}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    offers = resp.json().get("offers", [])
    records = []
    for o in offers:
        if not o.get("dph_base") or not o.get("gpu_name"):
            continue
        geo = o.get("geolocation", "Unknown, XX")
        country = geo.split(", ")[-1]
        apac = {"JP","KR","CN","SG","AU","VN","IN"}
        eu   = {"SE","CH","PL","BE","FR","DE","NL","GB","CZ","NO","FI"}
        na   = {"US","CA"}
        region = "APAC" if country in apac else "EU" if country in eu else "NA" if country in na else "Other"
        records.append({
            "gpu": o["gpu_name"],
            "price_per_gpu": o["dph_base"] / max(o.get("num_gpus", 1), 1),
            "country_code": country,
            "region": region,
            "reliability": o.get("reliability2", 0),
        })
    return pd.DataFrame(records)

print("Fetching live vast.ai data...")
try:
    df_live = fetch_vastai_offers()
    print(f"  {len(df_live)} offers, {df_live['gpu'].nunique()} GPU types")
    live_ok = True
except Exception as e:
    print(f"  Warning: could not fetch live data ({e}). Figures will use cached parameters.")
    live_ok = False

# ── 2. Figure 1: Spot price snapshot ─────────────────────────────────────────

if live_ok:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    top12 = df_live.groupby("gpu")["price_per_gpu"].median().sort_values(ascending=False).head(12)
    axes[0].barh(top12.index, top12.values, color="steelblue", alpha=0.85)
    axes[0].set_xlabel("Median Price ($/hr per GPU)")
    axes[0].set_title("vast.ai Live Spot Prices by GPU")
    axes[0].invert_yaxis()

    vastai_med = df_live.groupby("gpu")["price_per_gpu"].median()
    combined = pd.DataFrame({"vastai": vastai_med, "runpod": pd.Series(RUNPOD_PRICES)}).dropna()
    combined["spread_pct"] = (combined["runpod"] - combined["vastai"]) / combined["runpod"] * 100
    combined_sorted = combined.sort_values("spread_pct")
    colors = ["green" if x >= 0 else "red" for x in combined_sorted["spread_pct"]]
    axes[1].barh(combined_sorted.index, combined_sorted["spread_pct"], color=colors, alpha=0.8)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("RunPod vs vast.ai Premium (%)")
    axes[1].set_title("Cross-Platform Price Spread")
    axes[1].invert_yaxis()

    plt.suptitle("GPU Spot Market Snapshot (vast.ai, live)", fontsize=12)
    plt.tight_layout()
    plt.savefig("figures/fig1_spot_snapshot.pdf", bbox_inches="tight")
    plt.savefig("figures/fig1_spot_snapshot.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig1_spot_snapshot")

# ── 3. Simulation helpers ─────────────────────────────────────────────────────

np.random.seed(42)

GPU_PARAMS = {
    "H100 SXM": dict(S0=3.49, kappa=3.0, theta=3.5,  sigma=0.45, lambda_j=8,  mu_j=0.25, sigma_j=0.20),
    "A100 SXM": dict(S0=1.59, kappa=2.5, theta=1.8,  sigma=0.50, lambda_j=6,  mu_j=0.20, sigma_j=0.18),
    "RTX 4090": dict(S0=0.74, kappa=4.0, theta=0.80, sigma=0.60, lambda_j=10, mu_j=0.15, sigma_j=0.25),
    "L40S":     dict(S0=1.09, kappa=3.5, theta=1.20, sigma=0.55, lambda_j=7,  mu_j=0.18, sigma_j=0.22),
}

def simulate_jump_ou(S0, kappa, theta, sigma, lambda_j, mu_j, sigma_j, T=1.0, dt=1/365, n_paths=100):
    n_steps = int(T / dt)
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = np.log(S0)
    for t in range(n_steps):
        x = paths[:, t]
        drift = kappa * (np.log(theta) - x) * dt
        diffusion = sigma * np.sqrt(dt) * np.random.randn(n_paths)
        n_jumps = np.random.poisson(lambda_j * dt, n_paths)
        jump_sizes = np.where(n_jumps > 0,
                              mu_j * n_jumps + sigma_j * np.sqrt(n_jumps) * np.random.randn(n_paths), 0)
        paths[:, t+1] = x + drift + diffusion + jump_sizes
    return np.exp(paths)

T, dt = 1.0, 1/365
n_steps = int(T / dt)
dates = pd.date_range(start="2025-09-15", periods=n_steps + 1, freq="D")

print("Simulating price paths...")
simulated = {gpu: simulate_jump_ou(**params) for gpu, params in GPU_PARAMS.items()}

# ── 4. Figure 2: Simulated price paths ───────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes = axes.flatten()
colors_gpu = ["steelblue", "darkorange", "green", "purple"]

for ax, (gpu, paths), color in zip(axes, simulated.items(), colors_gpu):
    for i in range(0, 100, 5):
        ax.plot(dates, paths[i], alpha=0.12, color=color, linewidth=0.6)
    median_path = np.median(paths, axis=0)
    ax.plot(dates, median_path, color="black", linewidth=2, label="Median")
    p5  = np.percentile(paths, 5,  axis=0)
    p95 = np.percentile(paths, 95, axis=0)
    ax.fill_between(dates, p5, p95, alpha=0.2, color=color, label="5th–95th %ile")
    ax.axhline(GPU_PARAMS[gpu]["theta"], color="red", linestyle="--", linewidth=1.2,
               label=f"$\\theta$ = {DOLLAR}{GPU_PARAMS[gpu]['theta']:.2f}")
    ax.set_title(f"{gpu}", fontsize=11)
    ax.set_ylabel("$/hr per GPU")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.legend(fontsize=8)

plt.suptitle("GPU Spot Price Simulations — Merton Jump-Diffusion OU (100 paths)", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig2_simulated_paths.pdf", bbox_inches="tight")
plt.savefig("figures/fig2_simulated_paths.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved fig2_simulated_paths")

# ── 5. Figure 3: Realized volatility ─────────────────────────────────────────

def realized_vol(prices, window=30):
    log_ret = np.log(pd.Series(prices) / pd.Series(prices).shift(1)).dropna()
    return log_ret.rolling(window).std() * np.sqrt(365)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
vol_summary = {}
gpu_colors = {"H100 SXM": "steelblue", "A100 SXM": "darkorange", "RTX 4090": "green", "L40S": "purple"}

for gpu, paths in simulated.items():
    median = pd.Series(np.median(paths, axis=0), index=dates)
    rv = realized_vol(median)
    vol_summary[gpu] = {"mean": rv.mean(), "max": rv.max(), "min": rv.min()}
    axes[0].plot(median.index[30:], rv.dropna(), label=gpu, color=gpu_colors[gpu], linewidth=1.5)

axes[0].set_title("30-Day Rolling Realized Volatility (Annualized)")
axes[0].set_ylabel("Annualized Vol")
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
axes[0].legend()

vol_df = pd.DataFrame(vol_summary).T
x = np.arange(len(vol_df))
w = 0.25
axes[1].bar(x - w, vol_df["min"],  w, label="Min",  alpha=0.75, color="green")
axes[1].bar(x,     vol_df["mean"], w, label="Mean", alpha=0.85, color="steelblue")
axes[1].bar(x + w, vol_df["max"],  w, label="Max",  alpha=0.75, color="red")
axes[1].set_xticks(x)
axes[1].set_xticklabels(vol_df.index, rotation=15, ha="right")
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
axes[1].set_title("30-Day Realized Vol Range by GPU")
axes[1].legend()

plt.tight_layout()
plt.savefig("figures/fig3_realized_vol.pdf", bbox_inches="tight")
plt.savefig("figures/fig3_realized_vol.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved fig3_realized_vol")

# ── 6. Figure 4: Vol surface ──────────────────────────────────────────────────

h100_med = np.median(simulated["H100 SXM"], axis=0)
a100_med = np.median(simulated["A100 SXM"], axis=0)
gpu_index = 0.6 * h100_med + 0.4 * a100_med
S0_idx = gpu_index[0]
r = 0.05

idx_log_ret = np.diff(np.log(gpu_index))
realized_vol_idx = np.std(idx_log_ret) * np.sqrt(365)

def black76_call(F, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return max(F - K, 0)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return np.exp(-r * T) * (F * norm.cdf(d1) - K * norm.cdf(d2))

moneyness = np.array([0.70, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.30])
expiries  = np.array([1, 2, 3, 6, 9, 12])
surface   = []

for T_m in expiries:
    T_yr = T_m / 12
    F = S0_idx * np.exp(r * T_yr)
    for m in moneyness:
        K = F * m
        atm_vol = realized_vol_idx * (1 + 0.05 * np.sqrt(T_yr))
        skew  = -0.15 * (m - 1)
        smile =  0.10 * (m - 1)**2
        iv = max(atm_vol + skew + smile, 0.10)
        surface.append({"T_months": T_m, "moneyness": m, "impl_vol": iv})

surf_df = pd.DataFrame(surface)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for T_m in expiries:
    sub = surf_df[surf_df["T_months"] == T_m]
    axes[0].plot(sub["moneyness"], sub["impl_vol"], label=f"{T_m}M", marker="o", markersize=4)
axes[0].axhline(realized_vol_idx, color="black", linestyle="--", linewidth=1,
                label=f"Realized: {realized_vol_idx:.1%}")
axes[0].set_xlabel("Moneyness (K/F)")
axes[0].set_ylabel("Implied Volatility")
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
axes[0].set_title("GPU Index Vol Smile by Expiry")
axes[0].legend(title="Expiry")

atm = surf_df[surf_df["moneyness"] == 1.00].set_index("T_months")["impl_vol"]
axes[1].plot(atm.index, atm.values, marker="s", color="steelblue", linewidth=2)
axes[1].axhline(realized_vol_idx, color="red", linestyle="--",
                label=f"Realized: {realized_vol_idx:.1%}")
axes[1].set_xlabel("Expiry (months)")
axes[1].set_ylabel("ATM Implied Volatility")
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
axes[1].set_title("GPU Index ATM Vol Term Structure")
axes[1].legend()

plt.suptitle(f"GPU Index Vol Surface  |  Index: {DOLLAR}{S0_idx:.2f}/hr  |  Realized Vol: {realized_vol_idx:.1%}", fontsize=11)
plt.tight_layout()
plt.savefig("figures/fig4_vol_surface.pdf", bbox_inches="tight")
plt.savefig("figures/fig4_vol_surface.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved fig4_vol_surface")

# ── 7. Figure 5: Geographic arb ───────────────────────────────────────────────

if live_ok:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    region_med = df_live.groupby(["gpu","region"])["price_per_gpu"].median().unstack()
    multi_region = region_med.dropna(thresh=2)

    if not multi_region.empty:
        for gpu_name, row in multi_region.iterrows():
            vals = row.dropna()
            axes[0].plot(vals.index, vals.values, marker="o", linewidth=1.5, label=gpu_name)
        axes[0].set_title("GPU Prices by Region (GPUs in 2+ regions)")
        axes[0].set_ylabel("$/hr per GPU")
        axes[0].legend(fontsize=8)
    else:
        axes[0].text(0.5, 0.5, "Insufficient multi-region data\nin current snapshot",
                     ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title("GPU Prices by Region")

    region_counts = df_live["region"].value_counts()
    axes[1].bar(region_counts.index, region_counts.values, color=["steelblue","darkorange","green","gray"])
    axes[1].set_title("Offer Count by Region")
    axes[1].set_ylabel("Number of Offers")

    plt.suptitle("vast.ai Geographic Distribution (Live)", fontsize=12)
    plt.tight_layout()
    plt.savefig("figures/fig5_geo_arb.pdf", bbox_inches="tight")
    plt.savefig("figures/fig5_geo_arb.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig5_geo_arb")

# ── 8. Figure 6: Hedging strategies ──────────────────────────────────────────

np.random.seed(42)
N_PATHS   = 500
T_HEDGE   = 6 / 12
DT        = 1 / 365
N_STEPS   = int(T_HEDGE / DT)
S0_HEDGE  = 3.49
KAPPA_H   = 3.0
THETA_H   = 3.49
SIGMA_H   = 0.55
LAMBDA_H  = 8
MU_J_H    = 0.20
SJ_H      = 0.20
MONTHLY_H100 = 64
r_h = 0.05

paths_hedge = simulate_jump_ou(S0_HEDGE, KAPPA_H, THETA_H, SIGMA_H, LAMBDA_H, MU_J_H, SJ_H,
                                T=T_HEDGE, dt=DT, n_paths=N_PATHS)
dates_hedge = pd.date_range("2026-09-15", periods=N_STEPS + 1, freq="D")

# Monthly costs: 64 GPUs * 730 hr/month * spot
monthly_costs_unhedged = np.array([
    [paths_hedge[p, min(int(m * 30 / DT / 365), N_STEPS)] * MONTHLY_H100 * 730
     for m in range(1, 7)]
    for p in range(N_PATHS)
])
total_unhedged = monthly_costs_unhedged.sum(axis=1)

# Simple fixed-price hedge at current forward
F_fwd = S0_HEDGE * np.exp(r_h * T_HEDGE)
monthly_costs_fixed = np.full((N_PATHS, 6), MONTHLY_H100 * 730 * F_fwd)
total_fixed = monthly_costs_fixed.sum(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribution of total 6-month cost
axes[0].hist(total_unhedged / 1e3, bins=40, alpha=0.6, color="red",    label="Unhedged (spot)")
axes[0].hist(total_fixed   / 1e3, bins=40, alpha=0.6, color="steelblue", label="Fixed-price forward")
axes[0].axvline(np.mean(total_unhedged) / 1e3, color="darkred",  linestyle="--", linewidth=1.5)
axes[0].axvline(np.mean(total_fixed)    / 1e3, color="navy",     linestyle="--", linewidth=1.5)
axes[0].set_xlabel("Total 6-Month Compute Cost ($K)")
axes[0].set_ylabel("Path Count")
axes[0].set_title("Cost Distribution: Unhedged vs Fixed-Price Forward")
axes[0].legend()

# Median path of spot vs fixed
median_hedge = np.median(paths_hedge, axis=0)
axes[1].plot(dates_hedge, median_hedge, color="red",       linewidth=2, label="Median spot")
axes[1].fill_between(dates_hedge,
                     np.percentile(paths_hedge, 10, axis=0),
                     np.percentile(paths_hedge, 90, axis=0),
                     alpha=0.2, color="red", label="10th–90th %ile")
axes[1].axhline(F_fwd, color="steelblue", linestyle="--", linewidth=2,
                label=f"Forward: {DOLLAR}{F_fwd:.2f}/hr")
axes[1].set_ylabel("H100 SXM Price ($/hr)")
axes[1].set_title("Spot vs Forward Price Path")
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
axes[1].legend()

plt.suptitle("Hedging Analysis — 64× H100 SXM, 6-Month Horizon (500 Paths)", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig6_hedging.pdf", bbox_inches="tight")
plt.savefig("figures/fig6_hedging.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved fig6_hedging")

# ── 9. Figure 4b: 3D Vol Surface (replaces fig4 in paper) ────────────────────

from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

moneyness_3d = np.array([0.70, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.30])
expiries_3d  = np.array([1, 2, 3, 6, 9, 12])

M_grid, T_grid = np.meshgrid(moneyness_3d, expiries_3d)
IV_grid = np.zeros_like(M_grid, dtype=float)

for i, T_m in enumerate(expiries_3d):
    T_yr = T_m / 12
    atm_vol = realized_vol_idx * (1 + 0.05 * np.sqrt(T_yr))
    for j, m in enumerate(moneyness_3d):
        skew  = -0.15 * (m - 1)
        smile =  0.10 * (m - 1)**2
        IV_grid[i, j] = max(atm_vol + skew + smile, 0.10)

fig3d = plt.figure(figsize=(12, 7))
ax3d  = fig3d.add_subplot(111, projection="3d")

surf3d = ax3d.plot_surface(
    M_grid, T_grid, IV_grid * 100,
    cmap="RdYlGn_r", alpha=0.85, edgecolor="none",
)

# ATM X markers at each expiry
for i, T_m in enumerate(expiries_3d):
    j_atm = np.argmin(np.abs(moneyness_3d - 1.0))
    ax3d.scatter(
        moneyness_3d[j_atm], T_m, IV_grid[i, j_atm] * 100,
        marker="x", s=120, linewidths=2.5, color="black", zorder=5,
        label="ATM" if i == 0 else None,
    )

cbar = fig3d.colorbar(surf3d, ax=ax3d, shrink=0.5, aspect=12, pad=0.1)
cbar.set_label("Implied Volatility (%)", fontsize=10)

ax3d.set_xlabel("Moneyness (K/F)", labelpad=8)
ax3d.set_ylabel("Expiry (months)", labelpad=8)
ax3d.set_zlabel("Implied Vol (%)", labelpad=8)
ax3d.set_title(
    f"GPU Compute Index — Implied Volatility Surface\n"
    f"Black-76 | Index $\\approx$ \{DOLLAR}{S0_idx:.2f}/hr | Realized Vol {realized_vol_idx:.1%} [Sim]",
    fontsize=11, pad=14,
)
ax3d.view_init(elev=28, azim=-55)
ax3d.legend(["ATM strike"], loc="upper left", fontsize=9)

plt.tight_layout()
plt.savefig("figures/fig4_vol_surface_3d.pdf", bbox_inches="tight")
plt.savefig("figures/fig4_vol_surface_3d.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved fig4_vol_surface_3d")

print("\nAll figures saved to figures/")
print("Run: cd paper && pdflatex gpu_whitepaper.tex && pdflatex gpu_whitepaper.tex")
