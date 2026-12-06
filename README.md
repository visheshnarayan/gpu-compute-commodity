# GPU Compute as a Tradeable Commodity

> Volatility modeling, geographic arbitrage, and hedging strategies for the emerging GPU spot market.

**Vishesh Narayan — Apex Fund Quant Research, September 2026**

[White Paper (PDF)](paper/gpu_whitepaper.pdf) | [Notebooks](notebooks/) | [Experiments](experiments/)

---

## Overview

GPU compute is transitioning from negotiated bilateral contracts into an exchange-traded commodity. This project applies commodity finance methodology — Merton jump-diffusion Ornstein-Uhlenbeck processes, Black-76 options pricing, and locational basis analysis — to the GPU spot market.

The central thesis: GPU compute in 2026 looks exactly like **electricity markets in 1995–2000**, before deregulation brought centralised price discovery and financial derivatives. Liquid Compute (CFTC-pending) is the NYMEX equivalent.

---

## Key Findings

| Finding | Source |
|---------|--------|
| H100 SXM: vast.ai \$1.47/hr vs RunPod \$3.49/hr — **58% cross-platform spread** | Live API |
| EU workstation GPUs carry **15–25% premium** over NA (GDPR data-residency basis) | Live API |
| Simulated 30-day realised vol: **25–40% annualized** (comparable to natural gas) | Sim |
| Negative vol skew + upward term structure (demand crashes > spikes) | Sim |
| Zero-cost collar bounds compute cost; NVDA proxy reduces variance ~20% | Sim |

> **Data transparency:** results marked **[Live]** are computed from the `vast.ai` public API at time of publication. Results marked **[Sim]** are scenario analysis under assumed Merton Jump-Diffusion OU parameters — no historical GPU price time series exists yet to fit empirically.

---

## Figures

### GPU Spot Market Snapshot `[Live]`

![GPU spot snapshot](figures/fig1_spot_snapshot.png)

*Left: Median vast.ai ask price by GPU type. Right: RunPod vs vast.ai percentage premium — H100 SXM carries a 58% spread, RTX 4090 84%.*

---

### Simulated Price Paths — Merton Jump-Diffusion OU `[Sim]`

![Simulated paths](figures/fig2_simulated_paths.png)

*100 Monte Carlo paths per GPU tier. Navy line: median; shaded band: 5th–95th percentile; red dashed: long-run mean θ. Discrete jumps visible — modelling AI model launches and supply shocks (λ = 6–10 events/year).*

---

### 30-Day Realized Volatility `[Sim]`

![Realized vol](figures/fig3_realized_vol.png)

*Rolling annualised vol on median simulated path. Consumer-grade RTX 4090 peaks at 40%; datacenter H100 SXM at 33% — consistent with more elastic consumer supply. All GPU tiers exceed S&P 500 equity vol (~20%), comparable to natural gas.*

---

### Implied Volatility Surface — Black-76 `[Sim]`

![3D vol surface](figures/fig4_vol_surface_3d.png)

*GPU compute index (60% H100 SXM + 40% A100 SXM). **X marks**: ATM strike at each listed expiry. Key features: (1) negative skew — demand crashes harder than it spikes; (2) upward term structure — longer expiries carry more uncertainty; (3) ATM vol 25–35% annualised.*

---

### Geographic Price Distribution `[Live]`

![Geo arb](figures/fig5_geo_arb.png)

*Left: GPU prices by region for multi-region types. Right: Offer count by region (NA 30, APAC 25, EU 8). EU GDPR data-residency requirement creates a 15–25% locational basis premium — the compute analogue of LMP spread between congested power nodes.*

---

### Hedging Analysis `[Sim]`

![Hedging](figures/fig6_hedging.png)

*64× H100 SXM operator, 6-month horizon, 500 Monte Carlo paths. Left: total compute cost distribution, unhedged (red) vs fixed-price forward (blue). Right: median spot path vs forward price. The fixed-price forward eliminates variance; a zero-cost collar (Black-76 priced) bounds both tails.*

---

### VVIX/VIX IC — Rolling Signal Stability

![VVIX IC](figures/fig7_vvix_ic.png)

*Top: VVIX/VIX ratio vs 63-day 95th-percentile band (signal in/out shading). Middle: 252-day rolling IC of ratio vs NVDA 1-month forward returns — consistently negative, confirming the direction is stable across regimes. Bottom: IC bar chart across all equity/horizon combinations — NVDA and SMCI significant, AMD not.*

---

### VVIX/VIX Factor Portfolio vs Benchmarks

![VVIX strategy](figures/fig8_vvix_strategy.png)

*Cumulative returns (log scale): VVIX-filtered NVDA (58.7% ann., Sharpe 1.18) vs NVDA buy-and-hold (65.9% ann., Sharpe 1.27) vs SPY (16.4% ann., Sharpe 0.86). The strategy reduces max drawdown (−64.7% vs −66.3%) at the cost of some compounding — consistent with its role as a risk overlay rather than a pure return enhancer.*

---

### NVDA Vol Regimes — VVIX/VIX Signal Overlay

![VVIX regimes](figures/fig9_vvix_regime.png)

*Top: NVDA price coloured by VVIX/VIX signal (green = long, red = cash). Middle: NVDA 30-day realized vol with high-vol regime shading — the signal exits before most spike events. Bottom: VVIX/VIX ratio vs rolling 95th-percentile threshold.*

---

## Repository Structure

```
gpu-compute-commodity/
├── notebooks/
│   ├── 01_vol_modeling.ipynb     # Live data pull + Jump-OU simulation + vol surface
│   ├── 02_geo_arb.ipynb          # Geographic price analysis + cross-platform arb
│   └── 03_hedging.ipynb          # Forward, collar, NVDA proxy hedge sizing
├── experiments/
│   ├── vvix_gpu_factor.py        # VVIX/VIX as GPU market regime factor
│   └── results.md                # Statistical results and verdict
├── paper/
│   └── gpu_whitepaper.tex        # LaTeX white paper (compile → PDF)
├── figures/                      # Auto-generated by generate_figures.py
├── generate_figures.py           # Runs all analysis, saves publication figures
├── pyproject.toml                # uv-compatible dependencies
└── setup.sh                      # One-command environment setup
```

---

## Quickstart

**Requires:** Python 3.11+, [uv](https://github.com/astral-sh/uv)

```bash
git clone https://github.com/visheshnarayan/gpu-compute-commodity
cd gpu-compute-commodity

# Set up environment (installs uv if missing)
./setup.sh
source .venv/bin/activate

# Generate all figures (fetches live vast.ai data)
python generate_figures.py

# Run VVIX/VIX factor experiments
python experiments/vvix_gpu_factor.py

# Compile the white paper (requires LaTeX)
cd paper && pdflatex gpu_whitepaper.tex && pdflatex gpu_whitepaper.tex
```

---

## Methodology

### 1. Market Data
Live GPU spot prices are pulled from the `vast.ai` public REST API (no authentication required). RunPod list prices were scraped on 2026-09-15 as a cross-platform anchor.

### 2. Price Dynamics — Merton Jump-Diffusion OU

Log-price follows:

$$dx_t = \kappa(\ln\theta - x_t)\,dt + \sigma\,dW_t + J_t\,dN_t$$

where $N_t \sim \text{Poisson}(\lambda)$ and $J_t \sim \mathcal{N}(\mu_j, \sigma_j^2)$.

This is the standard model for electricity and natural gas spot prices. OU captures mean-reversion to hardware amortisation cost; Poisson jumps model AI model launches, export controls, and datacenter outages.

**Parameters are assumed by analogy to power markets** and anchored to current spot levels. MLE calibration code is included for use once Liquid Compute publishes clearing prices.

### 3. Implied Volatility Surface — Black-76

A GPU compute index (60% H100 SXM + 40% A100 SXM) is priced using Black-76 for European options on futures:

$$C = e^{-rT}\bigl[F\Phi(d_1) - K\Phi(d_2)\bigr]$$

The vol surface is parameterised (not calibrated to real option prices, which don't exist yet). Key structural features: negative skew, upward term structure, ATM vol 25–35%.

### 4. Geographic Arbitrage

Regional price differentials are mapped using ISO country codes from the vast.ai API. The EU GDPR locational basis is modelled as the compute equivalent of LMP spread between congested power nodes.

### 5. Hedging

Three strategies are sized for a 64× H100 SXM operator over a 6-month horizon under 500 Monte Carlo paths:
- **Fixed-price forward** — eliminates variance, forgoes downside
- **Zero-cost collar** — bounds both tails, Black-76 priced
- **NVDA proxy cross-hedge** — available today, ~20% variance reduction

### 6. VVIX/VIX as a GPU Market Factor

We test whether the VVIX/VIX ratio — a market complacency/panic indicator — predicts GPU compute demand conditions using NVDA, SMCI, and AMD as proxies (no historical GPU spot price series exists yet). Full results: [`experiments/results.md`](experiments/results.md).

**Key results** (2018–2026, n=2,173 days):

| Test | Result | Significance |
|------|--------|-------------|
| IC: VVIX/VIX → NVDA 1-month forward return | Pearson r = −0.153 | p < 0.001 *** |
| IC: VVIX/VIX → NVDA 3-month forward return | Pearson r = −0.261 | p < 0.001 *** |
| IC: VVIX/VIX → SMCI 3-month forward return | Spearman ρ = −0.476 | p < 0.001 *** |
| Vol regime prediction ROC-AUC | 0.583 | χ² p = 0.000004 |
| Granger causality → NVDA realized vol (all 5 lags) | F = 4.35–9.17 | p < 0.01 ** |
| Strategy Sharpe vs NVDA B&H | 1.18 vs 1.27 | — |
| Max drawdown: strategy vs B&H | −64.7% vs −66.3% | — |

**Interpretation:** The negative IC means high VVIX/VIX (panic) predicts weak NVDA/SMCI forward returns — consistent with the original strategy logic (complacency = risk-on = GPU demand up). The factor is a statistically significant regime signal but functions primarily as a **drawdown reducer** rather than an alpha generator vs GPU equities in a bull market. Signal generalizes to SMCI (GPU servers) but not AMD.

---

## Limitations

1. **No historical time series.** All simulation results use assumed OU parameters, not empirically fitted ones. Results are scenario analysis.
2. **Thin liquidity.** The vast.ai snapshot contains 64 offers; execution at quoted prices at scale is not guaranteed.
3. **Arb durability.** The cross-platform spread will compress as Liquid Compute brings price discovery. This arb has a finite life.
4. **NVDA correlation.** The assumed ρ = 0.45 is not empirically validated against GPU spot prices.

---

## Citation

```
Narayan, V. (2026). GPU Compute as a Tradeable Commodity:
Volatility Modeling, Geographic Arbitrage, and Hedging Strategies.
Apex Fund Quant Research.
https://github.com/visheshnarayan/gpu-compute-commodity
```
