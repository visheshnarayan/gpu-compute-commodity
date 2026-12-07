# GPU Compute as a Tradeable Commodity

**Vishesh Narayan — Apex Fund Quant Research, September 2026**

[White Paper (PDF)](paper/gpu_whitepaper.pdf) · [Notebooks](notebooks/) · [Experiments](experiments/) · [Results](experiments/results.md)

---

## The Story

**Act I — The market is broken in an interesting way.**
The GPU spot market has a 58% price spread between platforms on identical H100 SXM instances. That is not noise — it is the pre-exchange inefficiency of a commodity market before centralised price discovery exists. Liquid Compute (CFTC-pending) is building the NYMEX equivalent. We are where electricity was in 1995.

**Act II — The right model is a commodity model, not an equity model.**
GPU prices mean-revert to hardware amortisation cost, spike on AI model launches, and exhibit negative vol skew. That is a Merton jump-diffusion OU process and a Black-76 vol surface — the standard toolkit for natural gas markets, not Black-Scholes.

**Act III — Hedges exist today, before the exchange opens.**
A 64× H100 SXM operator with a \$978K annual compute budget can structure a zero-cost collar over-the-counter with neoclouds now. Exchange-listed options follow once CFTC designation is granted.

**Act IV — Equity fear signals predict GPU demand regimes.**
The VVIX/VIX ratio — a vol-of-vol complacency indicator — has statistically significant IC with NVDA and SMCI forward returns over 2018–2026. Granger causality is confirmed at all five lags. High equity fear leads GPU capex contractions; the factor works as a drawdown-reducing risk overlay.

---

## Key Numbers

| Claim | Value | Source |
|-------|-------|--------|
| H100 SXM cross-platform spread | **58%** (vast.ai \$1.47 vs RunPod \$3.49/hr) | Live API |
| EU workstation GPU locational basis | **15–25% premium** vs NA | Live API |
| Simulated GPU realized vol (annualized) | **25–40%** | Sim (OU params assumed) |
| Vol skew / term structure | Negative skew, upward sloping | Sim |
| VVIX/VIX IC → NVDA 1-month returns | **r = −0.153**, p < 0.001 | Empirical |
| VVIX/VIX IC → NVDA 3-month returns | **r = −0.261**, p < 0.001 | Empirical |
| Granger causality → NVDA realized vol | **p < 0.01 at all 5 lags** | Empirical |
| Factor portfolio Sharpe vs B&H | **1.18 vs 1.27** (drawdown: −64.7% vs −66.3%) | Empirical |
| OLS β (HAC): NVDA 1m | **t = −1.96**, p = 0.051 (borderline) | Empirical |
| OLS β (HAC): SMCI 3m | **t = −3.82**, p < 0.001 (mkt-adj: t = −2.05, p = 0.04) | Empirical |
| GARCH-X: ratio → NVDA cond. variance | **t = −14.4**, R² = 15.3% | Empirical |
| GARCH-X LR test (SMCI) | **LR = 4.42**, p = 0.036 | Empirical |

> **Data transparency:** Live = from vast.ai public API at time of publication. Sim = scenario analysis under assumed OU parameters (no historical GPU price series exists yet). Empirical = from yfinance data 2018–2026.

---

## Figures

### Act I — The Market

![Spot snapshot](figures/fig1_spot_snapshot.png)
*Live vast.ai spot prices by GPU type (left) and cross-platform premium vs RunPod (right). H100 SXM: 58% spread. RTX 4090: 84% spread. This is the pre-exchange inefficiency.*

![Geographic arb](figures/fig5_geo_arb.png)
*EU GDPR data-residency requirement creates a 15–25% locational basis — the compute equivalent of LMP spread between congested power nodes.*

---

### Act II — The Model

![Simulated paths](figures/fig2_simulated_paths.png)
*100 Monte Carlo paths per GPU tier, Merton Jump-Diffusion OU. Discrete jumps visible — AI model launches, export controls, datacenter outages modelled as Poisson shocks (λ = 6–10/year).*

![Realized vol](figures/fig3_realized_vol.png)
*30-day rolling realized vol on median path. GPU tiers: 25–40% annualized — above equities (~20%), comparable to natural gas. Consumer RTX 4090 peaks higher (40%) and reverts faster than datacenter H100 (33%), consistent with more elastic supply.*

![3D vol surface](figures/fig4_vol_surface_3d.png)
*Black-76 implied vol surface for GPU compute index (60% H100 + 40% A100). X marks: ATM strike per expiry. Negative skew (demand crashes > spikes) + upward term structure.*

---

### Act III — The Hedges

![Hedging](figures/fig6_hedging.png)
*64× H100 SXM operator, 6-month horizon, 500 paths. Unhedged (red) vs fixed-price forward (blue). The forward eliminates variance; the zero-cost collar bounds both tails.*

---

### Act IV — The Factor

![VVIX IC](figures/fig7_vvix_ic.png)
*VVIX/VIX ratio vs band (top), rolling IC stability — consistently negative mean −0.22 (middle), IC by equity and horizon (bottom). Signal generalises to SMCI, not AMD.*

![Strategy returns](figures/fig8_vvix_strategy.png)
*VVIX-filtered NVDA (Sharpe 1.18, max DD −64.7%) vs NVDA B&H (Sharpe 1.27, max DD −66.3%) vs SPY. The filter reduces drawdown at the cost of compounding in a bull market.*

![Regime overlay](figures/fig9_vvix_regime.png)
*NVDA price coloured by signal (top), 30-day realized vol with high-vol regime shading (middle), VVIX/VIX ratio vs threshold (bottom). Signal exits before most vol spike events.*

![OLS Regression](figures/fig10_regression.png)
*OLS coefficient (β) and t-statistics with Newey-West HAC standard errors. Left: β with 95% CI — negative across all GPU-proxy equities. Right: t-statistics with ±1.96 / ±2.58 significance lines. NVDA 1m borderline (t = −1.96), SMCI 3m highly significant (t = −3.82). After market-adjusting for SPY, NVDA loses significance — the factor is a vol/regime filter, not pure alpha.*

![GARCH-X](figures/fig11_garch.png)
*GARCH(1,1) vs GARCH-X conditional volatility with VVIX/VIX as external regressor. Top: daily returns. Middle: base GARCH vs GARCH-X conditional vol overlay — SMCI shows meaningful divergence. Bottom: γ coefficients for mean-equation and variance auxiliary tests. Auxiliary variance regression: NVDA t = −14.4 (***), AMD t = −14.1 (***), SMCI t = −5.5 (***) — the ratio is a powerful predictor of GARCH conditional variance across all three. SMCI LR test significant at 5% (LR = 4.42, p = 0.036).*

---

## Repository Structure

```
gpu-compute-commodity/
├── notebooks/
│   ├── 01_vol_modeling.ipynb     # Live data pull + Jump-OU simulation + vol surface
│   ├── 02_geo_arb.ipynb          # Geographic price analysis + cross-platform arb
│   └── 03_hedging.ipynb          # Forward, collar, NVDA proxy hedge sizing
├── experiments/
│   ├── vvix_gpu_factor.py        # VVIX/VIX → GPU regime factor (empirical)
│   ├── vvix_regression.py        # OLS with Newey-West HAC (fig10)
│   ├── vvix_garch.py             # GARCH-X vol forecasting (fig11)
│   ├── results.md                # IC + Granger + portfolio tables
│   ├── regression_results.md     # OLS regression tables
│   └── garch_results.md          # GARCH-X tables
├── paper/
│   └── gpu_whitepaper.tex        # LaTeX white paper
├── figures/                      # Auto-generated (11 figures)
├── generate_figures.py           # Runs all simulation figures
├── pyproject.toml                # uv-compatible dependencies
└── setup.sh                      # One-command environment setup
```

---

## Quickstart

```bash
git clone https://github.com/visheshnarayan/gpu-compute-commodity
cd gpu-compute-commodity
./setup.sh && source .venv/bin/activate

python generate_figures.py          # simulation figures (fetches live vast.ai data)
python experiments/vvix_gpu_factor.py   # empirical factor experiments

cd paper && pdflatex gpu_whitepaper.tex && pdflatex gpu_whitepaper.tex
```

---

## Limitations

1. **No GPU price history.** Simulation parameters are assumed by analogy to power markets, not fitted to data. All [Sim] results are scenario analysis.
2. **NVDA is a noisy proxy.** NVDA stock is affected by factors beyond GPU compute demand (data center margins, export controls, gaming). The factor may partially capture momentum or sector rotation.
3. **Thin liquidity.** 64 offers on vast.ai means execution at quoted prices at scale is not guaranteed.
4. **Arb durability.** The cross-platform spread compresses as Liquid Compute matures.

---

## Citation

```
Narayan, V. (2026). GPU Compute as a Tradeable Commodity.
Apex Fund Quant Research.
https://github.com/visheshnarayan/gpu-compute-commodity
```
