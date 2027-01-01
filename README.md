# State Capital First Entry & Private Firms' Capital, Scale, and Efficiency

[![Stata 14 MP](https://img.shields.io/badge/Stata-14%20MP%20(csdid%2Fdrdid)-1a5276)](https://www.stata.com/)
[![Python 3.11+](https://img.shields.io/badge/Python-DEA%20%7C%20TFP%20%7C%20HonestDiD-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

> **Independent Empirical Working Paper & Replication Codebase**
> *How Does State Capital First Entry Affect Private Enterprises? Evidence from Capital Expansion, Operating Scale, and Technical Efficiency*
> **Author**: Zhuang KaFung (Financial Engineering, Jinan University)

---

## Overview

Does state-owned equity participation act as a *"helping hand"* or a *"grabbing hand"* for Chinese private enterprises? Existing studies conflate shallow financial stakes with board-level control and rely on biased two-way fixed effects (TWFE) or unit-variant log-DEA scores.

Using a **2015–2024 panel of 2,829 Chinese A-share private firms (16,967 firm-years; 628 first-entry treated firms, 2,201 never-treated controls)**, this paper defines shallow financial entry as state ownership first crossing the **1%** disclosure threshold and builds a unified **"Entry Depth — Functional Division"** threshold model. Causal effects are estimated via **Callaway & Sant'Anna (2021) staggered DID (`csdid`)**, cohort-wise **Entropy Balancing**, top-10 shareholder **truncation cleaning (`433` clean treated firms)**, multi-specification **DEA & LP/GNR-ACF TFP** frontiers, **Rambachan & Roth (2023) HonestDiD** sensitivity bounds, and **Cinelli & Hazlett (2020)** omitted-variable robustness values (`RV`).

### Key Empirical Findings
1. **Direct Equity Injection & Real Expansion Are Rock-Solid**: Paid-in capital & capital surplus surge **`+18.90%`** (HonestDiD breakdown **`M_bar* = 1.21`**, Cinelli–Hazlett **`RV = 13.41%`**, within-firm **E-value `3.03`**), lifting total equity (`+14.23%`, `M_bar* = 0.58`), total assets (`+9.17%`), employment (`+7.57%`), and revenue (`+9.03%`) while keeping labor productivity stable. Effects are driven primarily by **205 SEO (private placement) entrants (`+45.60%` capital, `+14.21%` revenue)** rather than 423 secondary-share transfers.
2. **Asymmetric Financing — Equity First, No Bank Credit Discount**: Baseline leverage drops `-2.38 pp` via equity-denominator dilution and targeted repair of high-leverage firms (`+22.57%` capital vs. `+10.62%` low-leverage, bootstrap diff `+11.95%`, `p = 0.0064`), converging to null (`-0.41 pp`) after entropy balancing while total liabilities grow `+8.10%–8.53%`. Neither long-term debt access nor real interest rates on interest-bearing debt improve — even at the `>= 5%` stake threshold.
3. **Apparent Efficiency Loss Is a Measurement Artifact**: The tiny baseline log-DEA drop (`-0.00256`, `M_bar* = 0.09`) vanishes completely under monetary unit-translation invariance tests, within-industry / level-scale DEA, fixed-asset frontiers, standard & D&A-adjusted **LP / GNR-ACF TFP**, linear pre-trend adjustment, and top-10 truncation cleaning (`M_bar* = 0.00`). Negative point estimates concentrate strictly in the **2018–2020 equity-pledge bailout wave** (`-0.0049`, `p = 0.008`), returning to exact zero (`+0.0003`, `p = 0.806`) in `2021–2024`.
4. **High Exit Rate & Depth Gradient**: Unconditional first-stage CS-DID reveals **63.54%** of treated firms subsequently fall below `1%`; only the 182 continuously retained firms show mild R&D intensity lift (`+0.25 pp`, `p = 0.037`) with zero efficiency loss (`-0.0002`, `p = 0.924`).

![HonestDiD Sensitivity Bounds Across Core Outcomes](figures/fig_en_soe_honestdid.png)

---

## Core Verified Results (`results/phase3_e3_confounding_evalue.csv` & `honestdid_breakdown_all.csv`)

| Outcome Variable | CS-DID ATT | SE | `|t|` | HonestDiD `M_bar*` | Confounding `RV (q=1)` | Within E-Value | Interpretation |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`ln(Paid-in + Surplus)`** | **`+0.1890`** | `0.0247` | `7.67` | **`1.21`** | **`13.41%`** | **`3.03`** | High-robustness direct equity capital injection |
| **`ln(Total Equity)`** | **`+0.1423`** | `0.0278` | `5.12` | **`0.58`** | `9.17%` | `2.32` | Robust balance-sheet equity expansion |
| **`ln(Total Assets)`** | **`+0.0917`** | `0.0265` | `3.46` | `0.37` | `6.29%` | `1.98` | Synchronized asset scale expansion |
| **`ln(Revenue)`** | **`+0.0903`** | `0.0258` | `3.51` | `0.36` | `6.38%` | `1.82` | Synchronized operating revenue growth |
| **`ln(Employees)`** | **`+0.0757`** | `0.0250` | `3.03` | `0.26` | `5.54%` | `1.89` | Stable employment growth (steady `ln(Y/L)`) |
| `Leverage (Lev)` | `-0.0238` | `0.0066` | `3.59` | `0.35` | `6.54%` | `1.96` | Equity dilution + high-Lev repair (null after EB) |
| `Baseline Log-DEA (TE)` | `-0.0026` | `0.0011` | `2.25` | **`0.09`** | `4.13%` | `1.52` | **Fragile** — collapses to `0` (`M_bar*=0`) after cleaning/TFP |

---

## Code Architecture (`8` Stata `.do` + `18` Python `.py` Modules)

- **`stata/`**: Master runner (`00_..._master.do`) + CS-DID estimation (`csdid`/`drdid`), TWFE benchmarks, governance/depth gradients, 8-category NBS PPI deflation, 136k share-pledge bailout DDD, and quarterly entry timing (`01`–`07`). Install Stata packages via `ssc install csdid` and `ssc install drdid`.
- **`python/`**: Panel construction & truncation cleaning (`raw_prep/`), custom multi-frontier DEA engine (`03_run_phase1_dea.py`), LP/WLP/ACF TFP estimators (`04_run_phase1_tfp.py`), Rambachan–Roth HonestDiD ARP hybrid bounds (`05_run_phase1_honestdid.py`, `10_run_phase3_honestdid_e3_e7.py`), cohort-wise Entropy Balancing (`06_run_phase1_entropy_dist.py`), and publication plotting (`08`/`11`).
- **`results/`**: Aggregated empirical output CSVs (zero firm-level commercial CSMAR records).
- **`data/`**: Public NBS price indices, bailout province metadata, and exact CSMAR variable mapping (`data/README_DATA.md`).
