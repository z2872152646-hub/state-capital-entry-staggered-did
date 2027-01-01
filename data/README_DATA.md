# Data Compliance & CSMAR Replication Guide

> **Commercial Data Compliance Notice**: Firm-level A-share financial, ownership, governance, and share-pledge panels are sourced from the licensed **CSMAR (China Stock Market & Accounting Research)** database via Jinan University. In compliance with CSMAR licensing terms, **no raw or merged firm-level `.dta`/`.xlsx` files are distributed in this public repository**.

## Included Public Auxiliary Datasets
- `public_nbs_price_index_2015_2024.csv`: Official National Bureau of Statistics (NBS) 8-category PPI/CPI deflators (`2015–2024`).
- `public_bailout_fund_provinces.csv`: Public provincial list of 2018Q4 private-enterprise bailout funds (`12` provinces).

## Required CSMAR Modules for Full Local Reproduction
1. **Top-10 Shareholders & Ownership Nature** (`2015–2024`): construct `SOE_share` (%) and first-entry cohort `g_i` (`SOE_share_{t-1} < 1%` and `SOE_share_t >= 1%`).
2. **Financial Statements (Balance Sheet, Income Statement, Cash Flow)**: construct `ln(Paid-in Capital + Capital Surplus)`, `ln(Equity)`, `ln(Assets)`, `ln(Revenue)`, `ln(Employees)`, `Lev`, real interest rate on interest-bearing debt, long-term debt indicator, and `D&A`-adjusted intermediate inputs for LP/ACF TFP.
3. **Corporate Governance & R&D**: `Indep` (independent director ratio), `Sep` (control-cashflow separation), `RD` (R&D intensity), and `136,000+` share-pledge records for 2018Q4 bailout DDD checks.

### Sample Construction Summary (`results/sample_flow_clean.csv`)
- Initial clean non-financial, non-ST private A-share panel (`2015–2024`): `3,489` firms (`20,779` firm-years)
- Drop left-censored firms (`SOE_share >= 1%` in first observed year): `-609` firms
- Drop gap-censored firms across entry window: `-51` firms
- **Final Baseline Panel**: **`2,829` firms (`16,967` firm-years)** = **`628` first-entry treated firms** (9 cohorts, `2016–2024`) + **`2,201` never-treated controls**.
