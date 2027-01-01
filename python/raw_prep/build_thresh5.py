"""
build_thresh5.py -- alternative "net entry" definition: first crossing of 5%.

Referee concern: a 1% stake may be passive financial positioning rather than
a strategic state-capital entry.  This builds a higher-threshold event panel.

Rules:
  * treat = first year in which aggregate state ownership goes from <5% to >=5%
  * firms already >=5% in the first sample year (2015) are left-censored and
    are DROPPED (their entry date is unobservable)
  * all remaining firms form the control group (gvar = 0)
  * 2025 kept only for event completeness; main estimation uses 2015-2024
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INTERIM = os.path.join(ROOT, "data", "interim")
SRC = os.path.join(INTERIM, "panel_day1_group.dta")
DST = os.path.join(INTERIM, "panel_thresh5.dta")

d = pd.read_stata(SRC)
d = d[(d["year"] >= 2015) & (d["year"] <= 2024)].copy()
d["ge5"] = d["SOE_share"].fillna(0) >= 5

first5 = {}
for code, sub in d.groupby("stkcd"):
    sub = sub.sort_values("year")
    if not sub["ge5"].any():
        continue
    y = int(sub.loc[sub["ge5"], "year"].iloc[0])
    prior = sub.loc[sub["year"] < y, "ge5"]
    # require an observable pre-period below 5%: removes left-censoring
    if len(prior) > 0 and not prior.any():
        first5[code] = y

left_censored = set(d.loc[(d["year"] == 2015) & d["ge5"], "stkcd"])
d = d[~d["stkcd"].isin(left_censored)].copy()
d["gvar5"] = d["stkcd"].map(first5).fillna(0).astype(int)
# csdid treats gvar=0 as "never treated"
d = d[d["gvar5"] >= 0]
d["gvar"] = d["gvar5"]

n_treat = d.loc[d["gvar5"] > 0, "stkcd"].nunique()
n_ctrl = d.loc[d["gvar5"] == 0, "stkcd"].nunique()
print(f"[OUT] {DST}")
print(f"  obs={len(d):,}  treated firms={n_treat:,}  control firms={n_ctrl:,}")
print(f"  left-censored firms dropped={len(left_censored):,}")
print("  cohort sizes:", d[d.gvar5 > 0].groupby("gvar5").stkcd.nunique().to_dict())
print("  year range:", int(d.year.min()), int(d.year.max()))

keep = ["stkcd", "year", "gvar", "gvar5", "first_treat", "TE", "PTE", "SE",
        "ROA", "ROE", "lnK", "lnL", "lnY", "lnY_L", "SOE_share", "Size", "Lev",
        "ROA", "Cashflow", "Age", "ind2", "provincecode_x"]
keep = list(dict.fromkeys([c for c in keep if c in d.columns]))
d[keep].to_stata(DST, write_index=False, version=117)
