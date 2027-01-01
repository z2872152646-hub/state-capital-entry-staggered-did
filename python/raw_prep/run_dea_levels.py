"""
run_dea_levels.py -- robustness check requested by referee:

The published specification feeds log L, log K and log Y into a radial DEA,
which changes the geometry of the convex-combination axiom.  This script
recomputes the SAME efficiency concepts on ORIGINAL (level) inputs/outputs,
using pure positive rescaling by the cell mean (a level-preserving affine
change that leaves DEA distances mathematically unchanged, but improves
numerical conditioning across variables measured in persons, yuan and yuan).

Two reference sets are produced:
    year      : one pooled frontier per calendar year (matches the paper)
    ind_year  : one frontier per CSRC industry x year (homogeneous peers)

Outputs (data/interim/):
    panel_dea_levels_year.dta     TE_lv, PTE_lv, SE_lv
    panel_dea_levels_indyear.dta  TE_lv_i, PTE_lv_i, SE_lv_i
    dea_levels_summary.csv        descriptive comparison
"""
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INTERIM = os.path.join(ROOT, "data", "interim")
sys.path.insert(0, HERE)
from dea_engine import dea_envelop, TOL  # noqa: E402

SRC = os.path.join(INTERIM, "panel_day1.dta")
MIN_CELL = 8


def _cell(args):
    key, X, Y = args
    # pure positive rescaling: DEA is invariant to multiplying any single
    # input/output by a positive constant across ALL firms in the cell.
    sx = np.where(X.mean(axis=0) > 0, X.mean(axis=0), 1.0)
    sy = np.where(Y.mean(axis=0) > 0, Y.mean(axis=0), 1.0)
    Xs, Ys = X / sx, Y / sy
    th_v, _ = dea_envelop(Xs, Ys, vrs=True, want_lambda=False)
    th_c, _ = dea_envelop(Xs, Ys, vrs=False, want_lambda=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(th_v > TOL, th_c / th_v, np.nan)
    # paper convention: PTE = VRS efficiency, TE = CRS efficiency = PTE*SE
    return key, th_v, th_c, se


def run(d, mode, tag):
    d = d.copy()
    d["_ind"] = d["industry1"].astype(str).str.strip().str[:2]
    cells = {}
    if mode == "year":
        for y, sub in d.groupby("year"):
            cells[(str(y),)] = list(sub.index)
    elif mode == "size_year":
        # scale-stratified: compare firms of similar size, so raw-level DEA
        # does not mistake size heterogeneity for technical inefficiency
        d["_sz"] = (d.groupby("year")["assets"]
                      .transform(lambda s: pd.qcut(s.rank(method="first"),
                                                   5, labels=False,
                                                   duplicates="drop")))
        for (y, sz), sub in d.groupby(["year", "_sz"]):
            cells[(f"S{int(sz)}", str(y))] = list(sub.index)
    else:
        for (ind, y), sub in d.groupby(["_ind", "year"]):
            cells[(str(ind), str(y))] = list(sub.index)

    # merge tiny cells into a per-year residual pool
    out, small = {}, {}
    for k, rows in cells.items():
        if len(rows) >= MIN_CELL:
            out[k] = rows
        else:
            small.setdefault(str(k[-1]), []).extend(rows)
    for y, rows in small.items():
        if len(rows) >= MIN_CELL:
            out[("SMALL", y)] = rows
        else:
            cand = [k for k in out if str(k[-1]) == y]
            if cand:
                k = max(cand, key=lambda k: len(out[k]))
                out[k] = out[k] + rows

    X0 = d[["L", "K"]].to_numpy(float)
    Y0 = d[["Y"]].to_numpy(float)
    jobs = [(k, X0[rows], Y0[rows]) for k, rows in out.items()]
    print(f"[{tag}] cells={len(jobs)}  min={min(len(j[1]) for j in jobs)} "
          f"median={int(np.median([len(j[1]) for j in jobs]))} "
          f"max={max(len(j[1]) for j in jobs)}", flush=True)

    pte = np.full(len(d), np.nan)
    te = np.full(len(d), np.nan)
    se = np.full(len(d), np.nan)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(len(jobs), 12)) as ex:
        for k, tv, tc, sc in ex.map(_cell, jobs):
            rows = np.asarray(out[k])
            pte[rows], te[rows], se[rows] = tv, tc, sc
    print(f"[{tag}] solved in {time.time()-t0:.0f}s", flush=True)

    res = d[["stkcd", "year"]].copy()
    res[f"PTE_{tag}"] = pte
    res[f"TE_{tag}"] = te
    res[f"SE_{tag}"] = se
    path = os.path.join(INTERIM, f"panel_dea_levels_{tag}.dta")
    res.to_stata(path, write_index=False, version=117)
    print(f"[{tag}] wrote {path}", flush=True)
    print(res[[f"TE_{tag}", f"PTE_{tag}", f"SE_{tag}"]].describe().to_string(), flush=True)
    return res


def main():
    d = pd.read_stata(SRC)
    d = d[(d["L"] > 0) & (d["K"] > 0) & (d["Y"] > 0)].copy()
    d = d.sort_values(["stkcd", "year"]).reset_index(drop=True)
    print(f"[IN ] {len(d):,} obs, {d.stkcd.nunique():,} firms", flush=True)

    ry = None
    import sys as _sys
    if "--all" in _sys.argv:
        ry = run(d, "year", "lv")
        ri = run(d, "ind_year", "lvi")
    rs = run(d, "size_year", "sz")

    m = d[["stkcd", "year", "TE", "PTE", "SE"]].merge(rs, on=["stkcd", "year"], how="left")
    rows = []
    for spec, cols in [("log(paper)", ["TE", "PTE", "SE"]),
                       ("levels_sizeyear", ["TE_sz", "PTE_sz", "SE_sz"])]:
        for c in cols:
            rows.append(dict(spec=spec, var=c, n=int(m[c].notna().sum()),
                             mean=float(m[c].mean()), sd=float(m[c].std()),
                             corr_with_paper_TE=float(m[c].corr(m["TE"]))))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(INTERIM, "dea_levels_summary.csv"), index=False)
    print(out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
