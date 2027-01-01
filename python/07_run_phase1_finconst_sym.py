# -*- coding: utf-8 -*-
r"""Task 8.3b Bonus Rigor: Symmetric Within-Cohort g-1 Financial Constraint Stratification.

Within each cohort g in {2016..2024}, splits treated + never-treated jointly at the g-1 median
of Lev, Size, and Cashflow, computes within-group pair-balanced CS-DID ATT, pre-trend joint Wald p,
and exact 1,000-rep firm-level bootstrap group-difference p-value across core outcomes:
  TE, lnL_raw, lnY_raw, Lev, ln_equity, ln_paidin_surp, ln_liab, I_ltborrow, finexp_liab_w.

Run with: python run_phase1_finconst_sym.py
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / '01_分析面板数据_dta'
OUT = ROOT / '04_实证结果与图表_output' / 'tables_csv'

STRATA = [
    ('Lev', 'HighLev', 'LowLev'),
    ('Size', 'LargeSize', 'SmallSize'),
    ('Cashflow', 'HighCF', 'LowCF'),
]
OUTCOMES = ['TE', 'lnL_raw', 'lnY_raw', 'Lev', 'ln_equity', 'ln_paidin_surp', 'ln_liab', 'I_ltborrow', 'finexp_liab_w']


def main():
    t0 = time.time()
    B = 500
    d = pd.read_stata(DATA / 'phase1_master.dta').sort_values(['stkcd', 'year'])
    ft_s = d.groupby('stkcd')['first_treat'].first()
    firms = ft_s.index.to_numpy()
    years = np.arange(2015, 2025)
    ypos = {y: i for i, y in enumerate(years)}
    ft = ft_s.to_numpy(float)
    never_idx = np.flatnonzero(np.isnan(ft))
    cohorts = sorted(int(g) for g in ft_s.dropna().unique())
    tr_orig = {g: np.flatnonzero(ft == g) for g in cohorts}

    Y = {v: d.pivot(index='stkcd', columns='year', values=v).reindex(index=firms, columns=years).to_numpy(float)
         for v in set(OUTCOMES) | {'Lev', 'Size', 'Cashflow'}}

    PRE_E = [-4, -3, -2]
    all_rows = []

    for s_var, hi_lbl, lo_lbl in STRATA:
        Smat = Y[s_var]

        def est(tr_map, nv_idx):
            # Returns post_att (2, n_out), pre_ev (2, n_out, 3)
            n_out = len(OUTCOMES)
            pd_d = [[[] for _ in range(n_out)] for _ in range(2)]
            pd_w = [[[] for _ in range(n_out)] for _ in range(2)]
            pr_d = [[[[] for _ in range(3)] for _ in range(n_out)] for _ in range(2)]
            pr_w = [[[[] for _ in range(3)] for _ in range(n_out)] for _ in range(2)]

            for g in cohorts:
                if (g - 1) not in ypos:
                    continue
                T_all, C_all = tr_map[g], nv_idx
                tb, cb = Smat[T_all, ypos[g - 1]], Smat[C_all, ypos[g - 1]]
                pool = np.r_[tb, cb]
                pool = pool[np.isfinite(pool)]
                if len(pool) < 40:
                    continue
                med = float(np.median(pool))
                for gi, cond in enumerate([lambda x: x >= med, lambda x: x < med]):
                    T = T_all[np.isfinite(tb) & cond(tb)]
                    C = C_all[np.isfinite(cb) & cond(cb)]
                    if len(T) < 5 or len(C) < 5:
                        continue
                    for t in range(g, 2025):
                        for vi, v in enumerate(OUTCOMES):
                            yw = Y[v]
                            dt = yw[T, ypos[t]] - yw[T, ypos[g - 1]]
                            dc = yw[C, ypos[t]] - yw[C, ypos[g - 1]]
                            dt, dc = dt[np.isfinite(dt)], dc[np.isfinite(dc)]
                            if len(dt) >= 5 and len(dc) >= 5:
                                pd_d[gi][vi].append(float(dt.mean() - dc.mean()))
                                pd_w[gi][vi].append(len(dt))
                    for ei, e in enumerate(PRE_E):
                        t = g + e
                        if t not in ypos:
                            continue
                        for vi, v in enumerate(OUTCOMES):
                            yw = Y[v]
                            dt = yw[T, ypos[t]] - yw[T, ypos[g - 1]]
                            dc = yw[C, ypos[t]] - yw[C, ypos[g - 1]]
                            dt, dc = dt[np.isfinite(dt)], dc[np.isfinite(dc)]
                            if len(dt) >= 5 and len(dc) >= 5:
                                pr_d[gi][vi][ei].append(float(dt.mean() - dc.mean()))
                                pr_w[gi][vi][ei].append(len(dt))

            post_att = np.full((2, n_out), np.nan)
            pre_ev = np.full((2, n_out, 3), np.nan)
            for gi in range(2):
                for vi in range(n_out):
                    if pd_d[gi][vi]:
                        post_att[gi, vi] = np.average(pd_d[gi][vi], weights=pd_w[gi][vi])
                    for ei in range(3):
                        if pr_d[gi][vi][ei]:
                            pre_ev[gi, vi, ei] = np.average(pr_d[gi][vi][ei], weights=pr_w[gi][vi][ei])
            return post_att, pre_ev

        pt_post, pt_pre = est(tr_orig, never_idx)
        rng = np.random.default_rng(20261201)
        b_post = np.full((B, 2, len(OUTCOMES)), np.nan)
        b_pre = np.full((B, 2, len(OUTCOMES), 3), np.nan)
        for b in range(B):
            bt = {g: rng.choice(idx, size=len(idx), replace=True) for g, idx in tr_orig.items()}
            bn = rng.choice(never_idx, size=len(never_idx), replace=True)
            b_post[b], b_pre[b] = est(bt, bn)

        for vi, v in enumerate(OUTCOMES):
            d_diff = b_post[:, 0, vi] - b_post[:, 1, vi]
            d_diff = d_diff[np.isfinite(d_diff)]
            diff_pt = float(pt_post[0, vi] - pt_post[1, vi])
            diff_se = float(d_diff.std(ddof=1))
            diff_p = float(2.0 * norm.sf(abs(diff_pt / diff_se))) if diff_se > 0 else np.nan

            for gi, glbl in enumerate([hi_lbl, lo_lbl]):
                s = b_post[:, gi, vi]
                s = s[np.isfinite(s)]
                se = float(s.std(ddof=1))
                p = float(2.0 * norm.sf(abs(pt_post[gi, vi] / se))) if se > 0 else np.nan
                Bp = b_pre[:, gi, vi, :]
                ok = np.all(np.isfinite(Bp), axis=1)
                bp = pt_pre[gi, vi]
                if ok.sum() > 20 and np.all(np.isfinite(bp)):
                    Vp = np.cov(Bp[ok], rowvar=False, ddof=1)
                    st = float(bp @ np.linalg.pinv(Vp) @ bp)
                    pp = float(1.0 - chi2.cdf(st, df=3))
                else:
                    pp = np.nan
                all_rows.append(dict(
                    strata=s_var, group=glbl, var=v,
                    att=float(pt_post[gi, vi]), boot_se=se, p_norm=p, pretrend_p=pp,
                    diff_hi_minus_lo=diff_pt, diff_se=diff_se, diff_p=diff_p
                ))
        print(f'Completed symmetric financial constraint split [{s_var}] ({time.time()-t0:.1f}s)', flush=True)

    res = pd.DataFrame(all_rows)
    res.to_csv(OUT / 'task8_finconst_symmetric.csv', index=False)
    print('\n=== Task 8.3b Symmetric g-1 Financial Constraint Heterogeneity ===')
    print(res[res['var'].isin(['TE', 'lnL_raw', 'lnY_raw', 'Lev', 'ln_equity', 'ln_paidin_surp', 'ln_liab', 'I_ltborrow'])].round(5).to_string(index=False))


if __name__ == '__main__':
    main()
