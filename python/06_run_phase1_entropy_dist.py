# -*- coding: utf-8 -*-
r"""Task 8 Python Extensions + Task 4.3 Cohort-Matched Symmetric Survival Cross-Check.

1. Task 8.1a Upgraded Cohort-Specific Entropy Balancing (B=500 firm-level bootstrap, re-estimating weights):
   - Spec A (7 original pre-treatment covs: TE_lag1, dTE, ROA_lag1, dROA, Lev, Size, Cashflow)
   - Spec B (7 original covs + manufacturing dummy is_manuf)
   - Spec C (7 original covs + major CSRC sector dummies: C_manuf, I_IT, F_wholesale_retail, E_constr, N_env, M_tech; check convergence!)
   - Outputs:
     * Convergence, ESS, max balance error, SMD table
     * Post-treatment ATT, bootstrap SE, 95% CI, bootstrap p for ALL core Route A variables:
       TE, PTE, ROA, lnL_raw, lnY_raw, lnYL_raw, Lev, ln_assets, ln_equity, ln_paidin_surp,
       ln_liab, ln_ltborrow_p1, I_ltborrow, ltb_assets_z_w, finexp_liab_w, financial_expense_assets
     * Pre-treatment dynamic path after entropy balancing (specifically unbalanced e = -4, -3 and e = -2)
       with bootstrap SEs and joint Wald test p-value for (e = -4, -3)!
2. Task 8.3a Table 5-8 Symmetric Stratification Pre-Trend Joint Wald Tests (B=1000 firm-level bootstrap):
   - Exact replication of dist_symmetric.py for k in {1, 2, 3} x tercile in {1, 2, 3}
   - Adds pre-treatment event-time coefficients (e = -4, -3, -2) and joint Wald test p-value for EVERY cell!
   - Also quantifies exact g-1 treated enrichment across terciles (chi-square homogeneity test)
3. Task 4.3 Exact Cohort-Matched Symmetric Non-Attrition Check (2016-2019 cohorts):
   - For each cohort g in {2016..2019}, BOTH treated and never-treated must be continuously observed
     across all 7 years [g-1, g+5] (exact cohort-specific symmetric survival!), with firm-level bootstrap SEs.

Run with: python run_phase1_entropy_dist.py
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import chi2, norm

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / '01_分析面板数据_dta'
OUT = ROOT / '04_实证结果与图表_output' / 'tables_csv'

COVS_7 = ['TE_lag1', 'dTE', 'ROA_lag1', 'dROA', 'Lev', 'Size', 'Cashflow']
COVS_8 = COVS_7 + ['is_manuf']
COVS_IND = COVS_7 + ['ind_C', 'ind_I', 'ind_F']

OUTCOMES_EB = [
    'TE', 'PTE', 'ROA',
    'lnL_raw', 'lnY_raw', 'lnYL_raw',
    'Lev', 'ln_assets', 'ln_equity', 'ln_paidin_surp',
    'ln_liab', 'ln_ltborrow_p1', 'I_ltborrow', 'ltb_assets_z_w',
    'finexp_liab_w', 'financial_expense_assets'
]


def fit_eb_weights(Zc, target, counts, lam0=None):
    positive = counts > 0
    Z = Zc[positive]
    logc = np.log(counts[positive])
    if lam0 is None:
        lam0 = np.zeros(Zc.shape[1])

    def fg(lam):
        a = Z @ lam
        lse = logsumexp(a + logc)
        w = np.exp(a + logc - lse)
        return lse - target @ lam, Z.T @ w - target

    fit = minimize(fg, lam0, jac=True, method='BFGS', options={'gtol': 1e-8, 'maxiter': 500})
    a = Zc @ fit.x
    w = np.zeros(len(Zc))
    w[positive] = np.exp(a[positive] + logc - logsumexp(a[positive] + logc))
    err = float(np.max(np.abs(Zc.T @ w - target)))
    if err > 1e-4:
        # Retry from zero with L-BFGS-B
        fit2 = minimize(fg, np.zeros(Zc.shape[1]), jac=True, method='L-BFGS-B', options={'gtol': 1e-9, 'maxiter': 1000})
        a2 = Zc @ fit2.x
        w2 = np.zeros(len(Zc))
        w2[positive] = np.exp(a2[positive] + logc - logsumexp(a2[positive] + logc))
        err2 = float(np.max(np.abs(Zc.T @ w2 - target)))
        if err2 < err:
            return w2, fit2.x, err2
    return w, fit.x, err


def run_entropy_suite(df, cov_list, spec_name, B=500, seed=20261201):
    t0 = time.time()
    d = df.sort_values(['stkcd', 'year']).copy()
    d['ind_C'] = (d['ind1_str'] == 'C').astype(float)
    d['ind_I'] = (d['ind1_str'] == 'I').astype(float)
    d['ind_F'] = (d['ind1_str'] == 'F').astype(float)

    ft = d.groupby('stkcd')['first_treat'].first()
    firms = ft.index.to_numpy()
    firm_row = {f: i for i, f in enumerate(firms)}
    years = np.arange(2015, 2025)
    ypos = {y: i for i, y in enumerate(years)}

    Y = {v: d.pivot(index='stkcd', columns='year', values=v).reindex(index=firms, columns=years).to_numpy(float)
         for v in OUTCOMES_EB}
    never = np.array(sorted(ft[ft.isna()].index))
    never_pos = {f: i for i, f in enumerate(never)}

    wide = lambda v: d.pivot(index='stkcd', columns='year', values=v)
    W = {v: wide(v) for v in ['TE', 'ROA', 'Lev', 'Size', 'Cashflow', 'is_manuf', 'ind_C', 'ind_I', 'ind_F']}

    def lag(f, wdf, g, k):
        return wdf.loc[f, g - k] if (g - k) in wdf.columns else np.nan

    def make_cov(f, g):
        te1, te2 = lag(f, W['TE'], g, 1), lag(f, W['TE'], g, 2)
        r1, r2 = lag(f, W['ROA'], g, 1), lag(f, W['ROA'], g, 2)
        return dict(
            TE_lag1=te1, dTE=(te1 - te2 if pd.notna(te1) and pd.notna(te2) else np.nan),
            ROA_lag1=r1, dROA=(r1 - r2 if pd.notna(r1) and pd.notna(r2) else np.nan),
            Lev=lag(f, W['Lev'], g, 1), Size=lag(f, W['Size'], g, 1),
            Cashflow=lag(f, W['Cashflow'], g, 1),
            is_manuf=lag(f, W['is_manuf'], g, 1),
            ind_C=lag(f, W['ind_C'], g, 1),
            ind_I=lag(f, W['ind_I'], g, 1),
            ind_F=lag(f, W['ind_F'], g, 1),
        )

    cohorts = []
    diag_rows = []
    for gf in sorted(ft.dropna().unique()):
        g = int(gf)
        tr = np.array(sorted(ft[ft == g].index))
        co = never.copy()
        trdf = pd.DataFrame([make_cov(f, g) for f in tr], index=tr)[cov_list].dropna()
        codf = pd.DataFrame([make_cov(f, g) for f in co], index=co)[cov_list].dropna()
        tr_idx = trdf.index.to_numpy()
        co_idx = codf.index.to_numpy()
        if len(tr_idx) < 20 or len(co_idx) < 50:
            continue
        # Drop any covariate with zero variance in controls for this cohort
        X = pd.concat([trdf, codf])
        mu, sd = X.mean(), X.std().replace(0, 1.0)
        Ztr = ((trdf - mu) / sd).to_numpy(float)
        Zco = ((codf - mu) / sd).to_numpy(float)
        w0, lam0, err0 = fit_eb_weights(Zco, Ztr.mean(axis=0), np.ones(len(co_idx)))
        ess = 1.0 / np.sum(w0 * w0)
        diag_rows.append(dict(spec=spec_name, g=g, n_t=len(tr_idx), n_c=len(co_idx),
                              ess=ess, ess_pct=100.0 * ess / len(co_idx), max_err=err0,
                              converged=int(err0 < 1e-4)))
        cohorts.append(dict(
            g=g, tr=tr_idx, co=co_idx,
            tr_pos=np.array([firm_row[f] for f in tr_idx]),
            co_pos=np.array([firm_row[f] for f in co_idx]),
            Ztr=Ztr, Zco=Zco,
            co_never_pos=np.array([never_pos[f] for f in co_idx]),
            lam0=lam0
        ))

    diag_df = pd.DataFrame(diag_rows)
    print(f'\n=== Entropy Balancing [{spec_name}] ({len(cov_list)} covs) ===', flush=True)
    print(diag_df.round(5).to_string(index=False), flush=True)

    # Event times to track pre-trends & post-trends: e in {-4, -3, -2, 0, 1, 2, 3, 4, 5}
    PRE_E = [-4, -3, -2]
    ALL_E = [-4, -3, -2, 0, 1, 2, 3, 4, 5]
    n_out = len(OUTCOMES_EB)
    n_e = len(ALL_E)

    def estimate_once(boot=False, rng=None):
        g_never = rng.multinomial(len(never), np.repeat(1.0 / len(never), len(never))) if boot else np.ones(len(never))
        post_cells = [[] for _ in range(n_out)]
        post_w = [[] for _ in range(n_out)]
        ev_cells = [[[] for _ in range(n_e)] for _ in range(n_out)]
        ev_w = [[[] for _ in range(n_e)] for _ in range(n_out)]

        for c in cohorts:
            nt = len(c['tr'])
            tc = rng.multinomial(nt, np.repeat(1.0 / nt, nt)) if boot else np.ones(nt)
            cc = g_never[c['co_never_pos']]
            if tc.sum() < 20 or cc.sum() < 50:
                continue
            target = np.average(c['Ztr'], axis=0, weights=tc)
            w, lam, err = fit_eb_weights(c['Zco'], target, cc, c['lam0'])
            if err > 1e-3:
                return np.full(n_out, np.nan), np.full((n_out, n_e), np.nan)
            if not boot:
                c['lam0'] = lam
            g = c['g']
            tri, coi = c['tr_pos'], c['co_pos']
            for t in range(2015, 2025):
                e = t - g
                if e == -1:
                    continue
                is_post = (t >= g)
                ei = ALL_E.index(e) if e in ALL_E else None
                if (not is_post) and (ei is None):
                    continue
                for vi, v in enumerate(OUTCOMES_EB):
                    yw = Y[v]
                    dt = yw[tri, ypos[t]] - yw[tri, ypos[g - 1]]
                    dc = yw[coi, ypos[t]] - yw[coi, ypos[g - 1]]
                    vt = np.isfinite(dt) & (tc > 0)
                    vc = np.isfinite(dc) & (w > 0)
                    if tc[vt].sum() < 5 or w[vc].sum() <= 0:
                        continue
                    diff = float(np.average(dt[vt], weights=tc[vt]) - np.average(dc[vc], weights=w[vc]))
                    wt = float(tc[vt].sum())
                    if is_post:
                        post_cells[vi].append(diff)
                        post_w[vi].append(wt)
                    if ei is not None:
                        ev_cells[vi][ei].append(diff)
                        ev_w[vi][ei].append(wt)

        att_out = np.array([np.average(post_cells[i], weights=post_w[i]) if post_cells[i] else np.nan for i in range(n_out)])
        ev_out = np.full((n_out, n_e), np.nan)
        for i in range(n_out):
            for ei in range(n_e):
                if ev_cells[i][ei]:
                    ev_out[i, ei] = np.average(ev_cells[i][ei], weights=ev_w[i][ei])
        return att_out, ev_out

    pt_att, pt_ev = estimate_once(boot=False)
    rng = np.random.default_rng(seed)
    boot_att = np.full((B, n_out), np.nan)
    boot_ev = np.full((B, n_out, n_e), np.nan)
    for b in range(B):
        boot_att[b], boot_ev[b] = estimate_once(boot=True, rng=rng)
        if (b + 1) % 100 == 0:
            print(f'  [{spec_name}] bootstrap {b+1}/{B} ({time.time()-t0:.1f}s)', flush=True)

    # Summarize overall ATT + pre-trend Wald tests (e=-4,-3 unbalanced; and e=-4,-3,-2 all pre)
    att_rows = []
    ev_rows = []
    for i, v in enumerate(OUTCOMES_EB):
        s = boot_att[:, i]
        s = s[np.isfinite(s)]
        se = float(s.std(ddof=1))
        lo, hi = np.quantile(s, [0.025, 0.975])
        p_perc = float(min(1.0, 2.0 * min((1 + (s <= 0).sum()) / (len(s) + 1), (1 + (s >= 0).sum()) / (len(s) + 1))))
        p_norm = float(2.0 * norm.sf(abs(pt_att[i] / se))) if se > 0 else np.nan

        # Pre-trend joint Wald test on unbalanced pre-periods e = -4, -3 (indices 0, 1)
        b_pre34 = pt_ev[i, [0, 1]]
        B_pre34 = boot_ev[:, i, :][:, [0, 1]]
        ok34 = np.all(np.isfinite(B_pre34), axis=1)
        if ok34.sum() > 20 and np.all(np.isfinite(b_pre34)):
            V34 = np.cov(B_pre34[ok34], rowvar=False, ddof=1)
            stat34 = float(b_pre34 @ np.linalg.pinv(V34) @ b_pre34)
            p_pre34 = float(1.0 - chi2.cdf(stat34, df=2))
        else:
            stat34, p_pre34 = np.nan, np.nan

        # Pre-trend joint Wald test on all 3 pre-periods e = -4, -3, -2 (indices 0, 1, 2)
        b_pre234 = pt_ev[i, [0, 1, 2]]
        B_pre234 = boot_ev[:, i, :][:, [0, 1, 2]]
        ok234 = np.all(np.isfinite(B_pre234), axis=1)
        if ok234.sum() > 20 and np.all(np.isfinite(b_pre234)):
            V234 = np.cov(B_pre234[ok234], rowvar=False, ddof=1)
            # Check effective rank (for TE, e=-2 is balanced by dTE -> variance ~0!)
            eigs = np.linalg.eigvalsh(V234)
            rk = int(np.sum(eigs > 1e-12 * max(eigs.max(), 1e-12)))
            stat234 = float(b_pre234 @ np.linalg.pinv(V234, rcond=1e-10) @ b_pre234)
            p_pre234 = float(1.0 - chi2.cdf(stat234, df=max(rk, 1)))
        else:
            stat234, p_pre234 = np.nan, np.nan

        att_rows.append(dict(
            spec=spec_name, var=v, att=float(pt_att[i]), boot_se=se,
            ci_lo=float(lo), ci_hi=float(hi), p_boot=p_perc, p_norm=p_norm,
            e_m4=float(pt_ev[i, 0]), e_m3=float(pt_ev[i, 1]), e_m2=float(pt_ev[i, 2]),
            wald_pre34=stat34, p_pre34=p_pre34, wald_pre234=stat234, p_pre234=p_pre234,
            boot_reps=len(s)
        ))
        for ei, e in enumerate(ALL_E):
            es = boot_ev[:, i, ei]
            es = es[np.isfinite(es)]
            ese = float(es.std(ddof=1)) if len(es) > 10 else np.nan
            ep = float(2.0 * norm.sf(abs(pt_ev[i, ei] / ese))) if (np.isfinite(ese) and ese > 1e-12) else np.nan
            ev_rows.append(dict(spec=spec_name, var=v, e=e, att=float(pt_ev[i, ei]), boot_se=ese, p_norm=ep))

    att_df = pd.DataFrame(att_rows)
    ev_df = pd.DataFrame(ev_rows)
    print(f'\nResults [{spec_name}]:')
    print(att_df[['var', 'att', 'boot_se', 'p_boot', 'e_m4', 'e_m3', 'p_pre34', 'p_pre234']].round(6).to_string(index=False), flush=True)
    return diag_df, att_df, ev_df


def run_dist_pretrends(df, B=1000, seed=20261201):
    """Task 8.3a: Symmetric stratification Table 5-8 with pre-trend joint Wald p-values for every cell."""
    t0 = time.time()
    d = df.sort_values(['stkcd', 'year']).copy()
    ywide = d.pivot(index='stkcd', columns='year', values='TE')
    firms = ywide.index.to_numpy()
    years = ywide.columns.to_numpy(dtype=int)
    Y = ywide.to_numpy(float)
    ypos = {y: i for i, y in enumerate(years)}
    ft_s = d.groupby('stkcd')['first_treat'].first().reindex(firms)
    ft = ft_s.to_numpy(float)
    never_idx = np.flatnonzero(np.isnan(ft))
    cohorts = sorted(int(g) for g in ft_s.dropna().unique())
    treated_orig = {g: np.flatnonzero(ft == g) for g in cohorts}

    PRE_E = [-4, -3, -2]

    def in_t(val, j, q1, q2):
        if np.isnan(val):
            return False
        if j == 1:
            return val <= q1
        if j == 2:
            return q1 < val <= q2
        return val > q2

    def est_k(k, tr_map, nv_idx, collect_counts=False):
        post_d = {j: [] for j in [1, 2, 3]}
        post_w = {j: [] for j in [1, 2, 3]}
        pre_d = {j: {e: [] for e in PRE_E} for j in [1, 2, 3]}
        pre_w = {j: {e: [] for e in PRE_E} for j in [1, 2, 3]}
        counts = {j: [0, 0] for j in [1, 2, 3]}  # [n_tr, n_co]

        for g in cohorts:
            base = g - k
            if base not in ypos or (g - 1) not in ypos:
                continue
            T_all = tr_map[g]
            C_all = nv_idx
            tb, cb = Y[T_all, ypos[base]], Y[C_all, ypos[base]]
            pool = np.r_[tb, cb]
            pool = pool[np.isfinite(pool)]
            if len(pool) < 60:
                continue
            q1, q2 = np.quantile(pool, [1 / 3, 2 / 3])
            for j in [1, 2, 3]:
                tm = np.array([in_t(v, j, q1, q2) for v in tb])
                cm = np.array([in_t(v, j, q1, q2) for v in cb])
                T, C = T_all[tm], C_all[cm]
                if len(T) < 5 or len(C) < 5:
                    continue
                if collect_counts:
                    counts[j][0] += len(T)
                    counts[j][1] += len(C)
                # Post periods: t >= g
                for t in range(g, years[-1] + 1):
                    if t not in ypos:
                        continue
                    dt = Y[T, ypos[t]] - Y[T, ypos[g - 1]]
                    dc = Y[C, ypos[t]] - Y[C, ypos[g - 1]]
                    dt, dc = dt[np.isfinite(dt)], dc[np.isfinite(dc)]
                    if len(dt) >= 5 and len(dc) >= 5:
                        post_d[j].append(float(dt.mean() - dc.mean()))
                        post_w[j].append(len(dt))
                # Pre periods: e in {-4, -3, -2} relative to g-1
                for e in PRE_E:
                    t = g + e
                    if t not in ypos:
                        continue
                    dt = Y[T, ypos[t]] - Y[T, ypos[g - 1]]
                    dc = Y[C, ypos[t]] - Y[C, ypos[g - 1]]
                    dt, dc = dt[np.isfinite(dt)], dc[np.isfinite(dc)]
                    if len(dt) >= 5 and len(dc) >= 5:
                        pre_d[j][e].append(float(dt.mean() - dc.mean()))
                        pre_w[j][e].append(len(dt))

        post_out = np.array([np.average(post_d[j], weights=post_w[j]) if post_d[j] else np.nan for j in [1, 2, 3]])
        pre_out = np.full((3, len(PRE_E)), np.nan)
        for ji, j in enumerate([1, 2, 3]):
            for ei, e in enumerate(PRE_E):
                if pre_d[j][e]:
                    pre_out[ji, ei] = np.average(pre_d[j][e], weights=pre_w[j][e])
        return (post_out, pre_out, counts) if collect_counts else (post_out, pre_out)

    pt_post = np.full((3, 3), np.nan)
    pt_pre = np.full((3, 3, 3), np.nan)
    cnt_info = {}
    for ki, k in enumerate([1, 2, 3]):
        pt_post[ki], pt_pre[ki], cnt_info[k] = est_k(k, treated_orig, never_idx, collect_counts=True)

    rng = np.random.default_rng(seed)
    b_post = np.full((B, 3, 3), np.nan)
    b_pre = np.full((B, 3, 3, 3), np.nan)
    for b in range(B):
        bt = {g: rng.choice(idx, size=len(idx), replace=True) for g, idx in treated_orig.items()}
        bn = rng.choice(never_idx, size=len(never_idx), replace=True)
        for ki, k in enumerate([1, 2, 3]):
            b_post[b, ki], b_pre[b, ki] = est_k(k, bt, bn)
        if (b + 1) % 200 == 0:
            print(f'  [dist pretrends] bootstrap {b+1}/{B} ({time.time()-t0:.1f}s)', flush=True)

    rows = []
    for ki, k in enumerate([1, 2, 3]):
        tot_tr = sum(cnt_info[k][j][0] for j in [1, 2, 3])
        # Chi-square test of uniform (1/3, 1/3, 1/3) treated share across terciles
        obs_c = np.array([cnt_info[k][j][0] for j in [1, 2, 3]], dtype=float)
        exp_c = np.repeat(tot_tr / 3.0, 3)
        chi2_enr = float(np.sum((obs_c - exp_c) ** 2 / exp_c))
        p_enr = float(1.0 - chi2.cdf(chi2_enr, df=2))
        for ji, j in enumerate([1, 2, 3]):
            s = b_post[:, ki, ji]
            s = s[np.isfinite(s)]
            se = float(s.std(ddof=1))
            p_perc = float(min(1.0, 2.0 * min((1 + (s <= 0).sum()) / (len(s) + 1), (1 + (s >= 0).sum()) / (len(s) + 1))))

            # Pre-trend joint Wald test on e = -4, -3, -2
            bp = pt_pre[ki, ji]
            Bp = b_pre[:, ki, ji, :]
            ok = np.all(np.isfinite(Bp), axis=1)
            Vp = np.cov(Bp[ok], rowvar=False, ddof=1)
            stat = float(bp @ np.linalg.pinv(Vp) @ bp)
            p_pre = float(1.0 - chi2.cdf(stat, df=3))
            se_pre = np.sqrt(np.diag(Vp))

            # Also pre-trend excluding the stratifying base period when k=2 or k=3?
            # Report all 3 periods AND (for k=1, all 3 are non-base; for k=2, e=-4,-3; for k=3, e=-4,-2)
            rows.append(dict(
                base=f'g-{k}', tercile=j,
                n_treated=cnt_info[k][j][0], tr_share_pct=100.0 * cnt_info[k][j][0] / tot_tr,
                enrichment_chi2=chi2_enr, enrichment_p=p_enr,
                att=float(pt_post[ki, ji]), boot_se=se, p_boot=p_perc,
                pre_m4=float(bp[0]), se_m4=float(se_pre[0]),
                pre_m3=float(bp[1]), se_m3=float(se_pre[1]),
                pre_m2=float(bp[2]), se_m2=float(se_pre[2]),
                pretrend_wald=stat, pretrend_df=3, pretrend_p=p_pre
            ))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'task8_dist_symmetric_pretrends.csv', index=False)
    print('\n=== Task 8.3a Table 5-8 Symmetric Stratification + Pre-Trend Joint Tests ===')
    print(res[['base', 'tercile', 'n_treated', 'tr_share_pct', 'att', 'boot_se', 'p_boot',
               'pre_m4', 'pre_m3', 'pre_m2', 'pretrend_p']].round(6).to_string(index=False), flush=True)
    return res


def run_cohort_matched_symmetric_survival(df, B=1000, seed=20261201):
    """Task 4.3 cross-check: Exact cohort-by-cohort symmetric continuous survival for 2016-2019 cohorts.
    For each cohort g in {2016, 2017, 2018, 2019}:
      - Treated = firms in cohort g with TE non-missing in ALL 7 years [g-1, g+5]
      - Control = never-treated firms with TE non-missing in ALL 7 years [g-1, g+5]
    Computes event-study e = -4..5, Post_avg (e=0..5 equal-weighted), and Simple ATT with firm-level bootstrap SEs.
    """
    d = df.sort_values(['stkcd', 'year']).copy()
    ywide = d.pivot(index='stkcd', columns='year', values='TE')
    firms = ywide.index.to_numpy()
    years = ywide.columns.to_numpy(dtype=int)
    Y = ywide.to_numpy(float)
    ypos = {y: i for i, y in enumerate(years)}
    ft = d.groupby('stkcd')['first_treat'].first().reindex(firms).to_numpy(float)
    never_idx = np.flatnonzero(np.isnan(ft))
    cohorts = [2016, 2017, 2018, 2019]

    # Pre-filter symmetric sets per cohort
    sym_sets = {}
    for g in cohorts:
        win_cols = [ypos[yr] for yr in range(g - 1, g + 6)]
        tr_all = np.flatnonzero(ft == g)
        tr_ok = tr_all[np.all(np.isfinite(Y[tr_all][:, win_cols]), axis=1)]
        co_ok = never_idx[np.all(np.isfinite(Y[never_idx][:, win_cols]), axis=1)]
        sym_sets[g] = (tr_ok, co_ok)
        print(f'  [Sym Cohort-Matched g={g}] treated(7yr)={len(tr_ok)}, never(7yr)={len(co_ok)}', flush=True)

    ALL_E = [-4, -3, -2, 0, 1, 2, 3, 4, 5]

    def est_sym(tr_draw, nv_counts):
        # nv_counts: length len(never_idx) weights
        nv_map = {idx: nv_counts[i] for i, idx in enumerate(never_idx)}
        ev_d = {e: [] for e in ALL_E}
        ev_w = {e: [] for e in ALL_E}
        simple_d, simple_w = [], []
        for g in cohorts:
            tr_idx = tr_draw[g]
            co_idx = sym_sets[g][1]
            cw = np.array([nv_map[i] for i in co_idx], dtype=float)
            for e in ALL_E:
                t = g + e
                if t not in ypos:
                    continue
                dt = Y[tr_idx, ypos[t]] - Y[tr_idx, ypos[g - 1]]
                dc = Y[co_idx, ypos[t]] - Y[co_idx, ypos[g - 1]]
                vt = np.isfinite(dt)
                vc = np.isfinite(dc) & (cw > 0)
                if vt.sum() < 5 or cw[vc].sum() <= 0:
                    continue
                diff = float(dt[vt].mean() - np.average(dc[vc], weights=cw[vc]))
                wt = float(vt.sum())
                ev_d[e].append(diff)
                ev_w[e].append(wt)
                if e >= 0:
                    simple_d.append(diff)
                    simple_w.append(wt)
        ev_vec = np.array([np.average(ev_d[e], weights=ev_w[e]) if ev_d[e] else np.nan for e in ALL_E])
        post_avg = float(np.nanmean(ev_vec[3:]))  # e = 0..5 equal-weighted
        simple = float(np.average(simple_d, weights=simple_w))
        return np.r_[ev_vec, post_avg, simple]

    pt = est_sym({g: sym_sets[g][0] for g in cohorts}, np.ones(len(never_idx)))
    rng = np.random.default_rng(seed)
    reps = np.full((B, len(ALL_E) + 2), np.nan)
    for b in range(B):
        td = {g: rng.choice(sym_sets[g][0], size=len(sym_sets[g][0]), replace=True) for g in cohorts}
        nc = rng.multinomial(len(never_idx), np.repeat(1.0 / len(never_idx), len(never_idx)))
        reps[b] = est_sym(td, nc)

    labels = [f'e={e}' for e in ALL_E] + ['Post_avg(0..5)', 'Simple(0..5)']
    rows = []
    for i, lbl in enumerate(labels):
        s = reps[:, i]
        se = float(s.std(ddof=1))
        z = pt[i] / se if se > 0 else np.nan
        p = float(2.0 * norm.sf(abs(z))) if np.isfinite(z) else np.nan
        rows.append(dict(term=lbl, att=float(pt[i]), boot_se=se, z=float(z), p_norm=p))
    # Pre-trend joint Wald on e=-4,-3,-2
    Vpre = np.cov(reps[:, :3], rowvar=False, ddof=1)
    wstat = float(pt[:3] @ np.linalg.pinv(Vpre) @ pt[:3])
    wp = float(1.0 - chi2.cdf(wstat, df=3))
    rows.append(dict(term='PreTrend_Wald(-4..-2)', att=wstat, boot_se=np.nan, z=np.nan, p_norm=wp))
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / 'task4_sym_cohort_matched.csv', index=False)
    print('\n=== Task 4.3 Cohort-Matched Exact 7-Yr Symmetric Non-Attrition ===')
    print(out_df.round(6).to_string(index=False), flush=True)


def main():
    df = pd.read_stata(DATA / 'phase1_master.dta')
    # 1. Entropy Balancing: Original 7 covs, 7 covs + Manufacturing, 7 covs + Top 3 CSRC sectors
    d7, a7, e7 = run_entropy_suite(df, COVS_7, 'EB_7cov', B=500)
    d8, a8, e8 = run_entropy_suite(df, COVS_8, 'EB_7cov_manuf', B=500)
    di, ai, ei = run_entropy_suite(df, COVS_IND, 'EB_7cov_ind3', B=500)

    pd.concat([d7, d8, di], ignore_index=True).to_csv(OUT / 'task8_eb_diagnostics.csv', index=False)
    pd.concat([a7, a8, ai], ignore_index=True).to_csv(OUT / 'task8_eb_att_all.csv', index=False)
    pd.concat([e7, e8, ei], ignore_index=True).to_csv(OUT / 'task8_eb_event_all.csv', index=False)

    # 2. Table 5-8 Symmetric Stratification + Pre-Trend Joint Wald Tests
    run_dist_pretrends(df, B=1000)

    # 3. Task 4.3 Cohort-Matched Symmetric Survival Cross-Check
    run_cohort_matched_symmetric_survival(df, B=1000)
    print('\nALL_TASK8_PYTHON_DONE')


if __name__ == '__main__':
    main()
