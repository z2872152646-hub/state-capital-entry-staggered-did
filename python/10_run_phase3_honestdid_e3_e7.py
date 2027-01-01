# -*- coding: utf-8 -*-
r"""Phase 3 Python Estimations:
  1. E3a: Exact Rambachan-Roth (2023) Delta^RM(Mbar) bounds & 95% Hybrid breakdown values Mbar*
          for ALL 7 core outcomes (ln_paidin_surp, ln_equity, ln_assets, lnY_raw, lnL_raw, Lev, TE)
          plus E1 truncation-cleaned (433 treated) ln_paidin_surp & TE.
  2. E3b: Unobserved confounding sensitivity (Cinelli-Hazlett 2020 RV & VanderWeele-Ding 2017 E-value).
  3. E7 : Pre-trend linear-adjusted estimator & Delta^SD(M) smoothness sensitivity for pre-trend-rejected equations.
  4. E1+EB: Cohort-by-cohort entropy-balanced CS-DID (B=500 bootstrap) on E1 433-firm truncation-cleaned sample.
  5. E2 Formal Bootstrap Group-Difference Tests: Persist_2yr vs Transient_Exit1, and Entry_ge5pct vs Entry_lt5pct.
"""
import importlib.util
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / '01_分析面板数据_dta'
OUT = ROOT / '04_实证结果与图表_output' / 'tables_csv'
PY_DIR = ROOT / '03_Python代码_py'

# Import verified Phase 1 HonestDiD and Entropy Balancing engines
def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

hd = _load_mod('hd_p1', PY_DIR / '05_run_phase1_honestdid.py')
eb = _load_mod('eb_p1', PY_DIR / '06_run_phase1_entropy_dist.py')

MBAR_GRID = [0.0, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00]


def run_e3a_honestdid():
    print('\n=== E3a: Full Rambachan-Roth Delta^RM(Mbar) Sensitivity Across 7 Core Outcomes + E1 Clean433 ===')
    l_avg = np.ones(6) / 6.0
    vars_list = [
        'ln_paidin_surp', 'ln_equity', 'ln_assets', 'lnY_raw', 'lnL_raw', 'Lev', 'TE',
        'ln_paidin_surp_clean433', 'TE_clean433'
    ]
    rm_rows = []
    bd_rows = []
    for var in vars_list:
        b, V = hd.load_stata_event(var)
        m_hyb = hd.find_breakdown(b, V, 3, 6, l_avg, method='hyb', alpha=0.05, m_max=5.0)
        m_lf = hd.find_breakdown(b, V, 3, 6, l_avg, method='lf', alpha=0.05, m_max=5.0)
        _, _, m_pre, L1_w = hd.exact_identified_set(b, 3, 6, l_avg, 0.0)
        pt = float(l_avg @ b[3:])
        se = float(np.sqrt(l_avg @ V[3:, 3:] @ l_avg))
        m_id = abs(pt) / (L1_w * m_pre) if (L1_w * m_pre) > 0 else np.inf
        print(f'  {var:24s} | Post_avg={pt:+.6f} (SE={se:.6f}) | Mbar*_Hyb={m_hyb:.4f} | Mbar*_LF={m_lf:.4f} | ID={m_id:.4f}', flush=True)
        bd_rows.append(dict(
            var=var, post_avg=pt, se=se,
            mbar_star_hybrid=m_hyb, mbar_star_lf=m_lf, mbar_star_idset=m_id,
            max_pre_diff=m_pre, L1_w=L1_w
        ))
        for mbar in MBAR_GRID:
            r = hd.compute_rm_ci(b, V, 3, 6, l_avg, mbar, alpha=0.05)
            r['var'] = var
            r['covers_zero_hyb'] = int(r['hyb_lb'] <= 0.0 <= r['hyb_ub'])
            rm_rows.append(r)

    pd.DataFrame(rm_rows).to_csv(OUT / 'phase3_e3_honestdid_rm_all.csv', index=False)
    pd.DataFrame(bd_rows).to_csv(OUT / 'phase3_e3_honestdid_breakdown_all.csv', index=False)


def run_e3b_confounding():
    print('\n=== E3b: Cinelli-Hazlett (2020) Robustness Values & VanderWeele-Ding (2017) E-Values ===')
    m = pd.read_stata(DATA / 'phase1_master.dta', convert_categoricals=False)
    p1 = pd.read_csv(OUT / 'phase1_stata_summary.csv')
    # Also load baseline TE from clean_main_results
    cm = pd.read_csv(OUT / 'clean_main_results.csv')

    targets = [
        ('ln_paidin_surp', 'Task3_Scale', 'ln_paidin_surp'),
        ('ln_equity',      'Task3_Scale', 'ln_equity'),
        ('ln_assets',      'Task3_Scale', 'ln_assets'),
        ('lnY_raw',        'Task1_IO',    'lnY_raw'),
        ('lnL_raw',        'Task1_IO',    'lnL_raw'),
        ('Lev',            'Task3_Scale', 'Lev'),
        ('TE',             'BASE',        'TE'),
    ]
    rows = []
    df_clust = 2828.0  # 2,829 firms - 1
    z_crit = norm.ppf(0.975)

    for col, tname, var in targets:
        if tname == 'BASE':
            r0 = cm[(cm['mode'] == 'pair') & (cm['var'] == 'TE')].iloc[0]
            att, se = float(r0['att']), float(r0['se'])
        else:
            sub = p1[(p1['task'] == tname) & (p1['var'] == var)]
            r0 = sub.iloc[0]
            att, se = float(r0['att']), float(r0['se'])

        t_stat = abs(att / se)
        # Cinelli & Hazlett (2020) RV_q=1 and RV_q=1,alpha=0.05
        f2 = (t_stat ** 2) / df_clust
        rv_q1 = 0.5 * (np.sqrt(f2 ** 2 + 4.0 * f2) - f2)
        f_a = max(0.0, (t_stat - z_crit) / np.sqrt(df_clust))
        f2_a = f_a ** 2
        rv_q1_a05 = 0.5 * (np.sqrt(f2_a ** 2 + 4.0 * f2_a) - f2_a)

        # Within-firm + year demeaned SD (exact scale of DID variation) and raw SD
        s = m[['stkcd', 'year', col]].dropna().copy()
        sd_raw = float(s[col].std(ddof=1))
        # Double-demean approx via iterative alternating projection (10 iters)
        r = s[col].to_numpy(float)
        f_idx = pd.factorize(s['stkcd'])[0]
        y_idx = pd.factorize(s['year'])[0]
        nf, ny = int(f_idx.max()) + 1, int(y_idx.max()) + 1
        for _ in range(15):
            fm = np.bincount(f_idx, weights=r, minlength=nf) / np.maximum(np.bincount(f_idx, minlength=nf), 1)
            r = r - fm[f_idx]
            ym = np.bincount(y_idx, weights=r, minlength=ny) / np.maximum(np.bincount(y_idx, minlength=ny), 1)
            r = r - ym[y_idx]
        sd_within = float(np.std(r, ddof=1))

        # VanderWeele & Ding (2017) E-value for continuous outcome (RR = exp(0.91 * d))
        def e_val(d):
            if d <= 0:
                return 1.0
            rr = np.exp(0.91 * d)
            return float(rr + np.sqrt(rr * (rr - 1.0)))

        d_w = abs(att) / sd_within
        d_w_lo = max(0.0, (abs(att) - z_crit * se) / sd_within)
        d_raw = abs(att) / sd_raw
        d_raw_lo = max(0.0, (abs(att) - z_crit * se) / sd_raw)

        ev_w, ev_w_ci = e_val(d_w), e_val(d_w_lo)
        ev_r, ev_r_ci = e_val(d_raw), e_val(d_raw_lo)

        print(f'  {col:16s} | ATT={att:+.5f} (t={t_stat:5.2f}) | RV_q1={rv_q1*100:5.2f}% | RV_a05={rv_q1_a05*100:5.2f}% | '
              f'd_within={d_w:.3f} -> E_val={ev_w:.2f} (CI={ev_w_ci:.2f}) | d_raw={d_raw:.3f} -> E_val={ev_r:.2f} (CI={ev_r_ci:.2f})')
        rows.append(dict(
            var=col, att=att, se=se, abs_t=t_stat,
            rv_q1=rv_q1, rv_q1_a05=rv_q1_a05,
            sd_within=sd_within, d_within=d_w, evalue_within=ev_w, evalue_within_ci=ev_w_ci,
            sd_raw=sd_raw, d_raw=d_raw, evalue_raw=ev_r, evalue_raw_ci=ev_r_ci
        ))

    pd.DataFrame(rows).to_csv(OUT / 'phase3_e3_confounding_evalue.csv', index=False)


def run_e7_pretrend_adjusted():
    print('\n=== E7: Linear Pre-Trend Adjusted (Delta^SD M=0) & Smoothness Sensitivity ===')
    # Vector order in load_stata_event: [Tm4, Tm3, Tm2, Tp0, Tp1, Tp2, Tp3, Tp4, Tp5]
    # Relative event times: pre = [-4, -3, -2], base = -1 (delta_{-1}=0), post = [0, 1, 2, 3, 4, 5]
    # Linear trend through e=-1: delta_e = s * (e + 1)
    # Pre positions x_pre = [-3, -2, -1], Post positions x_post = [1, 2, 3, 4, 5, 6]
    # Note: for exact Delta^SD(M=0), delta_0 - 0 = 0 - delta_{-2} => s = -delta_{-2} (local linear slope),
    # while OLS linear fit over pre=[-4,-3,-2] through origin at -1 gives s_ols = (x_pre' b_pre)/(x_pre' x_pre).
    # We report BOTH exact Delta^SD(M=0) local-linear-adjusted AND OLS-pre-trend-adjusted with exact V!
    x_pre = np.array([-3.0, -2.0, -1.0])
    x_post = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    l_avg = np.ones(6) / 6.0
    post_mean_x = float(l_avg @ x_post)  # = 3.5

    # Weights w_ols on b = [b_pre(3), b_post(6)] for theta_ols = l' b_post - 3.5 * (x_pre' b_pre)/(x_pre' x_pre)
    c_ols = np.concatenate([-post_mean_x * (x_pre / (x_pre @ x_pre)), l_avg])
    # Exact local linear extrapolation (Delta^SD M=0 from e=-2 to -1): s = -b_{-2} => -3.5*(-b_{-2}) = +3.5*b_{-2}
    c_loc = np.concatenate([np.array([0.0, 0.0, post_mean_x]), l_avg])
    # Exact GLS linear fit on pre=[-4,-3,-2] using V_pre^{-1}
    targets = ['ROA', 'lnK_raw', 'ln_liab', 'dm1_TE', 'TE', 'ln_paidin_surp', 'ln_equity', 'lnY_raw', 'lnL_raw']

    rows = []
    for var in targets:
        b, V = hd.load_stata_event(var)
        pt_raw = float(l_avg @ b[3:])
        se_raw = float(np.sqrt(l_avg @ V[3:, 3:] @ l_avg))
        p_raw = float(2.0 * norm.sf(abs(pt_raw / se_raw)))

        # GLS linear pre-trend adjustment (minimum variance under H0: linear pre-trend)
        V_pre = V[:3, :3]
        invV = np.linalg.pinv(V_pre)
        w_gls_s = (invV @ x_pre) / float(x_pre @ invV @ x_pre)
        s_gls = float(w_gls_s @ b[:3])
        c_gls = np.concatenate([-post_mean_x * w_gls_s, l_avg])
        pt_gls = float(c_gls @ b)
        se_gls = float(np.sqrt(c_gls @ V @ c_gls))
        p_gls = float(2.0 * norm.sf(abs(pt_gls / se_gls)))

        # OLS linear pre-trend adjustment
        s_ols = float((x_pre @ b[:3]) / (x_pre @ x_pre))
        pt_ols = float(c_ols @ b)
        se_ols = float(np.sqrt(c_ols @ V @ c_ols))
        p_ols = float(2.0 * norm.sf(abs(pt_ols / se_ols)))

        # Local-linear Delta^SD(M=0) adjustment (exact Rambachan-Roth M=0 anchor at e=-2,-1)
        pt_loc = float(c_loc @ b)
        se_loc = float(np.sqrt(c_loc @ V @ c_loc))
        p_loc = float(2.0 * norm.sf(abs(pt_loc / se_loc)))

        print(f'  {var:16s} | Unadj={pt_raw:+.5f} (p={p_raw:.4f}) | GLS_LinAdj={pt_gls:+.5f} (SE={se_gls:.5f}, p={p_gls:.4f}) '
              f'| OLS_LinAdj={pt_ols:+.5f} (p={p_ols:.4f}) | SD(M=0)={pt_loc:+.5f} (p={p_loc:.4f})')
        rows.append(dict(
            var=var,
            unadj_post_avg=pt_raw, unadj_se=se_raw, unadj_p=p_raw,
            pre_slope_gls=s_gls, gls_adj_att=pt_gls, gls_adj_se=se_gls, gls_adj_p=p_gls,
            pre_slope_ols=s_ols, ols_adj_att=pt_ols, ols_adj_se=se_ols, ols_adj_p=p_ols,
            sd_m0_att=pt_loc, sd_m0_se=se_loc, sd_m0_p=p_loc
        ))

    pd.DataFrame(rows).to_csv(OUT / 'phase3_e7_pretrend_adjusted.csv', index=False)


def run_e1_eb_clean433():
    print('\n=== E1+EB: Cohort-by-Cohort Entropy Balancing on 433-Firm Truncation-Cleaned Sample (B=500) ===')
    t0 = time.time()
    d = pd.read_stata(DATA / 'phase1_master.dta', convert_categoricals=False)
    d = d[d['trunc_suspect_ge1'] != 1].sort_values(['stkcd', 'year']).reset_index(drop=True)
    n_tr = d[d['gvar'] > 0]['stkcd'].nunique()
    print(f'  Loaded E1 clean sample: N={len(d)}, treated={n_tr}')
    assert n_tr == 433

    diag7, att7, _ = eb.run_entropy_suite(d, eb.COVS_7, 'Clean433_EB7', B=500, seed=20261201)
    diagI, attI, _ = eb.run_entropy_suite(d, eb.COVS_IND, 'Clean433_EB_Ind3', B=500, seed=20261201)
    pd.concat([att7, attI], ignore_index=True).to_csv(OUT / 'phase3_e1_eb_clean433.csv', index=False)
    pd.concat([diag7, diagI], ignore_index=True).to_csv(OUT / 'phase3_e1_eb_clean433_diag.csv', index=False)
    print(f'Saved phase3_e1_eb_clean433.csv in {time.time()-t0:.1f}s')


def run_e2_group_diff_tests():
    print('\n=== E2: Formal 500-Rep Firm-Level Bootstrap Group-Difference Tests ===')
    t0 = time.time()
    m = pd.read_stata(DATA / 'phase1_master.dta', convert_categoricals=False)
    e2 = pd.read_stata(DATA / 'phase3_e2_e8_vars.dta', convert_categoricals=False)[
        ['stkcd', 'year', 'persist_2yr', 'depth_ge5']
    ]
    d = m.merge(e2, on=['stkcd', 'year'], how='inner').sort_values(['stkcd', 'year']).reset_index(drop=True)

    years = np.arange(2015, 2025)
    ypos = {y: i for i, y in enumerate(years)}
    fmeta = d.groupby('stkcd').agg(
        ft=('first_treat', 'first'),
        p2=('persist_2yr', 'first'),
        d5=('depth_ge5', 'first')
    )
    firms = fmeta.index.to_numpy()
    fidx = {f: i for i, f in enumerate(firms)}
    N, T = len(firms), len(years)
    ft = fmeta['ft'].to_numpy(float)
    p2 = fmeta['p2'].to_numpy(float)
    d5 = fmeta['d5'].to_numpy(float)

    outcomes = ['TE', 'lnL_raw', 'lnY_raw', 'ln_assets', 'ln_equity', 'ln_paidin_surp',
                'ln_liab', 'Lev', 'I_ltborrow', 'finexp_liab_w', 'intexp_id_nm_w', 'Indep', 'Sep', 'RD']
    Ym = {}
    fi = d['stkcd'].map(fidx).to_numpy()
    ti = d['year'].map(ypos).to_numpy()
    for col in outcomes:
        mat = np.full((N, T), np.nan)
        mat[fi, ti] = d[col].to_numpy(float)
        Ym[col] = mat

    def simple_att_vec(mat, active_mask, W_boot):
        # Vectorized pair-balanced CS-DID (notyet control) for point estimate + all B bootstrap reps at once!
        B_n = W_boot.shape[0]
        num0, den0 = 0.0, 0.0
        numB = np.zeros(B_n)
        denB = np.zeros(B_n)
        for g in range(2016, 2025):
            gi = ypos[g]
            gm1 = gi - 1
            tr_idx = np.where(active_mask & (ft == g))[0]
            if len(tr_idx) == 0:
                continue
            for ti_p in range(gi, T):
                co_idx = np.where(active_mask & (np.isnan(ft) | (ft > years[ti_p])))[0]
                dy_tr = mat[tr_idx, ti_p] - mat[tr_idx, gm1]
                dy_co = mat[co_idx, ti_p] - mat[co_idx, gm1]
                ok_tr = np.isfinite(dy_tr)
                ok_co = np.isfinite(dy_co)
                if not np.any(ok_tr) or not np.any(ok_co):
                    continue
                t_i = tr_idx[ok_tr]
                c_i = co_idx[ok_co]
                vt = dy_tr[ok_tr]
                vc = dy_co[ok_co]
                n_gt = float(len(vt))
                num0 += n_gt * (vt.mean() - vc.mean())
                den0 += n_gt
                # Vectorized over B bootstrap reps
                Wt = W_boot[:, t_i]  # (B, nt)
                Wc = W_boot[:, c_i]  # (B, nc)
                st = Wt.sum(axis=1)
                sc = Wc.sum(axis=1)
                valid = (st > 0) & (sc > 0)
                if np.any(valid):
                    mt = (Wt[valid] @ vt) / st[valid]
                    mc = (Wc[valid] @ vc) / sc[valid]
                    numB[valid] += st[valid] * (mt - mc)
                    denB[valid] += st[valid]
        pt = num0 / den0 if den0 > 0 else np.nan
        arr = np.where(denB > 0, numB / denB, np.nan)
        return pt, arr

    splits = [
        ('Persist2yr_vs_Exit1', (np.isnan(ft) | (p2 == 1)), (np.isnan(ft) | (p2 == 0))),
        ('DepthGe5_vs_Lt5',     (np.isnan(ft) | (d5 == 1)), (np.isnan(ft) | (d5 == 0))),
    ]
    B = 500
    rng = np.random.default_rng(20261201)
    boot_w = rng.multinomial(N, np.ones(N) / N, size=B).astype(float)

    rows = []
    for sname, m1, m0 in splits:
        print(f'\n  --- {sname} ---')
        for col in outcomes:
            mat = Ym[col]
            a1, b1 = simple_att_vec(mat, m1, boot_w)
            a0, b0 = simple_att_vec(mat, m0, boot_w)
            diff0 = a1 - a0
            diffs = b1 - b0
            se_d = float(np.nanstd(diffs, ddof=1))
            p_d = float(2.0 * norm.sf(abs(diff0 / se_d))) if se_d > 0 else np.nan
            se1 = float(np.nanstd(b1, ddof=1))
            se0 = float(np.nanstd(b0, ddof=1))
            print(f'  {col:16s} | G1={a1:+.5f} ({se1:.5f}) | G0={a0:+.5f} ({se0:.5f}) | Diff={diff0:+.5f} (SE={se_d:.5f}, p={p_d:.4f})', flush=True)
            rows.append(dict(split=sname, var=col, att_g1=a1, se_g1=se1, att_g0=a0, se_g0=se0, diff=diff0, diff_se=se_d, diff_p=p_d))

    pd.DataFrame(rows).to_csv(OUT / 'phase3_e2_group_diff.csv', index=False)
    print(f'Saved phase3_e2_group_diff.csv in {time.time()-t0:.1f}s')


if __name__ == '__main__':
    run_e3a_honestdid()
    run_e3b_confounding()
    run_e7_pretrend_adjusted()
    run_e1_eb_clean433()
    run_e2_group_diff_tests()
    print('\nALL_PHASE3_PYTHON_TASKS_DONE')
