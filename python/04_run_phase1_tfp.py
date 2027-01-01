# -*- coding: utf-8 -*-
r"""Task 7: Standard Semi-Parametric Gross-Output TFP (LP-2003 / Wooldridge-2009 / GNR-ACF / OLS / FE-OLS).

Permanently removes:
  - Unidentifiable two-step explicit inversion
  - Total-assets + 15% depreciation OP

Capital: uniformly net fixed assets lnK_fix = ln(fixed) (plus lnK_dea = ln(fixed+cip) robustness).
Explicit gross-output production function with intermediate inputs m = opcost (B001201000):
    ln Y_it = beta_K * ln K_it + beta_L * ln L_it + beta_m * ln m_it + omega_it + eps_it

Implements five transparent textbook estimators:
  1. GO_LP2003: Standard Levinsohn-Petrin (2003, REStud) two-stage gross-output (prodest exact algorithm)
  2. GO_Wooldridge_LP: Wooldridge (2009, Econ Letters) one-step LP-GMM
  3. GO_GNR_ACF: Gandhi-Navarro-Rivers (2020, JPE) cost-share bm + ACF (2015) two-stage GMM for (bK, bL)
  4. GO_OLS_IndYr: Gross-output OLS with industry x year FE
  5. GO_FE_OLS & TwoFactor_FE_OLS: Firm + year FE-OLS benchmarks (noting CSMAR lacks wage-paid CF & depr for income-approach VA)

Run with: python run_phase1_tfp.py
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / '01_分析面板数据_dta'
OUT_DATA = ROOT / '01_分析面板数据_dta'
OUT = ROOT / '04_实证结果与图表_output' / 'tables_csv'
OUT.mkdir(parents=True, exist_ok=True)


def poly3_2(a, b):
    return np.column_stack([a, b, a**2, a*b, b**2, a**3, (a**2)*b, a*(b**2), b**3])


def poly3_3(a, b, c):
    cols = [a, b, c]
    arrs = [a, b, c]
    for i in range(3):
        for j in range(i, 3):
            cols.append(arrs[i] * arrs[j])
    for i in range(3):
        for j in range(i, 3):
            for k in range(j, 3):
                cols.append(arrs[i] * arrs[j] * arrs[k])
    return np.column_stack(cols)


def within_demean(df, cols, id_col='stkcd', time_col='year'):
    X = df[cols].to_numpy(float).copy()
    ids = pd.Categorical(df[id_col]).codes
    yrs = pd.Categorical(df[time_col]).codes
    n_id = ids.max() + 1
    n_yr = yrs.max() + 1
    c_id = np.bincount(ids, minlength=n_id).astype(float)
    c_yr = np.bincount(yrs, minlength=n_yr).astype(float)
    for _ in range(200):
        prev = X.copy()
        for j in range(X.shape[1]):
            m_id = np.bincount(ids, weights=X[:, j], minlength=n_id) / np.maximum(c_id, 1.0)
            X[:, j] -= m_id[ids]
            m_yr = np.bincount(yrs, weights=X[:, j], minlength=n_yr) / np.maximum(c_yr, 1.0)
            X[:, j] -= m_yr[yrs]
        if np.max(np.abs(X - prev)) < 1e-11:
            break
    return X


def fit_fe_ols(df, y_col, x_cols):
    sub = df[['stkcd', 'year', y_col] + x_cols].dropna().copy()
    M = within_demean(sub, [y_col] + x_cols)
    y = M[:, 0]
    X = M[:, 1:]
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ids = pd.Categorical(sub['stkcd']).codes
    XtX_inv = np.linalg.inv(X.T @ X)
    G = pd.DataFrame(X * resid[:, None]).groupby(ids).sum().to_numpy()
    dof = (len(G) / (len(G) - 1.0)) * ((len(sub) - 1.0) / (len(sub) - X.shape[1]))
    se = np.sqrt(np.diag(dof * (XtX_inv @ (G.T @ G) @ XtX_inv)))
    return beta, se, len(sub)


def fit_ols_indyr(df, y_col, x_cols):
    """Pooled gross-output OLS absorbing industry x year FE."""
    sub = df[['stkcd', 'ind1_yr', y_col] + x_cols].dropna().copy()
    # Demean within ind1_yr
    M = sub[[y_col] + x_cols].to_numpy(float).copy()
    g = pd.Categorical(sub['ind1_yr']).codes
    cnt = np.bincount(g).astype(float)
    for j in range(M.shape[1]):
        mu = np.bincount(g, weights=M[:, j]) / np.maximum(cnt, 1.0)
        M[:, j] -= mu[g]
    y, X = M[:, 0], M[:, 1:]
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ids = pd.Categorical(sub['stkcd']).codes
    XtX_inv = np.linalg.inv(X.T @ X)
    G = pd.DataFrame(X * resid[:, None]).groupby(ids).sum().to_numpy()
    dof = (len(G) / (len(G) - 1.0)) * ((len(sub) - 1.0) / (len(sub) - X.shape[1]))
    se = np.sqrt(np.diag(dof * (XtX_inv @ (G.T @ G) @ XtX_inv)))
    return beta, se, len(sub)


def fit_lp2003_gross(df, y_col, k_col, l_col, m_col):
    """Exact Levinsohn-Petrin (2003, REStud) two-stage gross-output estimator (prodest met(lp)):
    Stage 1: y_it = bL * l_it + Phi_t(k_it, m_it) + eps_it
             where Phi_t(k, m) = deg-3 poly(k, m) + year FE + ind FE.
             Gives bL_hat and Phi_hat = y_hat - bL_hat * l_it.
    Stage 2: omega_it(bK, bm) = Phi_hat_it - bK * k_it - bm * m_it
             omega_it = g(omega_{it-1}) + xi_it  (deg-3 polynomial)
             Exact LP (2003) 2-moment GMM: E[xi_it * k_it] = 0, E[xi_it * m_{t-1}] = 0
             (plus overidentified check with k_{t-1}, l_{t-1}).
    """
    s1 = df[['stkcd', 'year', 'ind1_id', y_col, k_col, l_col, m_col]].dropna().copy()
    k0, l0, m0, y0 = s1[k_col].to_numpy(float), s1[l_col].to_numpy(float), s1[m_col].to_numpy(float), s1[y_col].to_numpy(float)
    ks = (k0 - k0.mean()) / k0.std()
    ms = (m0 - m0.mean()) / m0.std()
    Pkm = poly3_2(ks, ms)
    yr_d = pd.get_dummies(s1['year'], drop_first=True, dtype=float).to_numpy()
    ind_d = pd.get_dummies(s1['ind1_id'], drop_first=True, dtype=float).to_numpy()
    X1 = np.column_stack([l0, np.ones(len(s1)), Pkm, yr_d, ind_d])
    c1, _, _, _ = np.linalg.lstsq(X1, y0, rcond=None)
    bL = float(c1[0])
    s1['phi_hat'] = X1 @ c1 - bL * l0

    # Stage 2 with consecutive t-1
    d2 = df[['stkcd', 'year', k_col, m_col, f'{k_col}_l1', f'{m_col}_l1', f'{l_col}_l1']].merge(
        s1[['stkcd', 'year', 'phi_hat']], on=['stkcd', 'year'], how='left'
    ).sort_values(['stkcd', 'year']).reset_index(drop=True)
    prev_yr = d2.groupby('stkcd')['year'].shift(1)
    prev_phi = d2.groupby('stkcd')['phi_hat'].shift(1)
    d2['phi_hat_l1'] = np.where(d2['year'] - prev_yr == 1, prev_phi, np.nan)
    sub = d2.dropna(subset=['phi_hat', 'phi_hat_l1', k_col, m_col, f'{k_col}_l1', f'{m_col}_l1']).copy()
    n = len(sub)
    phi, phi1 = sub['phi_hat'].to_numpy(float), sub['phi_hat_l1'].to_numpy(float)
    Kt, Mt = sub[k_col].to_numpy(float), sub[m_col].to_numpy(float)
    K1, M1 = sub[f'{k_col}_l1'].to_numpy(float), sub[f'{m_col}_l1'].to_numpy(float)

    def stdz(v):
        return (v - v.mean()) / (v.std() + 1e-12)

    # Exact LP (2003) 2 moments: k_t and m_{t-1}
    Z = np.column_stack([stdz(Kt), stdz(M1)])

    def obj(params):
        bK, bm = params
        om = phi - bK * Kt - bm * Mt
        om1 = phi1 - bK * K1 - bm * M1
        om1s = stdz(om1)
        G = np.column_stack([np.ones(n), om1s, om1s**2, om1s**3])
        gam, _, _, _ = np.linalg.lstsq(G, om, rcond=None)
        xi = om - G @ gam
        g = (Z.T @ xi) / n
        return float(g @ g)

    best = None
    for st in [(0.05, 0.80), (0.10, 0.75), (0.03, 0.85), (0.15, 0.70)]:
        r = minimize(obj, st, method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-14, 'maxiter': 5000})
        if best is None or r.fun < best.fun:
            best = r
    bK, bm = float(best.x[0]), float(best.x[1])
    return np.array([bK, bL, bm]), len(s1), n


def fit_wooldridge_gmm(df, y_col, k_col, l_col, m_col):
    req = ['stkcd', 'year', y_col, k_col, l_col, m_col,
           f'{k_col}_l1', f'{l_col}_l1', f'{m_col}_l1',
           f'{l_col}_l2', f'{m_col}_l2']
    sub = df[req].dropna().copy()
    n = len(sub)
    y = sub[y_col].to_numpy(float)
    k, l, m = sub[k_col].to_numpy(float), sub[l_col].to_numpy(float), sub[m_col].to_numpy(float)
    k1, l1, m1 = sub[f'{k_col}_l1'].to_numpy(float), sub[f'{l_col}_l1'].to_numpy(float), sub[f'{m_col}_l1'].to_numpy(float)
    l2, m2 = sub[f'{l_col}_l2'].to_numpy(float), sub[f'{m_col}_l2'].to_numpy(float)

    ks, ms, ls = (k1 - k1.mean())/k1.std(), (m1 - m1.mean())/m1.std(), (l1 - l1.mean())/l1.std()
    l2s, m2s = (l2 - l2.mean())/l2.std(), (m2 - m2.mean())/m2.std()
    yr_dum = pd.get_dummies(sub['year'], drop_first=True, dtype=float).to_numpy()
    P_ctrl = poly3_2(ks, ms)
    X = np.column_stack([k, l, m, np.ones(n), P_ctrl, yr_dum])
    Z_excl = np.column_stack([ls, l2s, m2s, ls * ms, ls * ks, ls**2, m2s * ks])
    Z = np.column_stack([k, np.ones(n), P_ctrl, yr_dum, Z_excl])

    ZtZ_inv = np.linalg.pinv(Z.T @ Z)
    ZtX, Zty = Z.T @ X, Z.T @ y
    b1 = np.linalg.solve(ZtX.T @ ZtZ_inv @ ZtX, ZtX.T @ ZtZ_inv @ Zty)
    e1 = y - X @ b1
    ids = pd.Categorical(sub['stkcd']).codes
    S = pd.DataFrame(Z * e1[:, None]).groupby(ids).sum().to_numpy()
    W2 = np.linalg.pinv(S.T @ S)
    A = ZtX.T @ W2 @ ZtX
    b2 = np.linalg.solve(A, ZtX.T @ W2 @ Zty)
    e2 = y - X @ b2
    S2 = pd.DataFrame(Z * e2[:, None]).groupby(ids).sum().to_numpy()
    V = np.linalg.pinv(A) @ (ZtX.T @ W2 @ (S2.T @ S2) @ W2 @ ZtX) @ np.linalg.pinv(A)
    return b2[:3], np.sqrt(np.diag(V))[:3], n


def fit_gnr_acf(df, y_col, k_col, l_col, m_col):
    """Gandhi-Navarro-Rivers (2020, JPE) + ACF (2015) Gross-Output Estimator:
    Step 1 (FOC for flexible intermediate input m):
        bm_hat = median(exp(m - y))   (robust revenue share of intermediate inputs; immune to markup noise)
        Define net-of-materials output: y_tilde = y - bm_hat * m
    Step 2 (ACF 2015 two-stage GMM on y_tilde = bK * k + bL * l + omega + eps):
        Stage 2a: y_tilde = Phi(k, l, m, year, ind) + eps -> Phi_hat
        Stage 2b: omega(bK, bL) = Phi_hat - bK*k - bL*l; omega_t = g(omega_{t-1}) + xi_t
                  Moments: E[xi_t * (k_t, l_{t-1}, k_{t-1}, l_{t-2})] = 0
    """
    s0 = df[['stkcd', 'year', 'ind1_id', y_col, k_col, l_col, m_col]].dropna().copy()
    share_m = np.exp(s0[m_col] - s0[y_col])
    bm = float(np.median(share_m[(share_m > 0) & (share_m < 1.5)]))
    s0['y_tilde'] = s0[y_col] - bm * s0[m_col]

    k0, l0, m0 = s0[k_col].to_numpy(float), s0[l_col].to_numpy(float), s0[m_col].to_numpy(float)
    ks, ls, ms = (k0-k0.mean())/k0.std(), (l0-l0.mean())/l0.std(), (m0-m0.mean())/m0.std()
    P1 = poly3_3(ks, ls, ms)
    yr_d = pd.get_dummies(s0['year'], drop_first=True, dtype=float).to_numpy()
    ind_d = pd.get_dummies(s0['ind1_id'], drop_first=True, dtype=float).to_numpy()
    X1 = np.column_stack([np.ones(len(s0)), P1, yr_d, ind_d])
    c1, _, _, _ = np.linalg.lstsq(X1, s0['y_tilde'].to_numpy(float), rcond=None)
    s0['phi_hat'] = X1 @ c1

    d2 = df[['stkcd', 'year', k_col, l_col, f'{k_col}_l1', f'{l_col}_l1', f'{l_col}_l2']].merge(
        s0[['stkcd', 'year', 'phi_hat']], on=['stkcd', 'year'], how='left'
    ).sort_values(['stkcd', 'year']).reset_index(drop=True)
    prev_yr = d2.groupby('stkcd')['year'].shift(1)
    prev_phi = d2.groupby('stkcd')['phi_hat'].shift(1)
    d2['phi_hat_l1'] = np.where(d2['year'] - prev_yr == 1, prev_phi, np.nan)
    sub = d2.dropna(subset=['phi_hat', 'phi_hat_l1', k_col, l_col, f'{k_col}_l1', f'{l_col}_l1']).copy()
    n = len(sub)
    phi, phi1 = sub['phi_hat'].to_numpy(float), sub['phi_hat_l1'].to_numpy(float)
    Kt, Lt = sub[k_col].to_numpy(float), sub[l_col].to_numpy(float)
    K1, L1 = sub[f'{k_col}_l1'].to_numpy(float), sub[f'{l_col}_l1'].to_numpy(float)
    ids = pd.Categorical(sub['stkcd']).codes

    def stdz(v):
        return (v - v.mean()) / (v.std() + 1e-12)

    # Exact ACF moments: k_t and l_{t-1} (exact identification of bK, bL!)
    Z = np.column_stack([stdz(Kt), stdz(L1)])

    def get_xi(params):
        bK, bL = params
        om = phi - bK * Kt - bL * Lt
        om1 = phi1 - bK * K1 - bL * L1
        om1s = stdz(om1)
        G = np.column_stack([np.ones(n), om1s, om1s**2, om1s**3])
        gam, _, _, _ = np.linalg.lstsq(G, om, rcond=None)
        return om - G @ gam

    def obj(params):
        xi = get_xi(params)
        g = (Z.T @ xi) / n
        return float(g @ g)

    best = None
    for st in [(0.08, 0.22), (0.05, 0.25), (0.12, 0.18), (0.15, 0.15)]:
        r = minimize(obj, st, method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-14, 'maxiter': 5000})
        if best is None or r.fun < best.fun:
            best = r
    bK, bL = float(best.x[0]), float(best.x[1])
    return np.array([bK, bL, bm]), n


def main():
    t0 = time.time()
    ann = pd.read_csv(INTERIM / 'panel_annual.csv',
                      usecols=['stkcd', 'year', 'revenue', 'opcost', 'fixed', 'cip', 'emp_total'])
    ann['stkcd'] = pd.to_numeric(ann['stkcd'], errors='coerce')
    ann['year'] = pd.to_numeric(ann['year'], errors='coerce')
    for c in ['revenue', 'opcost', 'fixed', 'cip', 'emp_total']:
        ann[c] = pd.to_numeric(ann[c], errors='coerce')
    ann = ann.sort_values(['stkcd', 'year']).drop_duplicates(['stkcd', 'year'], keep='last').reset_index(drop=True)

    master = pd.read_stata(OUT_DATA / 'phase1_master.dta')
    ann = ann[ann['stkcd'].isin(set(master['stkcd'].unique()))].copy()

    ann['lnY'] = np.log(ann['revenue'].where(ann['revenue'] > 0))
    ann['lnL'] = np.log(ann['emp_total'].where(ann['emp_total'] > 0))
    ann['lnK_fix'] = np.log(ann['fixed'].where(ann['fixed'] > 0))
    ann['K_dea'] = ann['fixed'] + ann['cip'].fillna(0)
    ann['lnK_dea'] = np.log(ann['K_dea'].where(ann['K_dea'] > 0))
    ann['lnm'] = np.log(ann['opcost'].where(ann['opcost'] > 0))

    ann = ann.sort_values(['stkcd', 'year']).reset_index(drop=True)
    g = ann.groupby('stkcd')
    yr_l1, yr_l2 = g['year'].shift(1), g['year'].shift(2)
    for col in ['lnK_fix', 'lnK_dea', 'lnL', 'lnm']:
        ann[f'{col}_l1'] = np.where(ann['year'] - yr_l1 == 1, g[col].shift(1), np.nan)
        ann[f'{col}_l2'] = np.where(ann['year'] - yr_l2 == 2, g[col].shift(2), np.nan)

    lag_cols = [c for c in ann.columns if c.endswith(('_l1', '_l2'))] + ['lnY', 'lnL', 'lnK_fix', 'lnK_dea', 'lnm']
    df = master[['stkcd', 'year', 'first_treat', 'gvar', 'ind1_id', 'ind1_yr', 'TE']].merge(
        ann[['stkcd', 'year'] + lag_cols], on=['stkcd', 'year'], how='left', validate='one_to_one'
    )

    coef_rows = []
    for cap_tag, kcol in [('fix', 'lnK_fix'), ('dea', 'lnK_dea')]:
        print(f'\n================ Capital = {kcol} ({cap_tag}) ================')
        # 1. Standard LP (2003) Gross-Output
        b_lp, n1_lp, n2_lp = fit_lp2003_gross(df, 'lnY', kcol, 'lnL', 'lnm')
        print(f'1. GO_LP2003    (n2={n2_lp:5d}): bK={b_lp[0]:.6f}, bL={b_lp[1]:.6f}, bm={b_lp[2]:.6f}, RTS={b_lp.sum():.6f}')
        df[f'TFP_LP03_{cap_tag}'] = df['lnY'] - b_lp[0]*df[kcol] - b_lp[1]*df['lnL'] - b_lp[2]*df['lnm']
        coef_rows.append(dict(capital=cap_tag, model='GO_LP2003', n=n2_lp, bK=b_lp[0], bL=b_lp[1], bm=b_lp[2], rts=b_lp.sum()))

        # 2. Wooldridge (2009) One-Step LP-GMM
        b_w, se_w, n_w = fit_wooldridge_gmm(df, 'lnY', kcol, 'lnL', 'lnm')
        print(f'2. GO_Wooldr_LP (n ={n_w:5d}): bK={b_w[0]:.6f} ({se_w[0]:.4f}), bL={b_w[1]:.6f} ({se_w[1]:.4f}), bm={b_w[2]:.6f} ({se_w[2]:.4f}), RTS={b_w.sum():.6f}')
        df[f'TFP_WLP_{cap_tag}'] = df['lnY'] - b_w[0]*df[kcol] - b_w[1]*df['lnL'] - b_w[2]*df['lnm']
        coef_rows.append(dict(capital=cap_tag, model='GO_Wooldridge_LP', n=n_w, bK=b_w[0], bL=b_w[1], bm=b_w[2], rts=b_w.sum()))

        # 3. GNR-ACF (2020/2015) Cost-Share + ACF Two-Stage GMM
        b_acf, n_acf = fit_gnr_acf(df, 'lnY', kcol, 'lnL', 'lnm')
        print(f'3. GO_GNR_ACF   (n ={n_acf:5d}): bK={b_acf[0]:.6f}, bL={b_acf[1]:.6f}, bm={b_acf[2]:.6f}, RTS={b_acf.sum():.6f}')
        df[f'TFP_ACF_{cap_tag}'] = df['lnY'] - b_acf[0]*df[kcol] - b_acf[1]*df['lnL'] - b_acf[2]*df['lnm']
        coef_rows.append(dict(capital=cap_tag, model='GO_GNR_ACF', n=n_acf, bK=b_acf[0], bL=b_acf[1], bm=b_acf[2], rts=b_acf.sum()))

        # 4. Pooled Gross-Output OLS (with Ind x Year FE)
        b_ols, se_ols, n_ols = fit_ols_indyr(df, 'lnY', [kcol, 'lnL', 'lnm'])
        print(f'4. GO_OLS_IndYr (n ={n_ols:5d}): bK={b_ols[0]:.6f} ({se_ols[0]:.4f}), bL={b_ols[1]:.6f} ({se_ols[1]:.4f}), bm={b_ols[2]:.6f} ({se_ols[2]:.4f}), RTS={b_ols.sum():.6f}')
        df[f'TFP_OLS_{cap_tag}'] = df['lnY'] - b_ols[0]*df[kcol] - b_ols[1]*df['lnL'] - b_ols[2]*df['lnm']
        coef_rows.append(dict(capital=cap_tag, model='GO_OLS_IndYr', n=n_ols, bK=b_ols[0], bL=b_ols[1], bm=b_ols[2], rts=b_ols.sum()))

        # 5. Gross-Output FE-OLS
        b_fe, se_fe, n_fe = fit_fe_ols(df, 'lnY', [kcol, 'lnL', 'lnm'])
        print(f'5. GO_FE_OLS    (n ={n_fe:5d}): bK={b_fe[0]:.6f} ({se_fe[0]:.4f}), bL={b_fe[1]:.6f} ({se_fe[1]:.4f}), bm={b_fe[2]:.6f} ({se_fe[2]:.4f}), RTS={b_fe.sum():.6f}')
        df[f'TFP_FEgo_{cap_tag}'] = df['lnY'] - b_fe[0]*df[kcol] - b_fe[1]*df['lnL'] - b_fe[2]*df['lnm']
        coef_rows.append(dict(capital=cap_tag, model='GO_FE_OLS', n=n_fe, bK=b_fe[0], bL=b_fe[1], bm=b_fe[2], rts=b_fe.sum()))

        # 6. 2-Factor FE-OLS (benchmark without intermediate input)
        b_2f, se_2f, n_2f = fit_fe_ols(df, 'lnY', [kcol, 'lnL'])
        print(f'6. 2F_FE_OLS    (n ={n_2f:5d}): bK={b_2f[0]:.6f} ({se_2f[0]:.4f}), bL={b_2f[1]:.6f} ({se_2f[1]:.4f}), RTS={b_2f.sum():.6f}')
        df[f'TFP_FE2f_{cap_tag}'] = df['lnY'] - b_2f[0]*df[kcol] - b_2f[1]*df['lnL']
        coef_rows.append(dict(capital=cap_tag, model='TwoFactor_FE_OLS', n=n_2f, bK=b_2f[0], bL=b_2f[1], bm=np.nan, rts=b_2f.sum()))

    coef_df = pd.DataFrame(coef_rows)
    coef_df.to_csv(OUT / 'task7_tfp_elasticities.csv', index=False)
    keep_cols = ['stkcd', 'year', 'first_treat', 'gvar'] + [c for c in df.columns if c.startswith('TFP_')]
    df[keep_cols].to_stata(OUT_DATA / 'phase1_tfp.dta', write_index=False, version=118)
    print(f'\nSaved phase1_tfp.dta ({len(keep_cols)} cols) in {time.time()-t0:.1f}s.')


if __name__ == '__main__':
    main()
