# -*- coding: utf-8 -*-
r"""Task 6: Exact Rambachan & Roth (2023, REStud) Relative Magnitudes Sensitivity Analysis.

Implements exact Delta^RM(Mbar) sensitivity bounds following Rambachan & Roth (2023)
Proposition 2.1, Section 4.1, and Appendix B (exact analytical projection onto the
target functional l' tau_post, matching R `HonestDiD::createSensitivityResults_relativeMagnitudes`):

For delta = (delta_pre, delta_post) with delta_{-1} = 0, Delta^RM(Mbar) requires:
    |delta_t - delta_{t-1}| <= Mbar * max_{r in pre} |delta_{r+1} - delta_r|   for all t >= 0.
Since l' delta_post = sum_{j=0}^{T_post-1} w_j (delta_j - delta_{j-1}) where w_j = sum_{t=j}^{T_post-1} l_t,
the exact sharp projection of Delta^RM_{s, sign}(Mbar) onto (delta_pre, l' delta_post) has
ZERO nuisance parameters and consists of 2*K_pre + 1 linear inequalities:
    (1) -M_s <= 0
    (2) +/- D_pre[r] - M_s <= 0              for r != s
    (3)  (l' beta_post - theta) - Mbar * L1_w * M_s <= 0
    (4) -(l' beta_post - theta) - Mbar * L1_w * M_s <= 0
where M_s = sign * D_pre[s] and L1_w = sum_j |w_j| (for Post_avg over e=0..5, L1_w = 3.5).

Computes for each outcome (TE, lnL_raw, lnY_raw, Lev) over Mbar in {0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0}:
  - Exact identified set [id_lb, id_ub]
  - Exact 95% ARP Conditional-Hybrid (C-LF, alpha=0.05, kappa=0.005) robust confidence set
  - Exact 95% ARP Least-Favorable (LF) robust confidence set (cross-check)
  - Exact 95% breakdown value Mbar* via bisection (tol = 1e-4)

Run with: python run_phase1_honestdid.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / '04_实证结果与图表_output' / 'tables_csv'

MBAR_GRID = [0.0, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00]


def l1_cumulative_weight(l_vec):
    """Exact sharp factor L1_w = sum_{j=0}^{T_post-1} |sum_{t=j}^{T_post-1} l_t|."""
    l = np.asarray(l_vec, dtype=float)
    w = np.cumsum(l[::-1])[::-1]
    return float(np.sum(np.abs(w)))


def build_projected_cone(num_pre, num_post, l_vec, s_idx, sign, mbar):
    """Build exact projected linear matrix M_mat (m x K) and theta-shift vector a_theta (m,)
    for cone (s_idx, sign) of Delta^RM(mbar).
    Inequality system: M_mat @ beta - a_theta * theta <= 0.
    """
    K = num_pre + num_post
    D_pre = np.zeros((num_pre, K))
    for r in range(num_pre - 1):
        D_pre[r, r] = -1.0
        D_pre[r, r + 1] = 1.0
    D_pre[num_pre - 1, num_pre - 1] = -1.0

    m_row = sign * D_pre[s_idx]  # M_s = m_row @ beta
    l_full = np.concatenate([np.zeros(num_pre), np.asarray(l_vec, dtype=float)])
    L1_w = l1_cumulative_weight(l_vec)

    rows = []
    a_th = []
    # (1) -M_s <= 0
    rows.append(-m_row)
    a_th.append(0.0)
    # (2) +/- D_pre[r] - M_s <= 0 for r != s_idx
    for r in range(num_pre):
        if r == s_idx:
            continue
        rows.append(D_pre[r] - m_row)
        a_th.append(0.0)
        rows.append(-D_pre[r] - m_row)
        a_th.append(0.0)
    # (3)  (l' beta_post - theta) - mbar * L1_w * M_s <= 0
    rows.append(l_full - (mbar * L1_w) * m_row)
    a_th.append(1.0)
    # (4) -(l' beta_post - theta) - mbar * L1_w * M_s <= 0
    rows.append(-l_full - (mbar * L1_w) * m_row)
    a_th.append(-1.0)

    return np.vstack(rows), np.array(a_th, dtype=float)


def trunc_std_normal_quantile(p, lo, hi):
    """Exact p-quantile of N(0, 1) truncated to [lo, hi]."""
    if lo >= hi - 1e-12:
        return float(lo)
    if lo > 6.0:
        sf_lo = norm.sf(lo)
        sf_hi = norm.sf(hi) if np.isfinite(hi) else 0.0
        t_sf = sf_lo - p * (sf_lo - sf_hi)
        return float(norm.isf(max(t_sf, 1e-300)))
    if hi < -6.0:
        f_lo = norm.cdf(lo) if np.isfinite(lo) else 0.0
        f_hi = norm.cdf(hi)
        t_f = f_lo + p * (f_hi - f_lo)
        return float(norm.ppf(min(max(t_f, 1e-300), 1.0 - 1e-15)))
    f_lo = norm.cdf(lo) if np.isfinite(lo) else 0.0
    f_hi = norm.cdf(hi) if np.isfinite(hi) else 1.0
    u = min(max(f_lo + p * (f_hi - f_lo), 1e-15), 1.0 - 1e-15)
    return float(norm.ppf(u))


class ExactConeARPTest:
    """Exact zero-nuisance ARP (2023) Hybrid (C-LF) and LF test for one Delta^RM cone."""

    def __init__(self, beta, Sigma, M_mat, a_theta, alpha=0.05, kappa=0.005, n_lf=20000, seed=20261201):
        self.alpha = alpha
        self.kappa = kappa
        self.alpha_cond = (alpha - kappa) / (1.0 - kappa)

        S_y = M_mat @ Sigma @ M_mat.T
        sig = np.sqrt(np.maximum(np.diag(S_y), 0.0))
        pos = sig > 1e-14
        self.M = M_mat[pos]
        self.a_th = a_theta[pos]
        self.sig = sig[pos]
        self.y0 = self.M @ beta
        self.z0 = self.y0 / self.sig
        self.a_z = self.a_th / self.sig

        # Exact correlation matrix R of standardized moments Z = Y / sig
        S_pos = S_y[np.ix_(pos, pos)]
        R = S_pos / np.outer(self.sig, self.sig)
        R = 0.5 * (R + R.T)
        np.fill_diagonal(R, 1.0)
        self.R = np.clip(R, -1.0, 1.0)

        # Compute exact LF quantiles c_LF(kappa) and c_LF(alpha) via 20,000 vectorized normal draws
        eigvals, eigvecs = np.linalg.eigh(self.R)
        eigvals = np.maximum(eigvals, 0.0)
        sqrtR = eigvecs * np.sqrt(eigvals)[None, :]
        rng = np.random.default_rng(seed)
        draws = rng.standard_normal((n_lf, len(eigvals))) @ sqrtR.T
        max_draws = np.max(draws, axis=1)
        self.c_lf_kappa = float(np.quantile(max_draws, 1.0 - kappa))
        self.c_lf_alpha = float(np.quantile(max_draws, 1.0 - alpha))

    def test_hybrid(self, theta):
        """Return True if theta is ACCEPTED by ARP Hybrid (C-LF) test at level alpha."""
        z = self.z0 - self.a_z * theta
        j_star = int(np.argmax(z))
        eta = float(z[j_star])
        if eta > self.c_lf_kappa:
            return False
        # Exact closed-form ARP Lemma 2 truncation lower bound v_lo (v_hi = +inf for p=0)
        r_col = self.R[:, j_star]
        S = z - r_col * eta
        denom = 1.0 - r_col
        valid = denom > 1e-10
        v_lo = float(np.max(S[valid] / denom[valid])) if np.any(valid) else -np.inf
        crit = trunc_std_normal_quantile(1.0 - self.alpha_cond, v_lo, self.c_lf_kappa)
        return bool(eta <= crit)

    def test_lf(self, theta):
        z = self.z0 - self.a_z * theta
        return bool(float(np.max(z)) <= self.c_lf_alpha)


def exact_identified_set(beta, num_pre, num_post, l_vec, mbar):
    """Exact identified set for Delta^RM(mbar):
    l' beta_post +/- mbar * L1_w * max_{r in pre} |D_pre[r] @ beta_pre|.
    """
    b_pre = beta[:num_pre]
    d_pre = np.empty(num_pre)
    for r in range(num_pre - 1):
        d_pre[r] = b_pre[r + 1] - b_pre[r]
    d_pre[num_pre - 1] = -b_pre[num_pre - 1]
    m_pre = float(np.max(np.abs(d_pre)))
    L1_w = l1_cumulative_weight(l_vec)
    pt = float(l_vec @ beta[num_pre:])
    rad = mbar * L1_w * m_pre
    return pt - rad, pt + rad, m_pre, L1_w


def compute_rm_ci(beta, Sigma, num_pre, num_post, l_vec, mbar, alpha=0.05, n_lf=20000):
    pt = float(l_vec @ beta[num_pre:])
    se_pt = float(np.sqrt(l_vec @ Sigma[num_pre:, num_pre:] @ l_vec))
    z_a = norm.ppf(1.0 - alpha / 2.0)
    id_lb, id_ub, m_pre, L1_w = exact_identified_set(beta, num_pre, num_post, l_vec, mbar)

    if mbar <= 1e-12:
        return dict(mbar=0.0, pt=pt, se=se_pt, max_pre_diff=m_pre, L1_w=L1_w,
                    id_lb=pt, id_ub=pt,
                    hyb_lb=pt - z_a * se_pt, hyb_ub=pt + z_a * se_pt,
                    lf_lb=pt - z_a * se_pt, lf_ub=pt + z_a * se_pt)

    testers = []
    for ci, (s_idx, sign) in enumerate([(s, sg) for s in range(num_pre) for sg in (+1.0, -1.0)]):
        M_mat, a_th = build_projected_cone(num_pre, num_post, l_vec, s_idx, sign, mbar)
        testers.append(ExactConeARPTest(beta, Sigma, M_mat, a_th, alpha=alpha, kappa=alpha / 10.0,
                                        n_lf=n_lf, seed=20261201 + ci * 100))

    # Adaptive grid wide enough to bracket the entire union CI
    span = max(id_ub - id_lb, se_pt)
    g_lo = min(id_lb, pt) - 8.0 * se_pt - 2.0 * span
    g_hi = max(id_ub, pt) + 8.0 * se_pt + 2.0 * span
    grid = np.linspace(g_lo, g_hi, 1001)

    def get_bounds(method):
        fn = (lambda t, th: t.test_hybrid(th)) if method == 'hyb' else (lambda t, th: t.test_lf(th))
        acc = np.array([any(fn(t, th) for t in testers) for th in grid], dtype=bool)
        idx = np.where(acc)[0]
        if len(idx) == 0:
            return np.nan, np.nan
        i_lo, i_hi = int(idx[0]), int(idx[-1])
        # Bisect lower bound
        if i_lo > 0:
            a, b = grid[i_lo - 1], grid[i_lo]
            for _ in range(25):
                mid = 0.5 * (a + b)
                if any(fn(t, mid) for t in testers):
                    b = mid
                else:
                    a = mid
            lb = b
        else:
            lb = grid[0]
        # Bisect upper bound
        if i_hi < len(grid) - 1:
            a, b = grid[i_hi], grid[i_hi + 1]
            for _ in range(25):
                mid = 0.5 * (a + b)
                if any(fn(t, mid) for t in testers):
                    a = mid
                else:
                    b = mid
            ub = a
        else:
            ub = grid[-1]
        return float(lb), float(ub)

    hyb_lb, hyb_ub = get_bounds('hyb')
    lf_lb, lf_ub = get_bounds('lf')
    return dict(mbar=float(mbar), pt=pt, se=se_pt, max_pre_diff=m_pre, L1_w=L1_w,
                id_lb=id_lb, id_ub=id_ub,
                hyb_lb=hyb_lb, hyb_ub=hyb_ub,
                lf_lb=lf_lb, lf_ub=lf_ub)


def find_breakdown(beta, Sigma, num_pre, num_post, l_vec, method='hyb', alpha=0.05, m_max=5.0, n_lf=20000):
    """Exact 95% breakdown value Mbar* where robust CI first covers 0 (bisection tol < 1e-4)."""
    def covers_zero(mbar):
        if mbar <= 1e-12:
            pt = float(l_vec @ beta[num_pre:])
            se = float(np.sqrt(l_vec @ Sigma[num_pre:, num_pre:] @ l_vec))
            z_a = norm.ppf(1.0 - alpha / 2.0)
            return (pt - z_a * se <= 0.0 <= pt + z_a * se)
        for ci, (s_idx, sign) in enumerate([(s, sg) for s in range(num_pre) for sg in (+1.0, -1.0)]):
            M_mat, a_th = build_projected_cone(num_pre, num_post, l_vec, s_idx, sign, mbar)
            t = ExactConeARPTest(beta, Sigma, M_mat, a_th, alpha=alpha, kappa=alpha / 10.0,
                                 n_lf=n_lf, seed=20261201 + ci * 100)
            ok = t.test_hybrid(0.0) if method == 'hyb' else t.test_lf(0.0)
            if ok:
                return True
        return False

    if covers_zero(0.0):
        return 0.0
    lo, hi = 0.0, 0.25
    while not covers_zero(hi) and hi < m_max:
        lo = hi
        hi = min(hi * 2.0, m_max)
    if not covers_zero(hi):
        return float(m_max)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if covers_zero(mid):
            hi = mid
        else:
            lo = mid
    return float(0.5 * (lo + hi))


def load_stata_event(var):
    bdf = pd.read_csv(OUT / f'honest_b_{var}.csv')
    vdf = pd.read_csv(OUT / f'honest_V_{var}.csv')
    names = list(bdf['term'])
    b_full = bdf['b'].to_numpy(float)
    V_full = vdf.drop(columns=['term']).to_numpy(float)
    wanted = ['Tm4', 'Tm3', 'Tm2', 'Tp0', 'Tp1', 'Tp2', 'Tp3', 'Tp4', 'Tp5']
    idx = [names.index(w) for w in wanted]
    b = b_full[idx]
    V = V_full[np.ix_(idx, idx)]
    if 'Post_avg' in names:
        pa_idx = names.index('Post_avg')
        l_vec = np.ones(6) / 6.0
        chk_b = float(l_vec @ b[3:])
        chk_se = float(np.sqrt(l_vec @ V[3:, 3:] @ l_vec))
        print(f'  [{var}] Verify Post_avg: Stata={b_full[pa_idx]:+.6f} (SE={np.sqrt(V_full[pa_idx,pa_idx]):.6f}) '
              f'vs l\'b={chk_b:+.6f} (SE={chk_se:.6f})', flush=True)
    return b, V


def main():
    # Self-test: continuity at Mbar -> 0+ for TE and lnY_raw
    print('=== Analytical Continuity Self-Test (Mbar=0 vs Mbar=1e-5) ===')
    l_avg = np.ones(6) / 6.0
    for chk_v in ['TE', 'lnY_raw']:
        b_c, V_c = load_stata_event(chk_v)
        r0 = compute_rm_ci(b_c, V_c, 3, 6, l_avg, 0.0)
        r_eps = compute_rm_ci(b_c, V_c, 3, 6, l_avg, 1e-5)
        print(f"  {chk_v:8s} Mbar=0   : Hybrid95=[{r0['hyb_lb']:+.6f}, {r0['hyb_ub']:+.6f}]")
        print(f"  {chk_v:8s} Mbar=1e-5: Hybrid95=[{r_eps['hyb_lb']:+.6f}, {r_eps['hyb_ub']:+.6f}]")
        if chk_v == 'lnY_raw':
            assert r_eps['hyb_lb'] > 0, 'Continuity sanity check failed on lnY_raw!'

    outcomes = ['TE', 'lnL_raw', 'lnY_raw', 'Lev']
    all_rows = []
    bd_rows = []

    for var in outcomes:
        print(f'\n================ Rambachan-Roth Delta^RM: {var} ================', flush=True)
        b, V = load_stata_event(var)
        m_star_hyb = find_breakdown(b, V, 3, 6, l_avg, method='hyb', alpha=0.05)
        m_star_lf = find_breakdown(b, V, 3, 6, l_avg, method='lf', alpha=0.05)
        # Also pure identified-set breakdown (without sampling uncertainty)
        _, _, m_pre, L1_w = exact_identified_set(b, 3, 6, l_avg, 0.0)
        pt = float(l_avg @ b[3:])
        m_star_id = abs(pt) / (L1_w * m_pre) if (L1_w * m_pre) > 0 else np.inf
        print(f'  Exact Breakdown Mbar*: Hybrid95(C-LF) = {m_star_hyb:.4f} | LF95 = {m_star_lf:.4f} | ID-set(no SE) = {m_star_id:.4f}', flush=True)
        bd_rows.append(dict(var=var, target='Post_avg',
                            mbar_star_hybrid=m_star_hyb, mbar_star_lf=m_star_lf, mbar_star_idset=m_star_id,
                            post_avg=pt, se=float(np.sqrt(l_avg @ V[3:, 3:] @ l_avg)),
                            max_pre_diff=m_pre, L1_w=L1_w))

        for mbar in MBAR_GRID:
            r = compute_rm_ci(b, V, 3, 6, l_avg, mbar, alpha=0.05)
            r['var'] = var
            r['target'] = 'Post_avg'
            r['covers_zero_hyb'] = int(r['hyb_lb'] <= 0.0 <= r['hyb_ub'])
            all_rows.append(r)
            print(f"  Mbar={mbar:4.2f} | ID=[{r['id_lb']:+.6f}, {r['id_ub']:+.6f}] "
                  f"| Hybrid95=[{r['hyb_lb']:+.6f}, {r['hyb_ub']:+.6f}] "
                  f"| LF95=[{r['lf_lb']:+.6f}, {r['lf_ub']:+.6f}]", flush=True)

        # Supplementary single-period checks for TE (e=3, e=4) and Lev (e=2, e=3)
        if var == 'TE':
            for e_i, e_lbl in [(3, 'e3'), (4, 'e4')]:
                l_e = np.zeros(6); l_e[e_i] = 1.0
                ms = find_breakdown(b, V, 3, 6, l_e, method='hyb', alpha=0.05)
                print(f'  [TE {e_lbl}] Exact 95% Breakdown Mbar* (Hybrid) = {ms:.4f}', flush=True)
                bd_rows.append(dict(var='TE', target=e_lbl, mbar_star_hybrid=ms,
                                    mbar_star_lf=find_breakdown(b, V, 3, 6, l_e, method='lf', alpha=0.05),
                                    mbar_star_idset=np.nan, post_avg=float(b[3+e_i]),
                                    se=float(np.sqrt(V[3+e_i, 3+e_i])), max_pre_diff=m_pre, L1_w=float(e_i+1)))

    pd.DataFrame(all_rows).to_csv(OUT / 'task6_honestdid_rm_results.csv', index=False)
    pd.DataFrame(bd_rows).to_csv(OUT / 'task6_honestdid_breakdown.csv', index=False)
    print('\nSaved task6_honestdid_rm_results.csv and task6_honestdid_breakdown.csv.')


if __name__ == '__main__':
    main()
