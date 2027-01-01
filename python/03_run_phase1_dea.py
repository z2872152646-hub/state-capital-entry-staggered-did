# -*- coding: utf-8 -*-
r"""Task 5: Complete DEA Sensitivity & Missing Log-Space Frontiers.

1. Joint monetary unit shifts applied simultaneously to (ln K, ln Y):
   - baseline c = 0 (verification: must match panel_csdid_clean TE/PTE to <1e-8)
   - c = -ln(10^3) = -6.907755  (yuan -> thousand yuan; 100% strictly positive)
   - c = -ln(10^4) = -9.210340  (yuan -> 10k yuan / 万元; 100% strictly positive)
   - c = -ln(10^6) = -13.815511 (yuan -> million yuan / 百万元; drops 7 non-positive obs)
   - c = -4, -8, +8 jointly on (ln K, ln Y) for direct comparison with lnY-only shifts (-4, -8, +8)
2. Missing Log-Space Frontiers (completing 2x3 matrix):
   - Log inputs — Industry x Year (firm-filled CSRC 2-char industry, fixes 2023-24 blank bug)
   - Log inputs — Industry x Year (raw industry1[:2], apples-to-apples with run_dea_levels.py)
   - Log inputs — Size quintile x Year (5 asset quintiles per year, exact match to run_dea_levels.py)
   - Bonus check: Raw Levels — Industry x Year (firm-filled CSRC 2-char industry)

Run with: python run_phase1_dea.py
"""
import sys
import time
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / '01_分析面板数据_dta'
OUT_DATA = ROOT / '01_分析面板数据_dta'
OUT = ROOT / '04_实证结果与图表_output' / 'tables_csv'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / '03_Python代码_py' / '01_原始数据清洗'))
from dea_engine import dea_envelop, TOL  # noqa: E402

MIN_CELL = 8


def _solve_cell(args):
    key, X, Y, rescale = args
    if rescale:
        sx = np.where(X.mean(axis=0) > 0, X.mean(axis=0), 1.0)
        sy = np.where(Y.mean(axis=0) > 0, Y.mean(axis=0), 1.0)
        Xs, Ys = X / sx, Y / sy
    else:
        Xs, Ys = X, Y
    th_v, _ = dea_envelop(Xs, Ys, vrs=True, want_lambda=False)
    th_c, _ = dea_envelop(Xs, Ys, vrs=False, want_lambda=False)
    with np.errstate(divide='ignore', invalid='ignore'):
        se = np.where(th_v > TOL, th_c / th_v, np.nan)
    return key, th_v, th_c, se


def build_cells(d, mode):
    cells = {}
    if mode == 'year':
        for y, sub in d.groupby('year'):
            cells[(str(int(y)),)] = list(sub.index)
    elif mode == 'size_year':
        sz = d.groupby('year')['assets'].transform(
            lambda s: pd.qcut(s.rank(method='first'), 5, labels=False, duplicates='drop')
        )
        for (y, q), sub in d.groupby([d['year'], sz]):
            cells[(f'S{int(q)}', str(int(y)))] = list(sub.index)
    elif mode == 'ind_year_raw':
        ind = d['industry1'].astype(str).str.strip().str[:2]
        for (iv, y), sub in d.groupby([ind, d['year']]):
            cells[(str(iv), str(int(y)))] = list(sub.index)
    elif mode == 'ind_year_fill':
        ind = d['ind_csrc2_fill'].astype(str)
        for (iv, y), sub in d.groupby([ind, d['year']]):
            cells[(str(iv), str(int(y)))] = list(sub.index)
    else:
        raise ValueError(mode)

    out, small = {}, {}
    for k, rows in cells.items():
        if len(rows) >= MIN_CELL:
            out[k] = rows
        else:
            small.setdefault(str(k[-1]), []).extend(rows)
    for y, rows in small.items():
        if len(rows) >= MIN_CELL:
            out[('SMALL', y)] = rows
        else:
            cand = [k for k in out if str(k[-1]) == y]
            if cand:
                kmax = max(cand, key=lambda k: len(out[k]))
                out[kmax] = out[kmax] + rows
    return out


def run_spec(d, X_all, Y_all, mode, tag, rescale=False, valid_mask=None):
    t0 = time.time()
    n = len(d)
    if valid_mask is None:
        valid_mask = np.ones(n, dtype=bool)
    sub_idx = np.where(valid_mask)[0]
    d_sub = d.iloc[sub_idx].reset_index(drop=True)
    X_sub = X_all[sub_idx]
    Y_sub = Y_all[sub_idx]
    assert np.all(X_sub > 0) and np.all(Y_sub > 0), f'{tag}: non-positive inputs/outputs!'

    cells = build_cells(d_sub, mode)
    jobs = [(k, X_sub[rows], Y_sub[rows], rescale) for k, rows in cells.items()]
    pte_s = np.full(len(d_sub), np.nan)
    te_s = np.full(len(d_sub), np.nan)
    se_s = np.full(len(d_sub), np.nan)
    with ProcessPoolExecutor(max_workers=min(len(jobs), 12)) as ex:
        for k, tv, tc, sc in ex.map(_solve_cell, jobs):
            rows = np.asarray(cells[k])
            pte_s[rows], te_s[rows], se_s[rows] = tv, tc, sc

    pte = np.full(n, np.nan)
    te = np.full(n, np.nan)
    se = np.full(n, np.nan)
    pte[sub_idx], te[sub_idx], se[sub_idx] = pte_s, te_s, se_s
    print(f'[{tag:18s}] N={len(d_sub):5d} cells={len(jobs):3d} TE_mean={np.nanmean(te):.6f} '
          f'PTE_mean={np.nanmean(pte):.6f} ({time.time()-t0:.1f}s)', flush=True)
    return te, pte, se


def main():
    t_start = time.time()
    # Exact same 20,779 DEA panel as run_dea_fast.py & run_dea_levels.py
    d = pd.read_stata(INTERIM / 'panel_day1.dta')
    d = d[(d['L'] > 0) & (d['K'] > 0) & (d['Y'] > 0)].sort_values(['stkcd', 'year']).reset_index(drop=True)
    assert len(d) == 20779, f'Expected 20779, got {len(d)}'

    # Firm-level industry fill (matching prep_phase1_data.py)
    ann_ind = pd.read_csv(INTERIM / 'panel_annual.csv', usecols=['stkcd', 'year', 'industry1'])
    ann_ind['stkcd'] = pd.to_numeric(ann_ind['stkcd'], errors='coerce')
    ann_ind['ind_clean'] = ann_ind['industry1'].astype(str).str.strip().replace({'': np.nan, 'nan': np.nan, 'None': np.nan})
    firm_ind_map = ann_ind.dropna(subset=['ind_clean']).sort_values(['stkcd', 'year']).groupby('stkcd')['ind_clean'].last()
    d['_ind_tmp'] = d['industry1'].astype(str).str.strip().replace({'': np.nan, 'nan': np.nan, 'None': np.nan})
    d['_ind_fill'] = d.groupby('stkcd')['_ind_tmp'].transform(lambda s: s.ffill().bfill())
    d['_ind_fill'] = d['_ind_fill'].fillna(d['stkcd'].map(firm_ind_map)).fillna('UNK')
    d['ind_csrc2_fill'] = np.where(d['_ind_fill'] == 'UNK', 'UNK', d['_ind_fill'].str[:2])

    lnL = np.log(d['L'].to_numpy(float))
    lnK = np.log(d['K'].to_numpy(float))
    lnY = np.log(d['Y'].to_numpy(float))
    L_raw = d['L'].to_numpy(float)
    K_raw = d['K'].to_numpy(float)
    Y_raw = d['Y'].to_numpy(float)

    res = d[['stkcd', 'year']].copy()

    # 0. Baseline verification (c=0)
    te0, pte0, se0 = run_spec(d, np.column_stack([lnL, lnK]), lnY[:, None], 'year', 'log_base0')
    max_te_err = float(np.nanmax(np.abs(te0 - d['TE'].to_numpy(float))))
    max_pte_err = float(np.nanmax(np.abs(pte0 - d['PTE'].to_numpy(float))))
    print(f'Baseline reproduction error: max|TE-TE0|={max_te_err:.2e}, max|PTE-PTE0|={max_pte_err:.2e}', flush=True)
    assert max_te_err < 1e-7 and max_pte_err < 1e-7, 'DEA baseline mismatch!'
    res['TE_base0'] = te0
    res['PTE_base0'] = pte0

    # 1. Joint monetary unit shifts: (lnK + c, lnY + c) simultaneously!
    joint_shifts = [
        ('j_k3', -np.log(1e3)),   # yuan -> 1,000 yuan (-6.907755), 100% pos
        ('j_w4', -np.log(1e4)),   # yuan -> 10,000 yuan / 万元 (-9.210340), 100% pos
        ('j_m6', -np.log(1e6)),   # yuan -> 1,000,000 yuan / 百万元 (-13.815511), drops 7 obs
        ('j_m4', -4.0),           # direct comparison to lnY-only -4
        ('j_m8', -8.0),           # direct comparison to lnY-only -8
        ('j_p8', +8.0),           # direct comparison to lnY-only +8
    ]
    for tag, c in joint_shifts:
        X_s = np.column_stack([lnL, lnK + c])
        Y_s = (lnY + c)[:, None]
        mask = (X_s[:, 0] > 0) & (X_s[:, 1] > 0) & (Y_s[:, 0] > 0)
        if not np.all(mask):
            print(f'  [{tag}] dropping {(~mask).sum()} non-positive obs after shift c={c:.6f}', flush=True)
        te, pte, _ = run_spec(d, X_s, Y_s, 'year', tag, valid_mask=mask)
        res[f'TE_{tag}'] = te
        res[f'PTE_{tag}'] = pte

    # 1b. Also lnY-only shift for yuan -> 10,000 yuan (-9.210340) for direct apples-to-apples comparison
    c_w4 = -np.log(1e4)
    te_yw4, pte_yw4, _ = run_spec(d, np.column_stack([lnL, lnK]), (lnY + c_w4)[:, None], 'year', 'yonly_w4')
    res['TE_yonly_w4'] = te_yw4
    res['PTE_yonly_w4'] = pte_yw4

    # 2. Missing Log-Space Frontiers
    X_log = np.column_stack([lnL, lnK])
    Y_log = lnY[:, None]

    te_li, pte_li, se_li = run_spec(d, X_log, Y_log, 'ind_year_fill', 'log_ind_fill')
    res['TE_log_ind'], res['PTE_log_ind'], res['SE_log_ind'] = te_li, pte_li, se_li

    te_lir, pte_lir, se_lir = run_spec(d, X_log, Y_log, 'ind_year_raw', 'log_ind_raw')
    res['TE_log_indraw'], res['PTE_log_indraw'], res['SE_log_indraw'] = te_lir, pte_lir, se_lir

    te_lsz, pte_lsz, se_lsz = run_spec(d, X_log, Y_log, 'size_year', 'log_sz')
    res['TE_log_sz'], res['PTE_log_sz'], res['SE_log_sz'] = te_lsz, pte_lsz, se_lsz

    # Bonus: Raw Levels — Industry x Year with firm-filled industry (fixes 2023-24 blank industry)
    X_lvl = np.column_stack([L_raw, K_raw])
    Y_lvl = Y_raw[:, None]
    te_lvif, pte_lvif, se_lvif = run_spec(d, X_lvl, Y_lvl, 'ind_year_fill', 'lv_ind_fill', rescale=True)
    res['TE_lv_indfill'], res['PTE_lv_indfill'], res['SE_lv_indfill'] = te_lvif, pte_lvif, se_lvif

    # Restrict to clean 16,967 sample and save
    clean = pd.read_stata(INTERIM / 'panel_csdid_clean.dta')[['stkcd', 'year', 'TE', 'PTE', 'first_treat']]
    out_df = clean.merge(res, on=['stkcd', 'year'], how='left', validate='one_to_one')
    # Also merge existing yshift cols for complete comparison in Stata
    ys = pd.read_stata(INTERIM / 'panel_dea_yshift.dta')[['stkcd', 'year', 'TE_m4', 'PTE_m4', 'TE_m8', 'PTE_m8', 'TE_p8', 'PTE_p8']]
    out_df = out_df.merge(ys, on=['stkcd', 'year'], how='left', validate='one_to_one')
    out_df['gvar'] = out_df['first_treat'].fillna(0).astype(float)

    # Summary stats and correlations with baseline TE
    summary_rows = []
    for col in [c for c in out_df.columns if c.startswith(('TE_', 'PTE_'))]:
        s = out_df[col]
        summary_rows.append(dict(
            var=col, n=int(s.notna().sum()), mean=float(s.mean()), sd=float(s.std()),
            corr_TE=float(s.corr(out_df['TE'])), corr_PTE=float(s.corr(out_df['PTE']))
        ))
    pd.DataFrame(summary_rows).to_csv(OUT / 'task5_dea_summary.csv', index=False)
    out_df.to_stata(OUT_DATA / 'phase1_dea.dta', write_index=False, version=118)
    print(f'\nSaved phase1_dea.dta ({out_df.shape}) in {time.time()-t_start:.1f}s total.')
    print(pd.DataFrame(summary_rows).round(6).to_string(index=False))


if __name__ == '__main__':
    main()
