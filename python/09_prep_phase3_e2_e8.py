# -*- coding: utf-8 -*-
r"""Phase 3 Data Prep: E2 (Persistence & Entry-Depth Gradient) and E8 (Pure Fixed-Assets Net DEA).

Self-contained: reads ONLY 01_分析面板数据_dta/phase1_master.dta.
Outputs:
  - 01_分析面板数据_dta/phase3_e2_e8_vars.dta       (16,967 obs, merges 1:1 with phase1_master.dta)
  - 04_实证结果与图表_output/tables_csv/phase3_e8_dea_fixed_summary.csv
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
DATA = ROOT / '01_分析面板数据_dta'
OUT_CSV = ROOT / '04_实证结果与图表_output' / 'tables_csv'
OUT_CSV.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / '03_Python代码_py' / '01_原始数据清洗'))
from dea_engine import dea_envelop  # noqa: E402

MIN_CELL = 8


def _solve_cell(args):
    key, X, Y, rescale = args
    if rescale:
        sx = np.where(X.mean(axis=0) > 0, X.mean(axis=0), 1.0)
        sy = np.where(Y.mean(axis=0) > 0, Y.mean(axis=0), 1.0)
        X_s, Y_s = X / sx, Y / sy
    else:
        X_s, Y_s = X, Y
    vrs, _ = dea_envelop(X_s, Y_s, vrs=True, want_lambda=False)
    crs, _ = dea_envelop(X_s, Y_s, vrs=False, want_lambda=False)
    te = np.where(np.isfinite(crs) & (crs > 0), crs, np.nan)
    pte = np.where(np.isfinite(vrs) & (vrs > 0), vrs, np.nan)
    return key, te, pte


def run_dea_by_group(df, grp_cols, x_cols, y_col, rescale=False, max_workers=8):
    te_out = np.full(len(df), np.nan)
    pte_out = np.full(len(df), np.nan)
    valid = df[x_cols + [y_col]].notna().all(axis=1)
    for c in x_cols + [y_col]:
        valid &= (df[c] > 0)
    sub = df.loc[valid]
    tasks = []
    idx_map = {}
    for key, g in sub.groupby(grp_cols, sort=False):
        if len(g) < MIN_CELL:
            continue
        X = g[x_cols].to_numpy(dtype=float)
        Y = g[[y_col]].to_numpy(dtype=float)
        tasks.append((key, X, Y, rescale))
        idx_map[key] = g.index.to_numpy()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for key, te, pte in ex.map(_solve_cell, tasks):
            idx = idx_map[key]
            te_out[idx] = te
            pte_out[idx] = pte
    return te_out, pte_out


def main():
    t0 = time.time()
    m = pd.read_stata(DATA / 'phase1_master.dta', convert_categoricals=False).sort_values(['stkcd', 'year']).reset_index(drop=True)
    assert len(m) == 16967

    out = m[['stkcd', 'year', 'gvar', 'first_treat']].copy()

    # ---------- E2: Persistence & Entry-Depth Variables ----------
    tr = m[m['gvar'] > 0].copy()
    tr['rel_e'] = tr['year'] - tr['gvar']

    e0_df = tr[tr['rel_e'] == 0].set_index('stkcd')
    e1_df = tr[tr['rel_e'] == 1].set_index('stkcd')
    e2_df = tr[tr['rel_e'] == 2].set_index('stkcd')
    post_tr = tr[tr['rel_e'] >= 0]

    firm_ids = m['stkcd'].unique()
    fmeta = pd.DataFrame({'stkcd': firm_ids}).set_index('stkcd')
    fmeta['gvar_f'] = m.groupby('stkcd')['gvar'].first()
    fmeta['entry_share_e0'] = e0_df['SOE_share']
    fmeta['stay_e1'] = e1_df['I_SOE_1pct']
    fmeta['stay_e2'] = e2_df['I_SOE_1pct']
    fmeta['min_post_1pct'] = post_tr.groupby('stkcd')['I_SOE_1pct'].min()

    # E2a: Consecutive >=2 years (observed at e=1 and stays >=1%) vs Transient exit at e=1
    fmeta['persist_2yr'] = np.where((fmeta['gvar_f'] > 0) & (fmeta['stay_e1'] == 1), 1.0,
                           np.where((fmeta['gvar_f'] > 0) & (fmeta['stay_e1'] == 0), 0.0, np.nan))
    # E2a-strict: Never exits <1% across all observed post years (2016-2023 cohorts)
    fmeta['persist_never_exit'] = np.where((fmeta['gvar_f'] > 0) & (fmeta['gvar_f'] <= 2023) & (fmeta['min_post_1pct'] == 1), 1.0,
                                  np.where((fmeta['gvar_f'] > 0) & (fmeta['gvar_f'] <= 2023) & (fmeta['min_post_1pct'] == 0), 0.0, np.nan))
    # E2a-3yr: Consecutive e=0,1,2 all >=1%
    fmeta['persist_3yr'] = np.where((fmeta['gvar_f'] > 0) & (fmeta['stay_e1'] == 1) & (fmeta['stay_e2'] == 1), 1.0, 0.0)

    # E2b: Entry depth tiers at e=0 within 1% sample
    fmeta['depth_ge5'] = np.where((fmeta['gvar_f'] > 0) & (fmeta['entry_share_e0'] >= 5.0), 1.0,
                         np.where((fmeta['gvar_f'] > 0) & (fmeta['entry_share_e0'] < 5.0), 0.0, np.nan))
    fmeta['depth_ge3'] = np.where((fmeta['gvar_f'] > 0) & (fmeta['entry_share_e0'] >= 3.0), 1.0,
                         np.where((fmeta['gvar_f'] > 0) & (fmeta['entry_share_e0'] < 3.0), 0.0, np.nan))

    merge_cols = ['entry_share_e0', 'persist_2yr', 'persist_never_exit', 'persist_3yr', 'depth_ge5', 'depth_ge3']
    out = out.merge(fmeta[merge_cols].reset_index(), on='stkcd', how='left', validate='many_to_one')

    print('=== E2 FIRM COUNTS ===')
    ft_f = fmeta[fmeta['gvar_f'] > 0]
    print(f"  persist_2yr == 1: {int((ft_f['persist_2yr']==1).sum())}, == 0 (exit at e=1): {int((ft_f['persist_2yr']==0).sum())}")
    print(f"  persist_never_exit (2016-23) == 1: {int((ft_f['persist_never_exit']==1).sum())}, == 0: {int((ft_f['persist_never_exit']==0).sum())}")
    print(f"  persist_3yr == 1: {int((ft_f['persist_3yr']==1).sum())}")
    print(f"  depth_ge5 == 1: {int((ft_f['depth_ge5']==1).sum())}, <5%: {int((ft_f['depth_ge5']==0).sum())}")
    print(f"  depth_ge3 == 1: {int((ft_f['depth_ge3']==1).sum())}, <3%: {int((ft_f['depth_ge3']==0).sum())}")

    # ---------- E8: Pure Fixed Assets Net (excluding CIP) DEA Frontiers ----------
    print('\n=== E8: Computing Pure Fixed-Assets Net (fixed, excl. CIP) DEA Frontiers ===')
    work = m[['stkcd', 'year', 'fixed', 'L', 'Y', 'ind_csrc2_id', 'TE']].copy()
    assert (work['fixed'] > 0).all() and (work['L'] > 0).all() and (work['Y'] > 0).all()
    work['lnK_fix'] = np.log(work['fixed'].to_numpy(float))
    work['lnL_fix'] = np.log(work['L'].to_numpy(float))
    work['lnY_fix'] = np.log(work['Y'].to_numpy(float))
    out['lnK_fix'] = work['lnK_fix']

    specs = [
        ('fix_log_yr',  ['year'],                ['lnK_fix', 'lnL_fix'], 'lnY_fix', False),
        ('fix_log_ind', ['year', 'ind_csrc2_id'], ['lnK_fix', 'lnL_fix'], 'lnY_fix', False),
        ('fix_lv_yr',   ['year'],                ['fixed', 'L'],         'Y',       True),
        ('fix_lv_ind',  ['year', 'ind_csrc2_id'], ['fixed', 'L'],         'Y',       True),
    ]
    rows = []
    for tag, gcols, xcols, ycol, resc in specs:
        ts = time.time()
        te, pte = run_dea_by_group(work, gcols, xcols, ycol, rescale=resc, max_workers=8)
        out[f'TE_{tag}'] = te
        out[f'PTE_{tag}'] = pte
        corr = pd.Series(te).corr(work['TE'])
        rows.append({
            'spec': tag,
            'n_valid': int(np.isfinite(te).sum()),
            'te_mean': float(np.nanmean(te)),
            'te_sd': float(np.nanstd(te)),
            'pte_mean': float(np.nanmean(pte)),
            'corr_with_base_TE': float(corr),
        })
        print(f"  {tag:12s}: N={int(np.isfinite(te).sum())}, TE_mean={np.nanmean(te):.4f}, corr_base={corr:.4f} ({time.time()-ts:.1f}s)")

    pd.DataFrame(rows).to_csv(OUT_CSV / 'phase3_e8_dea_fixed_summary.csv', index=False)
    out.to_stata(DATA / 'phase3_e2_e8_vars.dta', write_index=False, version=118)
    print(f'Saved phase3_e2_e8_vars.dta ({out.shape}) in {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
