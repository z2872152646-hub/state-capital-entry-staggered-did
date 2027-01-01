# -*- coding: utf-8 -*-
r"""Phase 1 data preparation (read-only on original workspace files).

Outputs all new datasets into:
  01_分析面板数据_dta / 04_实证结果与图表_output\

Must be executed with Python313 (pandas 3.0.2) to read existing .cols.pkl caches.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / '01_分析面板数据_dta'
R = ROOT / '01_原始数据_CSMAR'
OUT_DATA = ROOT / '01_分析面板数据_dta'
OUT = ROOT / '04_实证结果与图表_output' / 'tables_csv'
OUT.mkdir(parents=True, exist_ok=True)


def winsor_1_99(s):
    s = pd.Series(pd.to_numeric(s, errors='coerce'))
    valid = s.dropna()
    if len(valid) == 0:
        return s
    lo, hi = valid.quantile([0.01, 0.99])
    return s.clip(lo, hi)


def main():
    print('=== 1. Loading clean 1% master panel ===')
    clean = pd.read_stata(P / 'panel_csdid_clean.dta').sort_values(['stkcd', 'year']).reset_index(drop=True)
    assert len(clean) == 16967, f'Expected 16967, got {len(clean)}'
    assert clean.stkcd.nunique() == 2829
    n_tr = clean.loc[clean.first_treat.notna(), 'stkcd'].nunique()
    n_ct = clean.loc[clean.first_treat.isna(), 'stkcd'].nunique()
    assert n_tr == 628 and n_ct == 2201, f'Expected 628/2201, got {n_tr}/{n_ct}'
    print(f'Verified base panel: N={len(clean)}, firms={clean.stkcd.nunique()}, treated={n_tr}, never={n_ct}')

    # Merge panel_day1.dta (raw K, L, Y, industry1, opcost, etc.)
    day = pd.read_stata(P / 'panel_day1.dta')
    day_cols = ['stkcd', 'year', 'L', 'K', 'Y', 'fixed', 'emp_total', 'op_revenue',
                'assets', 'equity', 'equity_par', 'liab', 'cur_liab', 'fin_exp', 'opcost', 'cash',
                'industry1', 'industry2', 'province', 'lnK', 'lnL', 'lnY', 'lnY_L']
    day_sub = day[day_cols].rename(columns={
        'lnK': 'lnK_old', 'lnL': 'lnL_old', 'lnY': 'lnY_old', 'lnY_L': 'lnYL_old',
        'assets': 'assets_day1', 'liab': 'liab_day1', 'cur_liab': 'cur_liab_day1',
        'equity': 'equity_day1', 'equity_par': 'equity_par_day1', 'fin_exp': 'fin_exp_day1',
        'opcost': 'opcost_day1'
    })
    df = clean.merge(day_sub, on=['stkcd', 'year'], how='left', validate='one_to_one')
    assert df[['K', 'L', 'Y']].notna().all().all()
    assert (df['K'] > 0).all() and (df['L'] > 0).all() and (df['Y'] > 0).all()

    # ---------- TASK 1: Exact unwinsorized & consistent log inputs/outputs ----------
    df['lnK_raw'] = np.log(df['K'])
    df['lnL_raw'] = np.log(df['L'])
    df['lnY_raw'] = np.log(df['Y'])
    df['lnYL_raw'] = df['lnY_raw'] - df['lnL_raw']
    df['lnYL_old_diff'] = df['lnY_old'] - df['lnL_old']

    print('\n=== 2. Task 1 exact identity check ===')
    print(f"max|lnYL_raw - (lnY_raw - lnL_raw)| = {(df['lnYL_raw'] - (df['lnY_raw'] - df['lnL_raw'])).abs().max():.2e}")
    print(f"old stored lnYL_old != (lnY_old - lnL_old): {(df['lnYL_old'] - df['lnYL_old_diff']).abs().gt(1e-9).sum()} obs ({(df['lnYL_old'] - df['lnYL_old_diff']).abs().gt(1e-9).mean():.4%})")
    print(f"min(lnK_raw)={df['lnK_raw'].min():.6f}, min(lnY_raw)={df['lnY_raw'].min():.6f}, min(lnL_raw)={df['lnL_raw'].min():.6f}")
    print(f"In full 20,779 DEA panel: min(lnK)={np.log(day['K']).min():.6f}, min(lnY)={np.log(day['Y']).min():.6f}, min(lnL)={np.log(day['L']).min():.6f}")
    print(f"  obs in 20,779 with lnK < 9.21034: {(np.log(day['K']) <= 9.21034037).sum()}, with lnK < 13.81551: {(np.log(day['K']) <= 13.81551056).sum()}")
    print(f"  obs in 20,779 with lnY < 9.21034: {(np.log(day['Y']) <= 9.21034037).sum()}, with lnY < 13.81551: {(np.log(day['Y']) <= 13.81551056).sum()}")

    # ---------- TASK 2: Unwinsorized Growth and exact d_lnY ----------
    ann = pd.read_csv(P / 'panel_annual.csv', usecols=['stkcd', 'year', 'revenue', 'rev_growth', 'opcost', 'sell_exp', 'admin_exp'])
    ann['stkcd'] = pd.to_numeric(ann['stkcd'], errors='coerce')
    ann['year'] = pd.to_numeric(ann['year'], errors='coerce')
    ann = ann.sort_values(['stkcd', 'year']).drop_duplicates(['stkcd', 'year'], keep='last')
    ann['prev_year_ann'] = ann.groupby('stkcd')['year'].shift(1)
    ann['prev_rev_ann'] = ann.groupby('stkcd')['revenue'].shift(1)
    ann['Growth_raw'] = pd.to_numeric(ann['rev_growth'], errors='coerce')
    # Check if rev_growth in panel_annual was computed with consecutive years or pct_change across gaps
    ann['d_lnY_from_growth'] = np.where((1.0 + ann['Growth_raw']) > 0, np.log(1.0 + ann['Growth_raw']), np.nan)
    ann['d_lnY_consec'] = np.where(
        (ann['year'] - ann['prev_year_ann'] == 1) & (ann['revenue'] > 0) & (ann['prev_rev_ann'] > 0),
        np.log(ann['revenue']) - np.log(ann['prev_rev_ann']),
        np.nan
    )
    df = df.merge(ann[['stkcd', 'year', 'Growth_raw', 'd_lnY_from_growth', 'd_lnY_consec', 'sell_exp', 'admin_exp']],
                  on=['stkcd', 'year'], how='left', validate='one_to_one')
    # Also compute within-clean-panel consecutive d_lnY
    df = df.sort_values(['stkcd', 'year']).reset_index(drop=True)
    prev_yr = df.groupby('stkcd')['year'].shift(1)
    prev_lnY = df.groupby('stkcd')['lnY_raw'].shift(1)
    df['d_lnY_panel'] = np.where(df['year'] - prev_yr == 1, df['lnY_raw'] - prev_lnY, np.nan)
    # Restricted to exact Growth non-missing sample
    df['has_Growth'] = df['Growth'].notna().astype(int)
    df['lnY_raw_gsub'] = np.where(df['Growth'].notna(), df['lnY_raw'], np.nan)
    df['d_lnY_gsub'] = np.where(df['Growth'].notna(), df['d_lnY_from_growth'], np.nan)
    df['Growth_raw_gsub'] = np.where(df['Growth'].notna(), df['Growth_raw'], np.nan)
    print('\n=== 3. Task 2 Growth / d_lnY coverage ===')
    for c in ['Growth', 'Growth_raw_gsub', 'd_lnY_gsub', 'd_lnY_consec', 'd_lnY_panel', 'lnY_raw_gsub']:
        print(f'  {c:20s}: nonmiss={df[c].notna().sum()}, mean={df[c].mean():.6f}, sd={df[c].std():.6f}')

    # ---------- TASK 3: Raw CSMAR Balance Sheet & Income Statement ----------
    print('\n=== 4. Loading raw CSMAR FS_Combas & FS_Comins ===')
    bs = pd.read_pickle(str(R / '资产负债表101336919__FS_Combas.xlsx') + '.cols.pkl')
    bs = bs[bs.Typrep.astype(str).str.strip().eq('A')].copy()
    bs['year'] = pd.to_datetime(bs.Accper, errors='coerce').dt.year
    bs['stkcd'] = pd.to_numeric(bs.Stkcd, errors='coerce')
    bs_fields = {
        'A001000000': 'bs_assets',
        'A002000000': 'bs_liab',
        'A002100000': 'bs_cur_liab',
        'A002101000': 'bs_st_borrow',
        'A002125000': 'bs_due1y_noncur',
        'A002200000': 'bs_noncur_liab',
        'A002201000': 'bs_lt_borrow',
        'A002203000': 'bs_bonds',
        'A003000000': 'bs_equity',
        'A003100000': 'bs_equity_par',
        'A003101000': 'bs_paidin',
        'A003102000': 'bs_capsurplus',
        'A002112000': 'bs_wage_payable',
    }
    for k, v in bs_fields.items():
        bs[v] = pd.to_numeric(bs[k], errors='coerce')
    bs = bs[['stkcd', 'year'] + list(bs_fields.values())].drop_duplicates(['stkcd', 'year'], keep='last')

    inc = pd.read_pickle(str(R / '利润表095733468(仅供暨南大学使用)__FS_Comins.xlsx') + '.cols.pkl')
    inc = inc[inc.Typrep.astype(str).str.strip().eq('A')].copy()
    inc['year'] = pd.to_datetime(inc.Accper, errors='coerce').dt.year
    inc['stkcd'] = pd.to_numeric(inc.Stkcd, errors='coerce')
    inc_fields = {
        'B001101000': 'is_revenue',
        'B001201000': 'is_opcost',
        'B001207000': 'is_tax',
        'B001211000': 'is_fin_exp',
        'B001211101': 'is_int_exp',
        'B001211203': 'is_int_inc',
        'B001300000': 'is_op_profit',
        'B002000000': 'is_net_profit',
    }
    for k, v in inc_fields.items():
        inc[v] = pd.to_numeric(inc[k], errors='coerce')
    inc = inc[['stkcd', 'year'] + list(inc_fields.values())].drop_duplicates(['stkcd', 'year'], keep='last')

    df = df.merge(bs, on=['stkcd', 'year'], how='left', validate='one_to_one')
    df = df.merge(inc, on=['stkcd', 'year'], how='left', validate='one_to_one')

    # Check consistency with assets_day1 / liab_day1
    print(f"max|bs_assets - assets_day1| = {(df['bs_assets'] - df['assets_day1']).abs().max():.4f}")
    print(f"max|bs_liab - liab_day1| = {(df['bs_liab'] - df['liab_day1']).abs().max():.4f}")

    # 3.1 Scale & numerator/denominator decomposition
    df['ln_assets'] = np.log(df['bs_assets'].where(df['bs_assets'] > 0))
    df['ln_equity'] = np.log(df['bs_equity'].where(df['bs_equity'] > 0))
    df['ln_equity_par'] = np.log(df['bs_equity_par'].where(df['bs_equity_par'] > 0))
    paidin_surp = df['bs_paidin'].fillna(0) + df['bs_capsurplus'].fillna(0)
    df['ln_paidin_surp'] = np.log(paidin_surp.where(paidin_surp > 0))
    df['ln_liab'] = np.log(df['bs_liab'].where(df['bs_liab'] > 0))

    # Non-current liabilities: fallback to liab - cur_liab if missing, clip at 0 before +1
    noncur_filled = df['bs_noncur_liab'].fillna(df['bs_liab'] - df['bs_cur_liab']).fillna(0).clip(lower=0)
    ltborrow_filled = df['bs_lt_borrow'].fillna(0).clip(lower=0)
    int_debt = (
        df['bs_st_borrow'].fillna(0).clip(lower=0)
        + df['bs_due1y_noncur'].fillna(0).clip(lower=0)
        + df['bs_lt_borrow'].fillna(0).clip(lower=0)
        + df['bs_bonds'].fillna(0).clip(lower=0)
    )
    df['noncur_filled'] = noncur_filled
    df['ltborrow_filled'] = ltborrow_filled
    df['interest_debt'] = int_debt

    df['ln_noncur_p1'] = np.log(noncur_filled + 1.0)
    df['ln_ltborrow_p1'] = np.log(ltborrow_filled + 1.0)
    df['ln_intdebt_p1'] = np.log(int_debt + 1.0)

    # 3.2 Extensive & full-sample margins for long-term borrowing
    df['I_ltborrow'] = (ltborrow_filled > 0).astype(float)
    df['ltb_assets_z_raw'] = ltborrow_filled / df['bs_assets']
    df['ltb_liab_z_raw'] = ltborrow_filled / df['bs_liab']
    df['ltb_assets_z_w'] = winsor_1_99(df['ltb_assets_z_raw'])
    df['ltb_liab_z_w'] = winsor_1_99(df['ltb_liab_z_raw'])

    # Non-missing intensive margins (matching original Table 5-7)
    df['ltb_assets_nm_raw'] = df['bs_lt_borrow'] / df['bs_assets']
    df['ltb_liab_nm_raw'] = df['bs_lt_borrow'] / df['bs_liab']
    # Also attach the exact stored columns from panel_debt_clean.dta for reconciliation
    pdebt = pd.read_stata(P / 'panel_debt_clean.dta')[
        ['stkcd', 'year', 'noncurrent_debt_assets', 'noncurrent_debt_share',
         'longterm_borrow_assets', 'longterm_borrow_share',
         'interest_expense_assets', 'financial_expense_assets']
    ]
    df = df.merge(pdebt, on=['stkcd', 'year'], how='left', validate='one_to_one')

    # 3.3 True financing cost stripping deleveraging denominator effect
    df['finexp_liab_raw'] = df['is_fin_exp'] / df['bs_liab']
    df['finexp_liab_w'] = winsor_1_99(df['finexp_liab_raw'])

    df['intexp_liab_nm_raw'] = df['is_int_exp'] / df['bs_liab']
    df['intexp_liab_nm_w'] = winsor_1_99(df['intexp_liab_nm_raw'])
    df['intexp_liab_z_raw'] = df['is_int_exp'].fillna(0) / df['bs_liab']
    df['intexp_liab_z_w'] = winsor_1_99(df['intexp_liab_z_raw'])

    # Interest-bearing debt denominator (restrict to interest_debt > 0)
    pos_id = int_debt > 0
    df['I_intdebt'] = pos_id.astype(float)
    df['intexp_id_nm_raw'] = np.where(pos_id, df['is_int_exp'] / int_debt, np.nan)
    df['intexp_id_nm_w'] = winsor_1_99(df['intexp_id_nm_raw'])
    df['intexp_id_z_raw'] = np.where(pos_id, df['is_int_exp'].fillna(0) / int_debt, np.nan)
    df['intexp_id_z_w'] = winsor_1_99(df['intexp_id_z_raw'])
    df['finexp_id_raw'] = np.where(pos_id, df['is_fin_exp'] / int_debt, np.nan)
    df['finexp_id_w'] = winsor_1_99(df['finexp_id_raw'])
    # Bonus: interest income / total assets and net interest / total liabilities
    df['intinc_assets_nm_w'] = winsor_1_99(df['is_int_inc'] / df['bs_assets'])
    df['intinc_assets_z_w'] = winsor_1_99(df['is_int_inc'].fillna(0) / df['bs_assets'])
    df['cash_assets_w'] = winsor_1_99(df['cash'] / df['bs_assets'])

    print('Task 3 variable coverage:')
    for c in ['ln_assets', 'ln_equity', 'ln_paidin_surp', 'ln_liab', 'ln_noncur_p1', 'ln_ltborrow_p1',
              'ln_intdebt_p1', 'I_ltborrow', 'ltb_assets_z_w', 'ltb_liab_z_w',
              'finexp_liab_w', 'intexp_liab_nm_w', 'intexp_liab_z_w', 'intexp_id_nm_w', 'intexp_id_z_w', 'finexp_id_w']:
        print(f'  {c:20s}: N={df[c].notna().sum():5d}, mean={df[c].mean():+.6f}, sd={df[c].std():.6f}')

    # ---------- TASK 4.1: Unconditional First-Stage variables ----------
    df['I_SOE_1pct'] = (df['SOE_share'] >= 1.0).astype(float)

    # ---------- TASK 4.2: Top-10 Shareholder Rank-Truncation Audit ----------
    print('\n=== 5. Task 4.2 Top-10 Shareholder Truncation Audit ===')
    sh0 = pd.read_pickle(str(R / '十大股东文件105303273(仅供暨南大学使用)__HLD_Shareholders.xlsx') + '.cols.pkl')
    sh1 = pd.read_pickle(str(R / '十大股东文件105303273(仅供暨南大学使用)__HLD_Shareholders1.xlsx') + '.cols.pkl')
    sh = pd.concat([sh0, sh1], ignore_index=True)
    sh['Reptdt'] = sh['Reptdt'].astype(str)
    sh = sh[sh['Reptdt'].str.endswith('-12-31')].copy()
    sh['year'] = sh['Reptdt'].str.slice(0, 4).astype(int)
    sh['stkcd'] = pd.to_numeric(sh['Stkcd'], errors='coerce')
    sh['hold'] = pd.to_numeric(sh['S0304a'], errors='coerce')
    sh['rank'] = pd.to_numeric(sh['S0306a'], errors='coerce')
    sh = sh.drop_duplicates(['stkcd', 'year', 'rank'])

    # Extract 10th shareholder's stake (and min stake among top-10, and count of top-10 rows)
    rank10 = sh[sh['rank'] == 10][['stkcd', 'year', 'hold']].rename(columns={'hold': 'rank10_share'})
    top10_stats = sh[sh['rank'] <= 10].groupby(['stkcd', 'year']).agg(
        min_top10_share=('hold', 'min'),
        max_rank_top10=('rank', 'max'),
        n_top10=('rank', 'count')
    ).reset_index()
    top10 = top10_stats.merge(rank10, on=['stkcd', 'year'], how='left')
    # If rank==10 missing, fall back to min_top10_share only if max_rank>=10 (report exact coverage)
    df = df.merge(top10, on=['stkcd', 'year'], how='left', validate='one_to_one')

    # Inspect the 628 treated firms in year g-1 and year g
    tr_firms = df[df['first_treat'].notna()][['stkcd', 'first_treat']].drop_duplicates().copy()
    tr_firms['g_minus_1'] = tr_firms['first_treat'].astype(int) - 1
    tr_g1 = tr_firms.merge(
        df[['stkcd', 'year', 'rank10_share', 'min_top10_share', 'n_top10', 'SOE_share']],
        left_on=['stkcd', 'g_minus_1'], right_on=['stkcd', 'year'], how='left'
    ).rename(columns={'SOE_share': 'SOE_share_gm1'})
    tr_g0 = tr_firms.merge(
        df[['stkcd', 'year', 'SOE_share', 'rank10_share']],
        left_on=['stkcd', 'first_treat'], right_on=['stkcd', 'year'], how='left'
    ).rename(columns={'SOE_share': 'SOE_share_g0', 'rank10_share': 'rank10_share_g0'})
    tr_audit = tr_g1.merge(tr_g0[['stkcd', 'SOE_share_g0', 'rank10_share_g0']], on='stkcd', how='left')

    n_with_r10 = tr_audit['rank10_share'].notna().sum()
    n_ge1 = (tr_audit['rank10_share'] >= 1.0).sum()
    n_ge1_and_below = ((tr_audit['rank10_share'] >= 1.0) & (tr_audit['SOE_share_g0'] <= tr_audit['rank10_share'])).sum()
    print(f'Treated firms: {len(tr_audit)}, with non-missing rank10_share in g-1: {n_with_r10}')
    print(f'  rank10_share(g-1) >= 1.0%: {n_ge1} ({100*n_ge1/len(tr_audit):.2f}%)')
    print(f'  rank10_share(g-1) >= 1.0% AND SOE_share(g) <= rank10_share(g-1): {n_ge1_and_below} ({100*n_ge1_and_below/len(tr_audit):.2f}%)')
    print(f'  rank10_share(g-1) quantiles: {tr_audit["rank10_share"].quantile([0.1,0.25,0.5,0.75,0.9]).to_dict()}')
    tr_audit.to_csv(OUT / 'task4_top10_truncation_audit.csv', index=False)

    suspect_ge1_ids = set(tr_audit.loc[tr_audit['rank10_share'] >= 1.0, 'stkcd'])
    suspect_strict_ids = set(tr_audit.loc[(tr_audit['rank10_share'] >= 1.0) & (tr_audit['SOE_share_g0'] <= tr_audit['rank10_share']), 'stkcd'])
    df['trunc_suspect_ge1'] = df['stkcd'].isin(suspect_ge1_ids).astype(int)
    df['trunc_suspect_strict'] = df['stkcd'].isin(suspect_strict_ids).astype(int)

    # ---------- TASK 4.3: Symmetric Non-Attrition Flags ----------
    print('\n=== 6. Task 4.3 Symmetric Non-Attrition Flags ===')
    # Treated in 2016-2019 with all 7 years e=-1..5 non-missing TE
    df['rel_e'] = np.where(df['first_treat'].notna(), df['year'] - df['first_treat'], np.nan)
    tr19 = df[df['first_treat'].isin([2016, 2017, 2018, 2019]) & df['rel_e'].between(-1, 5) & df['TE'].notna()]
    tr19_cnt = tr19.groupby('stkcd')['rel_e'].nunique()
    tr19_stay_ids = set(tr19_cnt[tr19_cnt == 7].index)

    # Controls: (a) strict 10-year continuous 2015-2024; (b) 7-year windows matching each cohort
    never_df = df[df['first_treat'].isna() & df['TE'].notna()]
    ctrl_yrs = never_df.groupby('stkcd')['year'].apply(set)
    ctrl_10yr_ids = set(ctrl_yrs[ctrl_yrs.apply(lambda s: set(range(2015, 2025)).issubset(s))].index)
    ctrl_2015_2021_ids = set(ctrl_yrs[ctrl_yrs.apply(lambda s: set(range(2015, 2022)).issubset(s))].index)
    ctrl_2016_2022_ids = set(ctrl_yrs[ctrl_yrs.apply(lambda s: set(range(2016, 2023)).issubset(s))].index)
    ctrl_2017_2023_ids = set(ctrl_yrs[ctrl_yrs.apply(lambda s: set(range(2017, 2024)).issubset(s))].index)
    ctrl_2018_2024_ids = set(ctrl_yrs[ctrl_yrs.apply(lambda s: set(range(2018, 2025)).issubset(s))].index)
    # Controls with >=7 consecutive years covering at least one of the 4 cohort windows
    ctrl_any7_ids = ctrl_2015_2021_ids | ctrl_2016_2022_ids | ctrl_2017_2023_ids | ctrl_2018_2024_ids
    print(f'Treated 2016-2019 continuous e=-1..5: {len(tr19_stay_ids)} firms')
    print(f'Never-treated continuous 2015-2024 (all 10 yrs): {len(ctrl_10yr_ids)} firms')
    print(f'Never-treated continuous by cohort window: 15-21={len(ctrl_2015_2021_ids)}, 16-22={len(ctrl_2016_2022_ids)}, 17-23={len(ctrl_2017_2023_ids)}, 18-24={len(ctrl_2018_2024_ids)}, union={len(ctrl_any7_ids)}')
    df['sym_tr19_stay'] = df['stkcd'].isin(tr19_stay_ids).astype(int)
    df['sym_ctrl_10yr'] = df['stkcd'].isin(ctrl_10yr_ids).astype(int)
    df['sym_ctrl_any7'] = df['stkcd'].isin(ctrl_any7_ids).astype(int)

    # ---------- TASK 8: Industry & Financial Constraint Metadata ----------
    # Note: industry1 in panel_day1/panel_annual is missing in 2023-2024 (source file ends 2022).
    # Recover time-invariant firm industry by firm-level ffill/bfill using panel_annual.
    ann_ind = pd.read_csv(P / 'panel_annual.csv', usecols=['stkcd', 'year', 'industry1'])
    ann_ind['stkcd'] = pd.to_numeric(ann_ind['stkcd'], errors='coerce')
    ann_ind['ind_clean'] = ann_ind['industry1'].astype(str).str.strip().replace({'': np.nan, 'nan': np.nan, 'None': np.nan})
    firm_ind_map = ann_ind.dropna(subset=['ind_clean']).sort_values(['stkcd', 'year']).groupby('stkcd')['ind_clean'].last()

    df['ind_raw_clean'] = df['industry1'].astype(str).str.strip().replace({'': np.nan, 'nan': np.nan, 'None': np.nan})
    df['ind_filled'] = df.groupby('stkcd')['ind_raw_clean'].transform(lambda s: s.ffill().bfill())
    df['ind_filled'] = df['ind_filled'].fillna(df['stkcd'].map(firm_ind_map)).fillna('UNK')

    df['ind1_str'] = df['ind_filled'].str[:1]
    df['ind2_str'] = np.where(df['ind_filled'] == 'UNK', 'UNK', df['ind_filled'].str[:3])
    df['ind_csrc2'] = np.where(df['ind_filled'] == 'UNK', 'UNK', df['ind_filled'].str[:2])
    df['is_manuf'] = (df['ind1_str'] == 'C').astype(int)
    print('\n=== 7. Task 8 Industry coverage (after firm-level recovery) ===')
    print('UNK obs:', (df['ind_filled'] == 'UNK').sum(), 'UNK firms:', df.loc[df['ind_filled'] == 'UNK', 'stkcd'].nunique())
    print('Top CSRC sectors (ind1_str):')
    print(df['ind1_str'].value_counts().head(10).to_string())

    # Clean integer/numeric codes for Stata
    df['ind1_id'] = pd.Categorical(df['ind1_str']).codes.astype(int) + 1
    df['ind2_id'] = pd.Categorical(df['ind2_str']).codes.astype(int) + 1
    df['ind_csrc2_id'] = pd.Categorical(df['ind_csrc2']).codes.astype(int) + 1
    df['ind1_yr'] = df['ind1_id'] * 10000 + df['year'].astype(int)
    df['ind2_yr'] = df['ind2_id'] * 10000 + df['year'].astype(int)
    df['gvar'] = df['first_treat'].fillna(0).astype(float)

    # Drop non-ASCII Chinese string columns to keep Stata 14 .dta 100% clean
    drop_str = ['province', 'industry1', 'industry2', 'ind_raw_clean']
    df = df.drop(columns=[c for c in drop_str if c in df.columns]).copy()
    for c in df.columns:
        if df[c].dtype == 'object' or str(df[c].dtype).startswith('string'):
            df[c] = df[c].fillna('').astype(str)

    out_dta = OUT_DATA / 'phase1_master.dta'
    df.to_stata(out_dta, write_index=False, version=118)
    print(f'\nSaved {out_dta}: shape={df.shape}')

    # Also save metadata summary JSON
    meta = {
        'N': int(len(df)),
        'firms': int(df.stkcd.nunique()),
        'treated': int(n_tr),
        'never': int(n_ct),
        'trunc_n_ge1': int(n_ge1),
        'trunc_pct_ge1': float(100 * n_ge1 / len(tr_audit)),
        'trunc_n_strict': int(n_ge1_and_below),
        'trunc_pct_strict': float(100 * n_ge1_and_below / len(tr_audit)),
        'sym_tr19_stay': int(len(tr19_stay_ids)),
        'sym_ctrl_10yr': int(len(ctrl_10yr_ids)),
        'sym_ctrl_any7': int(len(ctrl_any7_ids)),
    }
    (OUT / 'prep_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
