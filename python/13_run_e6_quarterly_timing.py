# -*- coding: utf-8 -*-
"""E6: Quarterly Initial-Entry Timing & Short-Window SOE_share Check
Uses existing local CSMAR quarterly HLD_Shareholders.xlsx.cols.pkl (+1) READ-ONLY
to:
  1. Match exact definition of SOE_share against phase1_master.dta.
  2. Identify the exact first-entry quarter (Q1/Q2/Q3/Q4) for each of the 628 treated firms
     in their entry year gvar (and check whether any briefly crossed >=1% in prior quarters).
  3. Build the quarterly short-window event path eq = -4..+4 around exact entry quarter.
  4. Tag H1 (Q1-Q2) vs H2 (Q3-Q4) entrants and export e6_quarterly_entry_timing.dta
     for a crisp Stata CS-DID exposure-dose check (full-year vs half-year exposure in e=0!).
"""

import pickle
import pathlib
import numpy as np
import pandas as pd

RAW_DIR = pathlib.Path(__file__).resolve().parent.parent
PROJ = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJ / '01_分析面板数据_dta'
OUT_TAB = PROJ / '04_实证结果与图表_output' / 'tables_csv'
OUT_TAB.mkdir(parents=True, exist_ok=True)

print('Loading HLD_Shareholders pickles (read-only)...', flush=True)
df1 = pickle.load(open(RAW_DIR / '十大股东文件105303273(仅供暨南大学使用)__HLD_Shareholders.xlsx.cols.pkl', 'rb'))
df2 = pickle.load(open(RAW_DIR / '十大股东文件105303273(仅供暨南大学使用)__HLD_Shareholders1.xlsx.cols.pkl', 'rb'))
df = pd.concat([df1, df2], ignore_index=True)
del df1, df2

# Filter strictly to valid 6-digit stock codes and 2015-2024
df = df[df['Stkcd'].astype(str).str.match(r'^\d{6}$')].copy()
df['stkcd'] = df['Stkcd'].astype(int)
df['Reptdt'] = df['Reptdt'].astype(str).str.slice(0, 10)
df['year'] = df['Reptdt'].str.slice(0, 4).astype(int)
df['md'] = df['Reptdt'].str.slice(5, 10)
df = df[(df['year'] >= 2015) & (df['year'] <= 2024) & (df['md'].isin(['03-31', '06-30', '09-30', '12-31']))].copy()
df['pct'] = pd.to_numeric(df['S0304a'], errors='coerce').fillna(0.0)
df['rank'] = pd.to_numeric(df['S0306a'], errors='coerce')

# Load master panel
master = pd.read_stata(DATA_DIR / 'phase1_master.dta', columns=['stkcd', 'year', 'gvar', 'SOE_share', 'ln_paidin_surp', 'ln_equity', 'ln_assets', 'lnL_raw', 'lnY_raw', 'Lev', 'TE'])
master['stkcd'] = master['stkcd'].astype(int)
master['year'] = master['year'].astype(int)
sample_firms = set(master['stkcd'].unique())
treated_map = master[master['gvar'] > 0].drop_duplicates('stkcd').set_index('stkcd')['gvar'].astype(int).to_dict()

# Restrict strictly to our 2,829 sample firms
df = df[df['stkcd'].isin(sample_firms)].copy()

# Deduplicate exact shareholder rows if any (by stkcd, Reptdt, rank, S0301a)
df_dedup = df.drop_duplicates(subset=['stkcd', 'Reptdt', 'rank', 'S0301a'])

# Compute quarterly SOE_share: 国有法人 or 国家
df_dedup = df_dedup.copy()
df_dedup['is_soe'] = df_dedup['ShareholderNature'].astype(str).isin(['国有法人', '国家'])
q_soe = df_dedup.groupby(['stkcd', 'Reptdt', 'year', 'md']).agg(
    soe_pct=('pct', lambda s: s[df_dedup.loc[s.index, 'is_soe']].sum()),
    n_rows=('pct', 'count')
).reset_index()

# Check exact alignment with annual master SOE_share (12-31)
q4_chk = master.merge(q_soe[q_soe['md'] == '12-31'][['stkcd', 'year', 'soe_pct']], on=['stkcd', 'year'], how='left')
q4_chk['soe_pct'] = q4_chk['soe_pct'].fillna(0.0)
diff = (q4_chk['SOE_share'] - q4_chk['soe_pct']).abs()
print(f'12-31 SOE_share alignment: exact(<1e-4)={(diff<1e-4).mean()*100:.2f}%, median_diff={diff.median():.6f}, p90_diff={diff.quantile(0.90):.4f}', flush=True)
# Note: in case of any SOE_share==0 vs soe_pct>0, check direction
print(f'  Cases SOE_share==0 & soe_pct>0: {((q4_chk["SOE_share"]==0)&(q4_chk["soe_pct"]>0)).sum()}')
print(f'  Cases SOE_share>0 & soe_pct==0: {((q4_chk["SOE_share"]>0)&(q4_chk["soe_pct"]==0)).sum()}')
# That happens ONLY if the master used exact `国有法人` + `国家` on a subset or `S0301a` text filter or `ShareholderNature == '国有法人'`; test `SOE_share` vs `soe_pct` when both >0:
both_pos = q4_chk[(q4_chk['SOE_share'] > 0) & (q4_chk['soe_pct'] > 0)]
print(f'  When both>0 (n={len(both_pos)}): corr={both_pos["SOE_share"].corr(both_pos["soe_pct"]):.6f}, mean_diff={(both_pos["SOE_share"]-both_pos["soe_pct"]).mean():.4f}')

# Map quarter integer q = 1..4 and continuous quarter index tq = year*4 + q
md_to_q = {'03-31': 1, '06-30': 2, '09-30': 3, '12-31': 4}
q_soe['q'] = q_soe['md'].map(md_to_q)
q_soe['tq'] = q_soe['year'] * 4 + q_soe['q']

# Restrict to 628 treated firms
tr_q = q_soe[q_soe['stkcd'].isin(treated_map.keys())].copy()
tr_q['gvar'] = tr_q['stkcd'].map(treated_map)

# Find exact entry quarter WITHIN entry year gvar (earliest quarter in gvar where soe_pct >= 1.0)
in_g = tr_q[(tr_q['year'] == tr_q['gvar']) & (tr_q['soe_pct'] >= 1.0)].sort_values(['stkcd', 'q'])
first_in_g = in_g.groupby('stkcd').first().reset_index()[['stkcd', 'gvar', 'q', 'tq', 'soe_pct']].rename(
    columns={'q': 'q_entry_in_g', 'tq': 'tq_entry_in_g', 'soe_pct': 'soe_at_q_entry'}
)

# Check firms that might have temporarily crossed >=1% in a quarter BEFORE gvar (e.g. intra-year spike then back <1% at year-end)
pre_g_spike = tr_q[(tr_q['year'] < tr_q['gvar']) & (tr_q['soe_pct'] >= 1.0)]['stkcd'].nunique()
print(f'\nTreated firms with intra-year >=1% spike prior to gvar: {pre_g_spike} / 628 ({pre_g_spike/628*100:.2f}%)', flush=True)

# Merge missing treated firms (if Q4 master used slightly different nature tag)
all_tr = pd.DataFrame({'stkcd': sorted(treated_map.keys())})
all_tr['gvar'] = all_tr['stkcd'].map(treated_map)
entry_df = all_tr.merge(first_in_g[['stkcd', 'q_entry_in_g', 'tq_entry_in_g', 'soe_at_q_entry']], on='stkcd', how='left')
n_matched = entry_df['q_entry_in_g'].notna().sum()
print(f'Matched exact entry quarter inside gvar: {n_matched} / 628', flush=True)

print('\nFirst-entry quarter distribution inside gvar:')
vc_q = entry_df['q_entry_in_g'].value_counts().sort_index()
for qv, cnt in vc_q.items():
    print(f'  Q{int(qv)}: {cnt} ({cnt/n_matched*100:.2f}%)')

# Save H1 (Q1-Q2) vs H2 (Q3-Q4) flag
entry_df['is_h1_entry'] = np.where(entry_df['q_entry_in_g'].isin([1, 2]), 1, np.where(entry_df['q_entry_in_g'].isin([3, 4]), 0, np.nan))
entry_df.to_csv(DATA_DIR / 'e6_quarterly_entry_timing.csv', index=False, encoding='utf-8-sig')

# Compute quarterly short-window SOE_share trajectory eq = -4..+4 around tq_entry_in_g
tr_win = tr_q.merge(entry_df[['stkcd', 'tq_entry_in_g']], on='stkcd', how='inner')
tr_win = tr_win[tr_win['tq_entry_in_g'].notna()].copy()
tr_win['eq'] = (tr_win['tq'] - tr_win['tq_entry_in_g']).astype(int)
tr_win = tr_win[(tr_win['eq'] >= -4) & (tr_win['eq'] <= 4)].copy()
tr_win['in_place'] = (tr_win['soe_pct'] >= 1.0).astype(float)

win_sum = tr_win.groupby('eq').agg(
    n_firms=('stkcd', 'nunique'),
    soe_mean=('soe_pct', 'mean'),
    soe_sd=('soe_pct', 'std'),
    soe_med=('soe_pct', 'median'),
    inplace_rate=('in_place', 'mean')
).reset_index()
win_sum['soe_se'] = win_sum['soe_sd'] / np.sqrt(win_sum['n_firms'])
print('\n=== Quarterly Short-Window SOE_share Path (eq = -4 to +4) ===')
print(win_sum[['eq', 'n_firms', 'soe_mean', 'soe_se', 'soe_med', 'inplace_rate']].to_string(index=False))
win_sum.to_csv(OUT_TAB / 'e6_quarterly_short_window.csv', index=False, encoding='utf-8-sig')

# Merge H1/H2 flag onto phase1_master subset for Stata CS-DID exposure-dose check
sub_m = master.merge(entry_df[['stkcd', 'q_entry_in_g', 'is_h1_entry']], on='stkcd', how='left')
sub_m.to_stata(DATA_DIR / 'e6_quarterly_master_merge.dta', write_index=False, version=118)
print(f'\nSaved e6_quarterly_master_merge.dta: shape={sub_m.shape}')
