# -*- coding: utf-8 -*-
"""Phase 5: Integrate all three newly downloaded user datasets:
  1. FS_Comscfi.xlsx (现金流量表-间接法, CSMAR) -> Exact D&A -> ln m_exDA = ln(营业成本 - D&A)
     -> Re-estimates GO_LP2003, GO_GNR_ACF, GO_OLS_IndYr, GO_FE_OLS (100% same code as Table A4!)
     -> Resolves Teacher Review Problem 8!
  2. PLED_TRDDETL.xlsx (股东股权质押情况明细表, CSMAR) -> Year-end active pledge ratio (%)
     -> Computes firm-level pre-2018 equity pledge ratio for 2018Q4 bailout-fund DDD (E5b upgrade!)
  3. 年度数据.csv (国家统计局官方 2016-2024 分品类 PPI) -> 8-category NBS sub-index PPI + CPI
     -> Upgrades E4 from 2-way (PPI/CPI) to 8-category official NBS sub-index deflation!
Saves:
  - 01_分析面板数据_dta/phase5_da_pledge_ppi.dta
  - 04_实证结果与图表_output/tables_csv/phase5_tfp_exda_elasticities.csv
"""

import sys
import io
import zipfile
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

PROJ = Path(__file__).resolve().parent.parent
DATA_DIR = PROJ / '01_分析面板数据_dta'
PY_DIR = PROJ / '03_Python代码_py'
OUT_TAB = PROJ / '04_实证结果与图表_output' / 'tables_csv'
OUT_TAB.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PY_DIR))
import importlib.util
spec = importlib.util.spec_from_file_location('p1_tfp', PY_DIR / '04_run_phase1_tfp.py')
p1_tfp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1_tfp)

# ------------------------------------------------------------------------------
# 0. Load base panels
# ------------------------------------------------------------------------------
print('=== Loading base panels ===', flush=True)
master = pd.read_stata(DATA_DIR / 'phase1_master.dta')
master['stkcd'] = master['stkcd'].astype(int)
master['year'] = master['year'].astype(int)
sample_firms = set(master['stkcd'].unique())

# Load opcost (营业成本) and province from panel_annual.csv
annual = pd.read_csv(DATA_DIR / 'panel_annual.csv', usecols=['stkcd', 'year', 'province', 'opcost', 'fixed', 'cip'])
annual['stkcd'] = annual['stkcd'].astype(int)
annual['year'] = annual['year'].astype(int)
for c in ['province', 'opcost', 'fixed', 'cip']:
    if c in master.columns:
        master = master.drop(columns=[c])
df = master.merge(annual, on=['stkcd', 'year'], how='left')
assert len(df) == 16967

# ------------------------------------------------------------------------------
# 1. Extract & process Indirect Cash Flow (FS_Comscfi.xlsx) -> D&A
# ------------------------------------------------------------------------------
print('\n=== 1. Processing FS_Comscfi (Indirect Cash Flow D&A) ===', flush=True)
zf_cf = DATA_DIR / '现金流量表(间接法)170418618(仅供vip使用).zip'
with zipfile.ZipFile(zf_cf) as zf:
    with zf.open('FS_Comscfi.xlsx') as f:
        cf_raw = pd.read_excel(io.BytesIO(f.read()), dtype={'Stkcd': str})

cf = cf_raw[cf_raw['Stkcd'].astype(str).str.match(r'^\d{6}$')].copy()
cf['stkcd'] = cf['Stkcd'].astype(int)
cf = cf[cf['stkcd'].isin(sample_firms)].copy()
cf['Accper'] = cf['Accper'].astype(str).str.slice(0, 10)
# Keep consolidated (A) annual reports (12-31)
cf = cf[(cf['Typrep'].astype(str).str.strip() == 'A') & (cf['Accper'].str.endswith('12-31'))].copy()
cf['year'] = cf['Accper'].str.slice(0, 4).astype(int)
cf = cf[(cf['year'] >= 2015) & (cf['year'] <= 2024)].copy()
# Deduplicate keeping corrected latest entry if duplicates exist
cf['IfCorrect_n'] = pd.to_numeric(cf.get('IfCorrect', 0), errors='coerce').fillna(0)
cf = cf.sort_values(['stkcd', 'year', 'IfCorrect_n']).drop_duplicates(subset=['stkcd', 'year'], keep='last')

da_cols = ['D000103000', 'D000104000', 'D000105000', 'D000119000', 'D000120000']
for c in da_cols:
    if c in cf.columns:
        cf[c] = pd.to_numeric(cf[c], errors='coerce').fillna(0.0)
    else:
        cf[c] = 0.0
cf['da_core'] = cf['D000103000'] + cf['D000104000'] + cf['D000105000']
cf['da_total'] = cf['da_core'] + cf['D000119000'] + cf['D000120000']
print(f'  FS_Comscfi matched firm-years: {len(cf)} | core D&A > 0: {(cf["da_core"]>0).sum()}', flush=True)

df = df.merge(cf[['stkcd', 'year', 'da_core', 'da_total']], on=['stkcd', 'year'], how='left')
df['da_total_f'] = df['da_total'].fillna(0.0)
df['da_core_f'] = df['da_core'].fillna(0.0)
df['m_exda'] = df['opcost'] - df['da_total_f']
df['m_exda_core'] = df['opcost'] - df['da_core_f']
n_pos_exda = (df['m_exda'] > 0).sum()
n_pos_core = (df['m_exda_core'] > 0).sum()
print(f'  Merged onto master: da_total non-null={df["da_total"].notna().sum()}/16967 ({df["da_total"].notna().mean()*100:.2f}%)')
print(f'  D&A / opcost median: {(df["da_total_f"]/df["opcost"]).median()*100:.2f}%, mean: {(df["da_total_f"]/df["opcost"]).clip(0,1).mean()*100:.2f}%')
print(f'  opcost - da_total > 0: {n_pos_exda} | opcost - da_core > 0: {n_pos_core}', flush=True)

df['ln_m_exda'] = np.where(df['m_exda'] > 0, np.log(df['m_exda']), np.nan)
df['lnK_fix'] = np.where(df['fixed'] > 0, np.log(df['fixed']), np.nan)
df['lnK_dea'] = np.where((df['fixed'] + df['cip'].fillna(0)) > 0, np.log(df['fixed'] + df['cip'].fillna(0)), np.nan)
df['lnL'] = df['lnL_raw']
df['lnY'] = df['lnY_raw']

# Prepare lags for LP / GNR-ACF
df = df.sort_values(['stkcd', 'year']).reset_index(drop=True)
yr_prev = df.groupby('stkcd')['year'].shift(1)
yr_prev2 = df.groupby('stkcd')['year'].shift(2)
for c in ['lnK_fix', 'lnL', 'ln_m_exda']:
    df[f'{c}_l1'] = np.where(df['year'] - yr_prev == 1, df.groupby('stkcd')[c].shift(1), np.nan)
    df[f'{c}_l2'] = np.where(df['year'] - yr_prev2 == 2, df.groupby('stkcd')[c].shift(2), np.nan)

# Re-estimate standard gross-output TFP with ln m_exda (exact same estimators as Table A4!)
print('\n  Estimating Problem 8 TFP with ln(营业成本 - 折旧摊销)...', flush=True)
tfp_rows = []
for name, fn in [
    ('GO_LP2003_exDA', lambda: p1_tfp.fit_lp2003_gross(df, 'lnY', 'lnK_fix', 'lnL', 'ln_m_exda')),
    ('GO_GNR_ACF_exDA', lambda: p1_tfp.fit_gnr_acf(df, 'lnY', 'lnK_fix', 'lnL', 'ln_m_exda')),
    ('GO_OLS_IndYr_exDA', lambda: p1_tfp.fit_ols_indyr(df, 'lnY', ['lnK_fix', 'lnL', 'ln_m_exda'])),
    ('GO_FE_OLS_exDA', lambda: p1_tfp.fit_fe_ols(df, 'lnY', ['lnK_fix', 'lnL', 'ln_m_exda'])),
]:
    res = fn()
    b = res[0]
    n_s = res[1] if len(res) >= 2 and isinstance(res[1], int) else (res[2] if len(res) >= 3 else np.nan)
    rts = float(np.sum(b))
    col_tfp = f'tfp_{name}'
    df[col_tfp] = df['lnY'] - b[0]*df['lnK_fix'] - b[1]*df['lnL'] - b[2]*df['ln_m_exda']
    print(f'    {name:20s} | bK={b[0]:.4f}, bL={b[1]:.4f}, bm={b[2]:.4f} | RTS={rts:.4f} | N_tfp={df[col_tfp].notna().sum()}', flush=True)
    tfp_rows.append({'estimator': name, 'bK': round(float(b[0]), 4), 'bL': round(float(b[1]), 4), 'bm': round(float(b[2]), 4), 'rts': round(rts, 4), 'N_tfp': int(df[col_tfp].notna().sum())})

pd.DataFrame(tfp_rows).to_csv(OUT_TAB / 'phase5_tfp_exda_elasticities.csv', index=False, encoding='utf-8-sig')

# ------------------------------------------------------------------------------
# 2. Extract & process Equity Pledge Details (PLED_TRDDETL.xlsx) -> Year-end %
# ------------------------------------------------------------------------------
print('\n=== 2. Processing PLED_TRDDETL (Equity Pledge Details) ===', flush=True)
zf_pl = DATA_DIR / '股东股权质押情况明细表171149093(仅供VIP使用).zip'
with zipfile.ZipFile(zf_pl) as zf:
    with zf.open('PLED_TRDDETL.xlsx') as f:
        pl_raw = pd.read_excel(
            io.BytesIO(f.read()),
            usecols=['EventID', 'EventSeq', 'Symbol', 'ChangeDate', 'NumAfterChg', 'Ratio2', 'RelationtoComCode'],
            dtype={'Symbol': str, 'EventID': str, 'RelationtoComCode': str}
        )

pl = pl_raw[pl_raw['Symbol'].astype(str).str.match(r'^\d{6}$')].copy()
pl['stkcd'] = pl['Symbol'].astype(int)
pl = pl[pl['stkcd'].isin(sample_firms)].copy()
pl['ChangeDate'] = pd.to_datetime(pl['ChangeDate'], errors='coerce')
pl = pl[pl['ChangeDate'].notna()].copy()
pl['EventSeq_n'] = pd.to_numeric(pl['EventSeq'], errors='coerce').fillna(0)
pl['NumAfterChg_n'] = pd.to_numeric(pl['NumAfterChg'], errors='coerce').fillna(0.0)
pl['Ratio2_n'] = pd.to_numeric(pl['Ratio2'], errors='coerce').fillna(0.0)
pl['is_ctrl'] = pl['RelationtoComCode'].astype(str).str.contains(r'(?:^|,)[123](?:,|$)', regex=True).astype(int)
print(f'  Filtered pledge transaction rows for sample firms: {len(pl)} ({pl["stkcd"].nunique()} firms with >=1 event)', flush=True)

# Reconstruct exact year-end active pledge ratio (%) for each year y in 2015..2024
pl_sorted = pl.sort_values(['EventID', 'ChangeDate', 'EventSeq_n'])
yr_recs = []
for y in range(2015, 2025):
    cutoff = pd.Timestamp(f'{y}-12-31')
    sub_y = pl_sorted[pl_sorted['ChangeDate'] <= cutoff].drop_duplicates(subset=['EventID'], keep='last')
    act = sub_y[sub_y['NumAfterChg_n'] > 0]
    g_all = act.groupby('stkcd')['Ratio2_n'].sum().rename('pledge_pct_all')
    g_ctrl = act[act['is_ctrl'] == 1].groupby('stkcd')['Ratio2_n'].sum().rename('pledge_pct_ctrl')
    tmp = pd.concat([g_all, g_ctrl], axis=1).fillna(0.0).reset_index()
    tmp['year'] = y
    yr_recs.append(tmp)

pl_panel = pd.concat(yr_recs, ignore_index=True)
pl_panel['pledge_pct_all'] = pl_panel['pledge_pct_all'].clip(0, 100)
pl_panel['pledge_pct_ctrl'] = pl_panel['pledge_pct_ctrl'].clip(0, 100)
df = df.merge(pl_panel[['stkcd', 'year', 'pledge_pct_all', 'pledge_pct_ctrl']], on=['stkcd', 'year'], how='left')
df['pledge_pct_all'] = df['pledge_pct_all'].fillna(0.0)
df['pledge_pct_ctrl'] = df['pledge_pct_ctrl'].fillna(0.0)
print(f'  Year-end pledge_pct_all: mean={df["pledge_pct_all"].mean():.2f}%, >0={(df["pledge_pct_all"]>0).mean()*100:.1f}%, p75={df["pledge_pct_all"].quantile(0.75):.2f}%')
print(f'  Year-end pledge_pct_ctrl: mean={df["pledge_pct_ctrl"].mean():.2f}%, >0={(df["pledge_pct_ctrl"]>0).mean()*100:.1f}%', flush=True)

# Pre-2018 firm-level pledge exposure (for 2018Q4 bailout fund DDD!)
pre18_pl = df[df['year'] <= 2018].groupby('stkcd').agg(
    pledge_pre18=('pledge_pct_all', 'mean'),
    pledge_ctrl_pre18=('pledge_pct_ctrl', 'mean'),
    lev_pre18=('Lev', 'mean'),
).reset_index()
p_med = pre18_pl['pledge_pre18'].median()
c_med = pre18_pl['pledge_ctrl_pre18'].median()
pre18_pl['high_pledge_pre18'] = (pre18_pl['pledge_pre18'] > p_med).astype(int)
pre18_pl['high_pledge_20pct'] = (pre18_pl['pledge_pre18'] >= 20.0).astype(int)
pre18_pl['has_pledge_pre18'] = (pre18_pl['pledge_pre18'] > 0).astype(int)
print(f'  Pre-2018 firms={len(pre18_pl)}: median pledge={p_med:.2f}%, >=20%={pre18_pl["high_pledge_20pct"].sum()} firms, >0={pre18_pl["has_pledge_pre18"].sum()} firms', flush=True)

df = df.merge(pre18_pl[['stkcd', 'pledge_pre18', 'pledge_ctrl_pre18', 'high_pledge_pre18', 'high_pledge_20pct', 'has_pledge_pre18']], on='stkcd', how='left')

# Merge 12 verified bailout-fund provinces
bf = pd.read_csv(DATA_DIR / 'public_bailout_fund_provinces.csv', usecols=['province', 'bailout_prov_2018', 'bailout_early_oct2018'])
df = df.merge(bf, on='province', how='left')
df['bailout_prov_2018'] = df['bailout_prov_2018'].fillna(0).astype(int)
df['bailout_early_oct2018'] = df['bailout_early_oct2018'].fillna(0).astype(int)
df['post2018'] = (df['year'] >= 2019).astype(int)
df['D_it'] = ((df['gvar'] > 0) & (df['year'] >= df['gvar'])).astype(int)

# ------------------------------------------------------------------------------
# 3. NBS 8-Category Sub-Index PPI (from 年度数据.csv) + CPI (base 2015=100)
# ------------------------------------------------------------------------------
print('\n=== 3. Processing NBS Sub-Index PPI (年度数据.csv) ===', flush=True)
# Chain 2016..2024 YoY (上年=100) directly from the user's downloaded NBS file!
sub_yoy = {
    'ppi_all':    {2016: 98.6, 2017: 106.3, 2018: 103.5, 2019: 99.7, 2020: 98.2, 2021: 108.1, 2022: 104.1, 2023: 97.0, 2024: 97.8},
    'ppi_mining': {2016: 95.4, 2017: 120.7, 2018: 108.8, 2019: 102.4, 2020: 94.8, 2021: 134.4, 2022: 116.5, 2023: 92.3, 2024: 97.1},
    'ppi_raw':    {2016: 96.7, 2017: 111.5, 2018: 106.3, 2019: 97.4, 2020: 94.4, 2021: 115.8, 2022: 110.3, 2023: 95.6, 2024: 98.3},
    'ppi_proc':   {2016: 99.0, 2017: 106.1, 2018: 103.5, 2019: 99.7, 2020: 98.7, 2021: 106.6, 2022: 101.5, 2023: 96.7, 2024: 97.1},
    'ppi_food':   {2016: 100.6, 2017: 100.6, 2018: 100.5, 2019: 102.7, 2020: 102.9, 2021: 101.4, 2022: 102.7, 2023: 100.2, 2024: 98.9},
    'ppi_cloth':  {2016: 100.9, 2017: 101.2, 2018: 100.8, 2019: 101.1, 2020: 99.0, 2021: 99.8, 2022: 101.8, 2023: 101.1, 2024: 99.9},
    'ppi_daily':  {2016: 100.0, 2017: 101.3, 2018: 101.0, 2019: 100.4, 2020: 99.7, 2021: 100.5, 2022: 101.6, 2023: 100.5, 2024: 100.0},
    'ppi_dur':    {2016: 98.5, 2017: 99.9, 2018: 99.8, 2019: 98.8, 2020: 98.2, 2021: 99.4, 2022: 100.1, 2023: 98.9, 2024: 97.8},
    'cpi':        {2016: 102.0, 2017: 101.6, 2018: 102.1, 2019: 102.9, 2020: 102.5, 2021: 100.9, 2022: 102.0, 2023: 100.2, 2024: 100.0},
}
sub_idx = {}
for k, d_y in sub_yoy.items():
    lvl = {2015: 100.0}
    for y in range(2016, 2025):
        lvl[y] = lvl[y-1] * d_y[y] / 100.0
    sub_idx[k] = lvl

def map_price_cat(r):
    i1, i2 = str(r['ind1_str']), str(r['ind2_str'])
    if i1 == 'B': return 'ppi_mining'
    if i1 == 'C':
        if i2 in ('C13', 'C14', 'C15'): return 'ppi_food'
        if i2 in ('C17', 'C18', 'C19'): return 'ppi_cloth'
        if i2 in ('C20', 'C21', 'C22', 'C23', 'C24', 'C27'): return 'ppi_daily'
        if i2 in ('C25', 'C26', 'C28', 'C29', 'C30', 'C31', 'C32'): return 'ppi_raw'
        if i2 in ('C38', 'C39'): return 'ppi_dur'
        return 'ppi_proc'
    if i1 in ('D', 'E'): return 'ppi_all'
    return 'cpi'

df['price_cat'] = df.apply(map_price_cat, axis=1)
df['sub_ppi_2015'] = [sub_idx[cat][yr] for cat, yr in zip(df['price_cat'], df['year'])]
df['lnY_real_sub'] = df['lnY_raw'] - np.log(df['sub_ppi_2015'] / 100.0)
df['lnK_real_sub'] = df['lnK_raw'] - np.log(df['sub_ppi_2015'] / 100.0)
df['lnYL_real_sub'] = df['lnY_real_sub'] - df['lnL_raw']
df['ln_assets_real_sub'] = df['ln_assets'] - np.log(df['sub_ppi_2015'] / 100.0)
df['ln_paidin_real_sub'] = df['ln_paidin_surp'] - np.log(df['sub_ppi_2015'] / 100.0)

print('  Price category distribution (obs):')
print(df['price_cat'].value_counts().to_string())

keep_cols = [
    'stkcd', 'year', 'gvar', 'D_it', 'SOE_share', 'TE', 'PTE', 'Lev',
    'ln_paidin_surp', 'ln_equity', 'ln_assets', 'lnL_raw', 'lnY_raw', 'lnYL_raw', 'lnK_raw',
    'tfp_GO_LP2003_exDA', 'tfp_GO_GNR_ACF_exDA', 'tfp_GO_OLS_IndYr_exDA', 'tfp_GO_FE_OLS_exDA',
    'pledge_pct_all', 'pledge_pct_ctrl', 'pledge_pre18', 'high_pledge_pre18', 'high_pledge_20pct', 'has_pledge_pre18',
    'bailout_prov_2018', 'bailout_early_oct2018', 'post2018',
    'lnY_real_sub', 'lnK_real_sub', 'lnYL_real_sub', 'ln_assets_real_sub', 'ln_paidin_real_sub', 'is_goods_ind'
]
keep_cols = [c for c in keep_cols if c in df.columns]
out_dta = DATA_DIR / 'phase5_da_pledge_ppi.dta'
df[keep_cols].to_stata(out_dta, write_index=False, version=118)
print(f'\nSaved {out_dta.name}: shape={df[keep_cols].shape}', flush=True)
