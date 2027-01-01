# -*- coding: utf-8 -*-
"""Build verified public macro & policy dataset for Phase 4 (E4 & E5):
  1. Official NBS 2015-2024 Annual PPI and CPI (上年=100 -> cumulative index 2015=100).
     Source: 国家统计局历年《国民经济和社会发展统计公报》与《中国统计年鉴》.
  2. Verified 2018-2019 Provincial Private-Enterprise Bailout Fund Launch Dates.
     Source: 各省政府/国资委/证监局/新华网/21世纪经济报道/第一财经公开报道.
  3. Leave-One-Out Same-Province × Same-Industry Peer State-Entry IV (zero external data).
Merges cleanly onto 01_分析面板数据_dta/phase1_master.dta -> phase4_e4_e5_panel.dta.
"""

import pathlib
import numpy as np
import pandas as pd

PROJ = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJ / '01_分析面板数据_dta'
OUT_TAB = PROJ / '04_实证结果与图表_output' / 'tables_csv'
OUT_TAB.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 1. Official NBS Annual Price Indices (上年 = 100)
# ------------------------------------------------------------------------------
nbs_rows = [
    # year, ppi_yoy, cpi_yoy
    (2015,  94.8, 101.4),
    (2016,  98.6, 102.0),
    (2017, 106.3, 101.6),
    (2018, 103.5, 102.1),
    (2019,  99.7, 102.9),
    (2020,  98.2, 102.5),
    (2021, 108.1, 100.9),
    (2022, 104.1, 102.0),
    (2023,  97.0, 100.2),
    (2024,  97.8, 100.0),
]
df_px = pd.DataFrame(nbs_rows, columns=['year', 'ppi_yoy', 'cpi_yoy'])
# Chain to base year 2015 = 100
ppi_idx, cpi_idx = [100.0], [100.0]
for i in range(1, len(df_px)):
    ppi_idx.append(ppi_idx[-1] * df_px.loc[i, 'ppi_yoy'] / 100.0)
    cpi_idx.append(cpi_idx[-1] * df_px.loc[i, 'cpi_yoy'] / 100.0)
df_px['ppi_2015'] = np.round(ppi_idx, 4)
df_px['cpi_2015'] = np.round(cpi_idx, 4)
df_px['source'] = '国家统计局历年国民经济和社会发展统计公报/中国统计年鉴'
df_px.to_csv(DATA_DIR / 'public_nbs_price_index_2015_2024.csv', index=False, encoding='utf-8-sig')
print('Saved NBS price indices:')
print(df_px.to_string(index=False))

# ------------------------------------------------------------------------------
# 2. Verified 2018-2019 Provincial Bailout Fund Launch Table
# ------------------------------------------------------------------------------
bailout_rows = [
    ('广东省', '2018-10', 1, 1, '深圳民营企业平稳发展基金/投控共赢基金（数百亿元，全国首批）', '深圳政府在线/21世纪经济报道'),
    ('北京市', '2018-10', 1, 1, '海淀区支持优质科技企业发展基金（100亿元，2018-10-16）', '中证报/21世纪经济报道'),
    ('湖南省', '2018-10', 1, 1, '湖南高新创投/财信金控纾困行动（2018Q4启动，2019-04发债20亿）', '湖南省政府网/新华网'),
    ('福建省', '2018-11', 1, 0, '省级纾困基金150亿+指导意见（2018-11-08）', '第一财经/21世纪经济报道'),
    ('浙江省', '2018-11', 1, 0, '浙江上市公司稳健发展支持基金100亿（2018-11-12）', '浙江在线/21世纪经济报道'),
    ('上海市', '2018-11', 1, 0, '上海市上市公司纾困基金100亿（2018-11-15）', '上海市政府网/人民网'),
    ('山东省', '2018-11', 1, 0, '山东省属企业上市公司纾困基金首期40亿（2018-11-15）', '新华网'),
    ('江苏省', '2018-11', 1, 0, '江苏子基金及苏州/常州等AMC+券商纾困基金（2018-11起）', '公开政府通报'),
    ('安徽省', '2018-11', 1, 0, '国元60亿+华安50亿省级券商纾困基金（合计110亿）', '第一财经'),
    ('四川省', '2018-12', 1, 0, '四川首支支持民营企业发展纾困基金50亿（2018-12-07）', '国务院国资委网'),
    ('湖北省', '2018-12', 1, 0, '新动能发展投资基金100亿（2018-12组建，2019-04首单落地）', '国务院国资委网'),
    ('河南省', '2018-12', 1, 0, '省属金控/中原资产首批纾困（2018年底，2019-01拟设30亿基金）', '大河财立方'),
]
df_bf = pd.DataFrame(bailout_rows, columns=[
    'province', 'launch_ym', 'bailout_prov_2018', 'bailout_early_oct2018', 'fund_desc', 'source'
])
df_bf.to_csv(DATA_DIR / 'public_bailout_fund_provinces.csv', index=False, encoding='utf-8-sig')
print(f'\nSaved {len(df_bf)} verified bailout-fund provinces.')

# ------------------------------------------------------------------------------
# 3. Merge onto phase1_master.dta + Build Deflated Variables & LOO Peer IV
# ------------------------------------------------------------------------------
master = pd.read_stata(DATA_DIR / 'phase1_master.dta')
annual = pd.read_csv(DATA_DIR / 'panel_annual.csv', usecols=['stkcd', 'year', 'province', 'city', 'provincecode'])
# Harmonize stkcd to integer for safe merge
master['stkcd'] = master['stkcd'].astype(int)
annual['stkcd'] = annual['stkcd'].astype(int)
master['year'] = master['year'].astype(int)
annual['year'] = annual['year'].astype(int)

df = master.merge(annual, on=['stkcd', 'year'], how='left')
assert len(df) == 16967, f'Unexpected row count: {len(df)}'
assert df['province'].notna().all(), 'Missing province after merge!'

# Merge NBS price index
df = df.merge(df_px[['year', 'ppi_2015', 'cpi_2015']], on='year', how='left')
# Goods/Industrial sectors (B mining, C manufacturing, D utilities, E construction) -> PPI; others -> CPI
goods_mask = df['ind1_str'].isin(['B', 'C', 'D', 'E'])
df['sector_price_idx'] = np.where(goods_mask, df['ppi_2015'], df['cpi_2015'])
df['is_goods_ind'] = goods_mask.astype(int)

# Real deflated logs (base 2015 = 100)
df['lnY_real_sec'] = df['lnY_raw'] - np.log(df['sector_price_idx'] / 100.0)
df['lnK_real_sec'] = df['lnK_raw'] - np.log(df['sector_price_idx'] / 100.0)
df['lnYL_real_sec'] = df['lnY_real_sec'] - df['lnL_raw']
df['ln_assets_real_sec'] = df['ln_assets'] - np.log(df['sector_price_idx'] / 100.0)
df['ln_paidin_real_sec'] = df['ln_paidin_surp'] - np.log(df['sector_price_idx'] / 100.0)

# Real revenue growth within firm (diff of real lnY_real_sec)
df = df.sort_values(['stkcd', 'year']).reset_index(drop=True)
df['year_lag'] = df.groupby('stkcd')['year'].shift(1)
df['d_lnY_real_sec'] = np.where(
    df['year'] - df['year_lag'] == 1,
    df['lnY_real_sec'] - df.groupby('stkcd')['lnY_real_sec'].shift(1),
    np.nan
)
df.drop(columns=['year_lag'], inplace=True)

# Merge bailout fund province indicators
df = df.merge(df_bf[['province', 'bailout_prov_2018', 'bailout_early_oct2018']], on='province', how='left')
df['bailout_prov_2018'] = df['bailout_prov_2018'].fillna(0).astype(int)
df['bailout_early_oct2018'] = df['bailout_early_oct2018'].fillna(0).astype(int)
df['post2018'] = (df['year'] >= 2019).astype(int)

# Pre-2018 firm exposure (fixed firm-level characteristics: avg over 2015-2018)
pre18 = df[df['year'] <= 2018].groupby('stkcd').agg(
    lev_pre18=('Lev', 'mean'),
    cf_pre18=('Cashflow', 'mean'),
).reset_index()
lev_med = pre18['lev_pre18'].median()
cf_med = pre18['cf_pre18'].median()
pre18['highlev_pre18'] = (pre18['lev_pre18'] >= lev_med).astype(int)
pre18['lowcf_pre18'] = (pre18['cf_pre18'] <= cf_med).astype(int)
df = df.merge(pre18[['stkcd', 'highlev_pre18', 'lowcf_pre18', 'lev_pre18', 'cf_pre18']], on='stkcd', how='left')

# Treatment indicator D_it (absorbing initial entry)
df['D_it'] = ((df['gvar'] > 0) & (df['year'] >= df['gvar'])).astype(int)

# Leave-One-Out Peer State-Entry IVs
for gname, gcols in [
    ('p_ind1', ['province', 'ind1_str', 'year']),
    ('p_ind2', ['province', 'ind2_str', 'year']),
    ('prov',   ['province', 'year']),
]:
    grp_sum = df.groupby(gcols)['D_it'].transform('sum')
    grp_cnt = df.groupby(gcols)['D_it'].transform('count')
    other_cnt = grp_cnt - 1
    df[f'iv_loo_{gname}'] = np.where(other_cnt >= 3, (grp_sum - df['D_it']) / other_cnt, np.nan)
    df[f'n_other_{gname}'] = other_cnt

# Save Stata numeric-safe subset
df['prov_id'] = df['province'].astype('category').cat.codes + 1
keep_cols = [
    'stkcd', 'year', 'gvar', 'D_it', 'prov_id', 'ind1_id', 'ind2_id', 'is_goods_ind',
    'SOE_share', 'TE', 'PTE', 'SE', 'ROA', 'Lev', 'I_ltborrow', 'finexp_liab_w',
    'lnK_raw', 'lnL_raw', 'lnY_raw', 'lnYL_raw', 'ln_assets', 'ln_equity', 'ln_paidin_surp', 'ln_liab',
    'lnY_real_sec', 'lnK_real_sec', 'lnYL_real_sec', 'ln_assets_real_sec', 'ln_paidin_real_sec', 'd_lnY_real_sec',
    'ppi_2015', 'cpi_2015', 'sector_price_idx',
    'bailout_prov_2018', 'bailout_early_oct2018', 'post2018',
    'highlev_pre18', 'lowcf_pre18', 'lev_pre18', 'cf_pre18',
    'iv_loo_p_ind1', 'n_other_p_ind1', 'iv_loo_p_ind2', 'n_other_p_ind2', 'iv_loo_prov', 'n_other_prov',
]
# Keep only columns that exist
keep_cols = [c for c in keep_cols if c in df.columns]
out_dta = DATA_DIR / 'phase4_e4_e5_panel.dta'
df[keep_cols].to_stata(out_dta, write_index=False, version=118)
print(f'\nSaved {out_dta.name}: shape={df[keep_cols].shape}')
print('Summary of key new vars:')
print(f'  Goods/Industrial obs: {df["is_goods_ind"].sum()} ({df["is_goods_ind"].mean()*100:.1f}%)')
print(f'  Bailout 12-prov firms: {df.drop_duplicates("stkcd")["bailout_prov_2018"].sum()} / {df["stkcd"].nunique()}')
print(f'  Early Oct-2018 bailout firms: {df.drop_duplicates("stkcd")["bailout_early_oct2018"].sum()} / {df["stkcd"].nunique()}')
print(f'  Pre-2018 firms (for DDD): {df["highlev_pre18"].notna().sum()} obs, {df.dropna(subset=["highlev_pre18"])["stkcd"].nunique()} firms')
print(f'  iv_loo_p_ind1 non-null: {df["iv_loo_p_ind1"].notna().sum()} obs (mean={df["iv_loo_p_ind1"].mean():.4f})')
print(f'  iv_loo_p_ind2 non-null: {df["iv_loo_p_ind2"].notna().sum()} obs (mean={df["iv_loo_p_ind2"].mean():.4f})')
