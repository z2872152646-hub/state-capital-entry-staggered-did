# -*- coding: utf-8 -*-
"""按正文口径重建净进入事件：SOE_share 由 <1% 升至 >=1%。

剔除首个可观测年份已经 >=1% 的左删失企业，以及首次进入跨越多个日历年份、
无法精确定年的企业。输出清洗面板、样本递减表、处理队列和非吸收态审计。
"""
from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent.parent.parent / '01_分析面板数据_dta'
d = pd.read_stata(P / 'panel_csdid_final.dta').sort_values(['stkcd', 'year']).copy()
initial_obs, initial_firms = len(d), d.stkcd.nunique()
state = (d.SOE_share >= 1).astype(int)
prev_state = state.groupby(d.stkcd).shift()
prev_year = d.groupby('stkcd').year.shift()
gap = d.year - prev_year

left_rows = state.eq(1) & prev_state.isna()
left_ids = set(d.loc[left_rows, 'stkcd'])
entry_rows = state.eq(1) & prev_state.eq(0)
entry = d.loc[entry_rows].assign(gap=gap[entry_rows]).groupby('stkcd').agg(
    first_entry=('year', 'min'), entry_gap=('gap', 'first'))
ambiguous_ids = set(entry.index[entry.entry_gap != 1])
exact_entry = entry.drop(index=list(ambiguous_ids), errors='ignore').first_entry

clean_left = d[~d.stkcd.isin(left_ids)].copy()
clean = clean_left[~clean_left.stkcd.isin(ambiguous_ids)].copy()
clean['first_treat'] = clean.stkcd.map(exact_entry)
clean['ever'] = clean.first_treat.notna().astype(int)
clean = clean.drop(columns=[c for c in ['post', 'did'] if c in clean.columns], errors='ignore')

# 统一变量口径：Cashflow 为经营现金流净额/总资产；最终样本内 1%/99% 缩尾。
assets = pd.read_stata(P / 'panel_day1.dta')[['stkcd', 'year', 'assets']]
clean = clean.merge(assets, on=['stkcd', 'year'], how='left', validate='one_to_one')
assert clean.assets.notna().all() and (clean.assets > 0).all()
clean['Cashflow'] = clean.Cashflow / clean.assets
clean['SA'] = clean.SA.abs()
winsor_vars = ['ROA', 'ROE', 'Growth', 'Lev', 'Size', 'Cashflow', 'Indep', 'Sep', 'RD']
cutoffs = []
for v in winsor_vars:
    lo, hi = clean[v].quantile([0.01, 0.99])
    clean[v] = clean[v].clip(lo, hi)
    cutoffs.append(dict(variable=v, p1=lo, p99=hi))
pd.DataFrame(cutoffs).to_csv(P / 'winsor_cutoffs_clean.csv', index=False)
clean = clean.drop(columns=['assets'])
clean.to_stata(P / 'panel_csdid_clean.dta', write_index=False, version=117)

flow = pd.DataFrame([
    dict(step='原始可用面板', excluded_firms=0, remaining_firms=initial_firms, remaining_obs=initial_obs),
    dict(step='剔除首个可观测年份持股已达1%的左删失企业', excluded_firms=len(left_ids),
         remaining_firms=clean_left.stkcd.nunique(), remaining_obs=len(clean_left)),
    dict(step='再剔除跨年份缺口、无法精确定年的进入企业', excluded_firms=len(ambiguous_ids - left_ids),
         remaining_firms=clean.stkcd.nunique(), remaining_obs=len(clean)),
])
flow.to_csv(P / 'sample_flow_clean.csv', index=False)

ft = clean.groupby('stkcd').first_treat.first()
cohorts = ft.dropna().astype(int).value_counts().sort_index().rename_axis('first_treat').reset_index(name='firms')
cohorts.to_csv(P / 'treatment_cohorts_clean.csv', index=False)
post = clean[clean.first_treat.notna() & (clean.year >= clean.first_treat)]
exit_below1 = post.groupby('stkcd').SOE_share.apply(lambda s: (s < 1).any())
audit = pd.DataFrame({'first_treat': ft.dropna(), 'exit_below1': exit_below1})
audit.to_csv(P / 'treatment_absorbing_audit.csv')

never_ids = set(ft[ft.isna()].index)
composition = pd.DataFrame([
    dict(group='首次达到1%的处理企业', firms=int(ft.notna().sum())),
    dict(group='样本期内未达到1%的对照企业', firms=int(ft.isna().sum())),
    dict(group='处理后持续达到1%的企业', firms=int((~audit.exit_below1).sum())),
    dict(group='处理后曾跌回1%以下的企业', firms=int(audit.exit_below1.sum())),
])
composition.to_csv(P / 'sample_composition_clean.csv', index=False)
for name, mask in [('stay', ~audit.exit_below1), ('exit', audit.exit_below1)]:
    ids = set(audit[mask].index) | never_ids
    sub = clean[clean.stkcd.isin(ids)].copy()
    sub['gvar'] = sub.first_treat.fillna(0)
    sub.to_stata(P / f'panel_clean_{name}.dta', write_index=False, version=117)

print(flow.to_string(index=False))
print('\n' + composition.to_string(index=False))
print('\n处理队列：\n' + cohorts.to_string(index=False))
print(f'\n非吸收态比例：{audit.exit_below1.mean():.2%}')
