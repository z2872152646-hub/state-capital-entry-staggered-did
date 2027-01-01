# -*- coding: utf-8 -*-
r"""Generate publication-grade 600 DPI figures (PNG + vector PDF) for Phase 1 Audit & Paper.

Outputs in 01_分析面板数据_dta / 04_实证结果与图表_output\figures\:
  1. fig_first_stage_soe.png/.pdf          : Task 4.1 Unconditional first-stage SOE_share & I(>=1%) path
  2. fig5_1_event_study_symmetric.png/.pdf : Task 4.3 Updated Fig 5-1 with Symmetric Non-Attrition comparison
  3. fig5_2_honestdid_rm.png/.pdf          : Task 6   Formal Rambachan-Roth (2023) Delta^RM(Mbar) 95% robust CIs

Run with: python make_phase1_figures.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / '04_实证结果与图表_output' / 'tables_csv'
FIG = ROOT / '04_实证结果与图表_output' / 'figures_600dpi'
FIG.mkdir(parents=True, exist_ok=True)

# Clean Chinese academic typography (Windows SimHei / Microsoft YaHei)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['xtick.major.width'] = 0.8
plt.rcParams['ytick.major.width'] = 0.8


def parse_event_csv(path):
    df = pd.read_csv(path)
    rows = []
    post_avg = None
    for _, r in df.iterrows():
        t = str(r['term']).strip()
        if t == 'Post_avg':
            post_avg = (float(r['b']), float(r['se']), float(r['pvalue']))
            continue
        if t.startswith('Tm'):
            e = -int(t[2:])
        elif t.startswith('Tp'):
            e = int(t[2:])
        else:
            continue
        b = float(r['b']) if pd.notna(r['b']) else 0.0
        se = float(r['se']) if pd.notna(r['se']) else 0.0
        pv = float(r['pvalue']) if pd.notna(r['pvalue']) else np.nan
        rows.append(dict(e=e, b=b, se=se, p=pv,
                         ci_lo=b - 1.959964 * se, ci_hi=b + 1.959964 * se))
    ev = pd.DataFrame(rows).sort_values('e').reset_index(drop=True)
    return ev, post_avg


def plot_first_stage():
    ev_share, pa_share = parse_event_csv(OUT / 'task4_event_SOE_share.csv')
    ev_ind, pa_ind = parse_event_csv(OUT / 'task4_event_I_SOE_1pct.csv')

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel (a): SOE_share (%)
    ax = axes[0]
    ax.axhline(0, color='#666666', lw=0.8, ls='-')
    ax.axvline(-0.5, color='#888888', lw=0.9, ls='--')
    ax.fill_between(ev_share['e'], ev_share['ci_lo'], ev_share['ci_hi'],
                    color='#1f4e79', alpha=0.18, label='95% 逐点置信区间')
    ax.plot(ev_share['e'], ev_share['b'], '-o', color='#1f4e79', lw=2.0, ms=5.5, label='ATT 点估计')
    for _, r in ev_share[ev_share['e'] >= 0].iterrows():
        ox = 14 if int(r['e']) == 1 else 0
        ax.annotate(f"{r['b']:.2f}%", (r['e'], r['b']), textcoords='offset points',
                    xytext=(ox, 8), ha='center', fontsize=8.5, color='#1f4e79', fontweight='bold')
    ax.set_title('(a) 国有资本合计持股比例（SOE_share，%）', fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel('相对首次进入年份（事件时间 e，基期 e = −1）', fontsize=9.5)
    ax.set_ylabel('持股比例变动（百分点）', fontsize=9.5)
    ax.set_xticks(range(-4, 6))
    ax.grid(True, ls=':', alpha=0.45)
    ax.legend(loc='upper left', fontsize=8.5, frameon=True)

    # Panel (b): I(SOE_share >= 1%)
    ax = axes[1]
    ax.axhline(0, color='#666666', lw=0.8, ls='-')
    ax.axvline(-0.5, color='#888888', lw=0.9, ls='--')
    ax.fill_between(ev_ind['e'], ev_ind['ci_lo'], ev_ind['ci_hi'],
                    color='#9e2a2b', alpha=0.18, label='95% 逐点置信区间')
    ax.plot(ev_ind['e'], ev_ind['b'], '-s', color='#9e2a2b', lw=2.0, ms=5.5, label='ATT 点估计')
    for _, r in ev_ind[ev_ind['e'] >= 0].iterrows():
        ox = 16 if int(r['e']) == 1 else 0
        ax.annotate(f"{100*r['b']:.1f}%", (r['e'], r['b']), textcoords='offset points',
                    xytext=(ox, 8), ha='center', fontsize=8.5, color='#9e2a2b', fontweight='bold')
    ax.set_title('(b) 国有持股维持在位概率 I(SOE_share ≥ 1%)', fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel('相对首次进入年份（事件时间 e，基期 e = −1）', fontsize=9.5)
    ax.set_ylabel('在位概率变动', fontsize=9.5)
    ax.set_xticks(range(-4, 6))
    ax.set_ylim(-0.08, 1.15)
    ax.grid(True, ls=':', alpha=0.45)
    ax.legend(loc='upper left', fontsize=8.5, frameon=True)

    plt.tight_layout()
    for ext in ['.png', '.pdf']:
        fig.savefig(FIG / f'fig_first_stage_soe{ext}', dpi=600, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)
    print('Saved fig_first_stage_soe.png/.pdf')


def plot_fig5_1_symmetric():
    # Full sample TE event study (from data/interim or phase1 export — let's use exact Phase 1 honest_b_TE & honest_V_TE)
    b_full = pd.read_csv(OUT / 'honest_b_TE.csv')
    V_full = pd.read_csv(OUT / 'honest_V_TE.csv').drop(columns=['term']).to_numpy(float)
    se_full = np.sqrt(np.maximum(np.diag(V_full), 0.0))
    rows_f = []
    pa_full = None
    for i, r in b_full.iterrows():
        t = str(r['term']).strip()
        if t == 'Post_avg':
            pa_full = (float(r['b']), float(se_full[i]))
            continue
        if t.startswith('Tm'):
            e = -int(t[2:])
        elif t.startswith('Tp'):
            e = int(t[2:])
        else:
            continue
        rows_f.append(dict(e=e, b=float(r['b']), se=float(se_full[i])))
    ev_full = pd.DataFrame(rows_f).sort_values('e')

    ev_asym, pa_asym = parse_event_csv(OUT / 'task4_event_TE_asym185.csv')
    ev_sym10, pa_sym10 = parse_event_csv(OUT / 'task4_event_TE_sym10yr.csv')
    ev_sym7, pa_sym7 = parse_event_csv(OUT / 'task4_event_TE_sym7yr.csv')

    # Cohort-matched exact 7-year symmetric check
    cm = pd.read_csv(OUT / 'task4_sym_cohort_matched.csv')
    cm_rows = []
    pa_cm = None
    for _, r in cm.iterrows():
        t = str(r['term'])
        if t.startswith('e='):
            cm_rows.append(dict(e=int(t[2:]), b=float(r['att']), se=float(r['boot_se'])))
        elif t == 'Post_avg(0..5)':
            pa_cm = (float(r['att']), float(r['boot_se']))
    cm_rows.append(dict(e=-1, b=0.0, se=0.0))
    ev_cm = pd.DataFrame(cm_rows).sort_values('e')

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.axhline(0, color='#555555', lw=0.8)
    ax.axvline(-1, color='#888888', lw=0.9, ls=':')
    ax.text(-0.92, 0.0028, '基期 (e = −1)', fontsize=8.5, color='#666666')

    ax.plot(ev_full['e'], ev_full['b'], '-o', color='#b22222', lw=2.1, ms=5.5,
            label=f"全样本 628 处理 / 2,201 对照（处理后均值 = {pa_full[0]:+.5f}）")
    ax.plot(ev_asym['e'], ev_asym['b'], '--s', color='#7f7f7f', lw=1.6, ms=4.8, alpha=0.85,
            label=f"原非对称无流失 185 处理 / 2,201 对照（处理后均值 = {pa_asym[0]:+.5f}）")
    ax.plot(ev_sym10['e'], ev_sym10['b'], '-^', color='#1f4e79', lw=2.1, ms=5.8,
            label=f"严格对称无流失 185 处理 / 323 十年连续对照（处理后均值 = {pa_sym10[0]:+.5f}）")
    ax.fill_between(ev_sym10['e'], ev_sym10['ci_lo'], ev_sym10['ci_hi'],
                    color='#1f4e79', alpha=0.12)
    ax.plot(ev_cm['e'], ev_cm['b'], '-.D', color='#2a9d8f', lw=1.9, ms=5.0,
            label=f"逐队列匹配7年对称无流失（处理后均值 = {pa_cm[0]:+.5f}）")

    ax.set_xlabel('事件时间（相对首次进入年份，省略基期 e = −1）', fontsize=9.5)
    ax.set_ylabel('综合技术效率（TE）平均处理效应（ATT）', fontsize=9.5)
    ax.set_xticks(range(-4, 6))
    ax.grid(True, ls=':', alpha=0.45)
    ax.legend(loc='lower left', fontsize=8.2, frameon=True, framealpha=0.95)
    plt.tight_layout()
    for ext in ['.png', '.pdf']:
        fig.savefig(FIG / f'fig5_1_event_study_symmetric{ext}', dpi=600, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)
    print('Saved fig5_1_event_study_symmetric.png/.pdf')


def plot_fig5_2_honestdid():
    df = pd.read_csv(OUT / 'task6_honestdid_rm_results.csv')
    bd = pd.read_csv(OUT / 'task6_honestdid_breakdown.csv')
    bd_map = {r['var']: float(r['mbar_star_hybrid']) for _, r in bd[bd['target'] == 'Post_avg'].iterrows()}

    panels = [
        ('TE', '(a) 综合技术效率（TE）', '#1f4e79'),
        ('lnL_raw', '(b) 员工规模对数（ln L）', '#2a9d8f'),
        ('lnY_raw', '(c) 营业收入对数（ln Y）', '#e76f51'),
        ('Lev', '(d) 资产负债率（Lev）', '#6a4c93'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
    for ax, (var, title, col) in zip(axes.ravel(), panels):
        sub = df[(df['var'] == var) & (df['target'] == 'Post_avg')].sort_values('mbar')
        m = sub['mbar'].to_numpy(float)
        m_star = bd_map.get(var, np.nan)

        ax.axhline(0.0, color='#b22222', lw=1.0, ls='--')
        # Identified set ribbon
        ax.fill_between(m, sub['id_lb'], sub['id_ub'], color=col, alpha=0.22, label='最坏情形识别区间（Identified Set）')
        # 95% Hybrid (C-LF) robust CI error bars
        pt = sub['pt'].to_numpy(float)
        yerr_lo = np.maximum(pt - sub['hyb_lb'].to_numpy(float), 0.0)
        yerr_hi = np.maximum(sub['hyb_ub'].to_numpy(float) - pt, 0.0)
        ax.errorbar(m, pt, yerr=[yerr_lo, yerr_hi], fmt='o', color=col, ecolor=col,
                    elinewidth=1.8, capsize=4.0, ms=4.8, label='95% 稳健置信区间（ARP Hybrid C-LF）')

        if np.isfinite(m_star):
            ax.axvline(m_star, color='#555555', lw=0.9, ls=':')
            ax.set_title(f'{title}   [击穿值 $\\bar{{M}}^* = {m_star:.2f}$]', fontsize=10.5, fontweight='bold', pad=7)
        else:
            ax.set_title(title, fontsize=10.5, fontweight='bold', pad=7)
        ax.set_xlabel('相对偏离约束倍数 $\\bar{M}$', fontsize=9)
        ax.set_ylabel('处理后平均效应（Post_avg）', fontsize=9)
        ax.set_xticks(m)
        ax.set_xticklabels([f'{x:.2f}' for x in m], fontsize=8)
        ax.grid(True, ls=':', alpha=0.45)
        ax.legend(loc='best', fontsize=7.8, frameon=True, framealpha=0.92)

    plt.tight_layout()
    for ext in ['.png', '.pdf']:
        fig.savefig(FIG / f'fig5_2_honestdid_rm{ext}', dpi=600, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)
    print('Saved fig5_2_honestdid_rm.png/.pdf')


def main():
    plot_first_stage()
    plot_fig5_1_symmetric()
    plot_fig5_2_honestdid()
    print('ALL_FIGURES_600DPI_DONE')


if __name__ == '__main__':
    main()
