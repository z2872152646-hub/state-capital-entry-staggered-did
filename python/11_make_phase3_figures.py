# -*- coding: utf-8 -*-
r"""Phase 3 Upgraded 600 DPI Figure 5-2:
6-panel Rambachan & Roth (2023) Delta^RM(Mbar) Sensitivity Bounds comparing:
  (a) ln(实收资本+资本公积)   [Mbar* = 1.21]
  (b) ln(所有者权益)          [Mbar* = 0.58]
  (c) 营业收入对数 (ln Y)     [Mbar* = 0.36]
  (d) 员工规模对数 (ln L)     [Mbar* = 0.26]
  (e) 资产负债率 (Lev)        [Mbar* = 0.35]
  (f) 综合技术效率 (TE)       [Mbar* = 0.09]
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / '04_实证结果与图表_output' / 'tables_csv'
FIG = ROOT / '04_实证结果与图表_output' / 'figures_600dpi'
FIG.mkdir(parents=True, exist_ok=True)


def plot_fig5_2_honestdid_6panel():
    df = pd.read_csv(OUT / 'phase3_e3_honestdid_rm_all.csv')
    bd = pd.read_csv(OUT / 'phase3_e3_honestdid_breakdown_all.csv')
    bd_map = {r['var']: float(r['mbar_star_hybrid']) for _, r in bd.iterrows()}

    panels = [
        ('ln_paidin_surp', '(a) 实收资本与资本公积对数', '#0b6e4f'),
        ('ln_equity',      '(b) 所有者权益对数',         '#2a9d8f'),
        ('lnY_raw',        '(c) 营业收入对数（ln Y）',   '#e76f51'),
        ('lnL_raw',        '(d) 员工规模对数（ln L）',   '#3d5a80'),
        ('Lev',            '(e) 资产负债率（Lev）',      '#6a4c93'),
        ('TE',             '(f) 综合技术效率（TE）',     '#1f4e79'),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    for ax, (var, title, col) in zip(axes.ravel(), panels):
        sub = df[df['var'] == var].sort_values('mbar')
        m = sub['mbar'].to_numpy(float)
        m_star = bd_map.get(var, np.nan)

        ax.axhline(0.0, color='#b22222', lw=1.0, ls='--')
        ax.fill_between(m, sub['id_lb'], sub['id_ub'], color=col, alpha=0.22,
                        label='最坏情形识别区间（Identified Set）')
        pt = sub['pt'].to_numpy(float)
        yerr_lo = np.maximum(pt - sub['hyb_lb'].to_numpy(float), 0.0)
        yerr_hi = np.maximum(sub['hyb_ub'].to_numpy(float) - pt, 0.0)
        ax.errorbar(m, pt, yerr=[yerr_lo, yerr_hi], fmt='o', color=col, ecolor=col,
                    elinewidth=1.7, capsize=3.5, ms=4.3,
                    label='95% 稳健置信区间（ARP Hybrid C-LF）')

        if np.isfinite(m_star):
            ax.axvline(m_star, color='#555555', lw=0.9, ls=':')
            ax.set_title(f'{title}  [击穿值 $\\bar{{M}}^* = {m_star:.2f}$]',
                         fontsize=10.0, fontweight='bold', pad=7)
        else:
            ax.set_title(title, fontsize=10.0, fontweight='bold', pad=7)
        ax.set_xlabel('相对偏离约束倍数 $\\bar{M}$', fontsize=8.8)
        ax.set_ylabel('处理后平均效应（Post_avg）', fontsize=8.8)
        ax.set_xticks(m)
        ax.set_xticklabels([f'{x:.2f}' for x in m], fontsize=7.6)
        ax.grid(True, ls=':', alpha=0.45)
        ax.legend(loc='best', fontsize=7.0, frameon=True, framealpha=0.92)

    plt.tight_layout()
    for ext in ['.png', '.pdf']:
        fig.savefig(FIG / f'fig5_2_honestdid_rm{ext}', dpi=600, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)
    print('Saved upgraded 6-panel fig5_2_honestdid_rm.png/.pdf (600 DPI)')


if __name__ == '__main__':
    plot_fig5_2_honestdid_6panel()
