from pathlib import Path
"""
build_panel.py  --  construct the master analysis panel from local CSMAR files.

Everything is read from files that already exist on this machine
(see 论文统一数据清单.md and the Downloads audit).  Nothing is downloaded.

SOURCES
-------
raw/资产负债表101336919__FS_Combas.xlsx   FS_Combas   balance sheet, all accounts
raw/利润表095733468__FS_Comins.xlsx      FS_Comins   income statement, all accounts
raw/十大股东...__HLD_Shareholders.xlsx   HLD_Shareholders  top-10 shareholders (part 1)
raw/十大股东...__HLD_Shareholders1.xlsx  HLD_Shareholders  top-10 shareholders (part 2)
raw/上市公司控制人...__HLD_Contrshr.xlsx  HLD_Contrshr      controlling shareholder
Desktop/.../EN_EquityNatureAll.xlsx      equity nature incl. Hierarchy, Seperation
Desktop/.../上市公司基本信息年度表_简化版.dta  company info (industry, province, STPT...)
Desktop/中国经济研究论文/员工结构、员工学历.dta            employee structure

CSMAR xlsx layout: row 0 = variable names, row 1 = Chinese labels, row 2 = units,
data starts at row 3 (index 2 after dropping the header block).

OUTPUT
------
data/interim/panel_annual.csv     annual master panel (the analysis file)
data/interim/treatment_events.csv  firm-year state-state panel for DID

Run:  python build_panel.py
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from python_calamine import CalamineWorkbook  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data", "raw")
INTERIM = os.path.join(ROOT, "data", "interim")
os.makedirs(INTERIM, exist_ok=True)

DESKTOP = os.environ.get('PROJECT_DATA_DIR', str(Path(__file__).resolve().parent.parent / 'data'))
FAIR = os.path.join(DESKTOP, "2024-2003年上市公司企业公平竞争审查制度")
EMP = os.path.join(DESKTOP, "中国经济研究论文", "员工结构、员工学历.dta")

# ---- CSMAR account codes we actually use ------------------------------
BS = {                       # balance sheet
    "assets":      "A001000000",   # 资产总计
    "liab":        "A002000000",   # 负债合计
    "cur_assets":  "A001100000",   # 流动资产合计
    "cur_liab":    "A002100000",   # 流动负债合计
    "equity":      "A003000000",   # 所有者权益合计
    "equity_par":  "A003100000",   # 归属于母公司所有者权益合计
    "fixed":       "A001212000",   # 固定资产净额
    "cip":         "A001213000",   # 在建工程净额
    "intangible":  "A001218000",   # 无形资产净额
    "rd_cap":      "A001219000",   # 开发支出
    "cash":        "A001101000",   # 货币资金
}
IS = {                       # income statement
    "revenue":     "B001101000",   # 营业收入
    "op_revenue":  "B001100000",   # 营业总收入
    "net_profit":  "B002000000",   # 净利润
    "np_parent":   "B002000101",   # 归属于母公司所有者的净利润
    "rnd":         "B001216000",   # 研发费用
    "subsidy":     "B001305000",   # 其他收益 (政府补助)
    "op_profit":   "B001300000",   # 营业利润
    "pretax":      "B001000000",   # 利润总额
    "fin_exp":     "B001211000",   # 财务费用
    "admin_exp":   "B001210000",   # 管理费用
    "sell_exp":    "B001209000",   # 销售费用
    "opcost":      "B001201000",   # 营业成本
}

STKCD_COL = "Stkcd"


def load_csmar(path, usecols=None):
    """Read a CSMAR .xlsx into a DataFrame with variable names as columns.

    Big files are cached as pickle next to the source so re-runs are fast.
    """
    if not os.path.exists(path):
        return None
    cache = path + ".cols.pkl"
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        df = pd.read_pickle(cache)
        if usecols:
            keep = [c for c in usecols if c in df.columns]
            df = df[keep]
        return df
    wb = CalamineWorkbook.from_path(path)
    df = pd.DataFrame(wb.get_sheet_by_name("sheet1").to_python(skip_empty_area=False))
    df.columns = df.iloc[0].astype(str).str.strip()
    df = df.iloc[2:].reset_index(drop=True)          # drop label + unit rows
    df = df[df[STKCD_COL].astype(str).str.match(r"^\d{6}$")]   # drop unit/label rows
    df[STKCD_COL] = df[STKCD_COL].astype(str)
    df.to_pickle(cache)
    if usecols:
        keep = [c for c in usecols if c in df.columns]
        df = df[keep]
    return df


def to_year(s):
    y = pd.to_datetime(s, errors="coerce").dt.year
    return y.astype("Int64")


def pick_file(*names):
    for n in names:
        p = os.path.join(RAW, n)
        if os.path.exists(p):
            return p
    return None


# ======================================================================
# 1. balance sheet
# ======================================================================
def build_balance():
    p = pick_file("资产负债表101336919__FS_Combas.xlsx")
    if p is None:
        print("[!] balance sheet not found")
        return None
    cols = [STKCD_COL, "Accper", "Typrep"] + list(BS.values())
    df = load_csmar(p, cols)
    df["year"] = to_year(df["Accper"])
    df = df[df["Typrep"].astype(str).str.strip() == "A"]   # consolidated
    df = df[df["year"] >= 2014]
    for k, v in BS.items():
        df[k] = pd.to_numeric(df[v], errors="coerce")
    # 剔除资产负债表内部不一致的观测（资产 ≠ 负债+权益）
    df = df[df["assets"] > 0]
    df["bs_check"] = (df["liab"] + df["equity"] - df["assets"]).abs() / df["assets"]
    df.loc[df["bs_check"] > 0.01, ["liab", "equity"]] = np.nan
    out = df[[STKCD_COL, "year"] + list(BS.keys())].copy()
    out = out.drop_duplicates(subset=[STKCD_COL, "year"], keep="last")
    print(f"[BS] rows={len(out):,} firms={out[STKCD_COL].nunique():,} "
          f"years={int(out.year.min())}-{int(out.year.max())}")
    return out.rename(columns={STKCD_COL: "stkcd"})


# ======================================================================
# 2. income statement
# ======================================================================
def build_income():
    p = pick_file("利润表095733468(仅供暨南大学使用)__FS_Comins.xlsx")
    if p is None:
        print("[!] income statement not found")
        return None
    cols = [STKCD_COL, "Accper", "Typrep"] + list(IS.values())
    df = load_csmar(p, cols)
    df["year"] = to_year(df["Accper"])
    df = df[df["Typrep"].astype(str).str.strip() == "A"]
    df = df[df["year"] >= 2014]
    for k, v in IS.items():
        df[k] = pd.to_numeric(df[v], errors="coerce")
    df = df[df["revenue"].notna()]
    out = df[[STKCD_COL, "year"] + list(IS.keys())].copy()
    out = out.drop_duplicates(subset=[STKCD_COL, "year"], keep="last")
    print(f"[IS] rows={len(out):,} firms={out[STKCD_COL].nunique():,} "
          f"years={int(out.year.min())}-{int(out.year.max())}")
    return out.rename(columns={STKCD_COL: "stkcd"})


# ======================================================================
# 3. treatment variable from top-10 shareholders
# ======================================================================
SOE_NATURE = {"国有法人", "国家"}
# 剔除社保基金 / 汇金 / 证金 —— 旧论文已用过的收紧口径
EXCLUDE_KEYS = ("社会保险基金", "社保基金", "中国证券金融", "汇金", "证金",
                "中央汇金", "中国信达", "中国长城")


def build_treatment():
    parts = []
    for n in ["十大股东文件105303273(仅供暨南大学使用)__HLD_Shareholders.xlsx",
              "十大股东文件105303273(仅供暨南大学使用)__HLD_Shareholders1.xlsx"]:
        p = os.path.join(RAW, n)
        if not os.path.exists(p):
            continue
        df = load_csmar(p, ["Stkcd", "Reptdt", "S0301a", "S0306a", "S0304a",
                             "ShareholderNature"])
        df["Reptdt"] = df["Reptdt"].astype(str)
        df = df[df["Reptdt"].str.match(r"^\d{4}-\d{2}-\d{2}$")]
        df["year"] = df["Reptdt"].str.slice(0, 4).astype(int)
        parts.append(df)
    if not parts:
        print("[!] shareholder files not found")
        return None
    sh = pd.concat(parts, ignore_index=True)
    sh["hold"] = pd.to_numeric(sh["S0304a"], errors="coerce")
    sh["rank"] = pd.to_numeric(sh["S0306a"], errors="coerce")
    sh["name"] = sh["S0301a"].astype(str).str.strip()
    sh["nature"] = sh["ShareholderNature"].astype(str).str.strip()
    sh = sh.drop_duplicates(subset=["Stkcd", "Reptdt", "rank"])

    # --- year-end snapshot only (12-31) --------------------------------
    ye = sh[sh["Reptdt"].str.endswith("-12-31")].copy()
    print(f"[SH] all rows={len(sh):,}  year-end rows={len(ye):,}")

    # --- classify state shareholders -----------------------------------
    ye["is_soe"] = ye["nature"].isin(SOE_NATURE).astype(int)
    ye["excluded"] = ye["name"].str.contains("|".join(EXCLUDE_KEYS), regex=True)
    ye["is_soe_clean"] = ((ye["is_soe"] == 1) & (~ye["excluded"])).astype(int)

    g = ye.groupby(["Stkcd", "year"]).agg(
        soe_share=("is_soe", "sum"),
        soe_share_clean=("is_soe_clean", "sum"),
        soe_rank1=("rank", "min"),
        n_soe=("is_soe", "sum"),
    ).reset_index()
    # soe_rank1 must be the rank of a state shareholder, not the global min rank
    r1 = ye[ye["is_soe"] == 1].groupby(["Stkcd", "year"])["rank"].min()
    g["soe_rank1"] = g.set_index(["Stkcd", "year"]).index.map(r1)
    g["soe_rank1"] = g["soe_rank1"].fillna(99)

    g = g.rename(columns={"Stkcd": "stkcd"})
    g["soe_share"] = g["soe_share"].fillna(0.0)
    g["soe_share_clean"] = g["soe_share_clean"].fillna(0.0)
    g["soe_rank1"] = g["soe_rank1"].fillna(99)

    # ---------------------------------------------------------------
    # IDENTIFY THE ENTRY EVENT, NOT THE OWNERSHIP STATE
    #
    # A naive "ever has a state shareholder" definition is WRONG here:
    # 52.7% of firms already had a state shareholder in 2015, the first
    # year of usable data.  Those firms are LEFT-TRUNCATED -- we cannot
    # observe when the state capital arrived, so they carry no
    # identifiable treatment date.
    #
    # The correct event is an ENTRY: the firm transitions from
    # "no state shareholder" to "has one".  Firms already holding state
    # capital in the first observed year are ALWAYS-TREATED and are
    # excluded from the treatment group (they are kept in the panel with
    # ever=0 for the never-treated comparison, and reported separately).
    # ---------------------------------------------------------------
    g = g.sort_values(["stkcd", "year"]).reset_index(drop=True)
    g["soe_present"] = (g["soe_share_clean"] >= 1.0).astype(int)
    g["soe_rank1_present"] = (g["soe_rank1"] == 1).astype(int)

    g["prev_present"] = g.groupby("stkcd")["soe_present"].shift(1)
    g["entry"] = ((g["soe_present"] == 1) &
                  ((g["prev_present"].isna()) | (g["prev_present"] == 0))).astype(int)
    # rows whose previous row is missing => first observed year
    g["first_obs"] = g["prev_present"].isna().astype(int)
    # an "entry" in the very first observed year is indistinguishable from
    # left truncation -> treat as always-treated, not as an event
    g.loc[g["first_obs"] == 1, "entry"] = 0
    g["always_treated"] = ((g["first_obs"] == 1) &
                            (g["soe_present"] == 1)).astype(int)

    g["prev_rank1"] = g.groupby("stkcd")["soe_rank1_present"].shift(1)
    g["entry_ctrl"] = ((g["soe_rank1_present"] == 1) &
                       ((g["prev_rank1"].isna()) | (g["prev_rank1"] == 0))).astype(int)
    g.loc[g["first_obs"] == 1, "entry_ctrl"] = 0
    g["always_treated_ctrl"] = ((g["first_obs"] == 1) &
                                (g["soe_rank1_present"] == 1)).astype(int)

    ft = g[g["entry"] == 1].groupby("stkcd")["year"].min().rename("first_treat")
    ft2 = g[g["entry_ctrl"] == 1].groupby("stkcd")["year"].min().rename("first_treat_ctrl")

    g = g.merge(ft, on="stkcd", how="left")
    g = g.merge(ft2, on="stkcd", how="left")
    g["ever"] = g["first_treat"].notna().astype(int)
    g["ever_ctrl"] = g["first_treat_ctrl"].notna().astype(int)
    g["post"] = (g["year"] >= g["first_treat"]).fillna(False).astype(int)
    g["post_ctrl"] = (g["year"] >= g["first_treat_ctrl"]).fillna(False).astype(int)
    g["did"] = g["ever"] * g["post"]
    g["did_ctrl"] = g["ever_ctrl"] * g["post_ctrl"]

    at = g.groupby("stkcd")["always_treated"].max()
    atc = g.groupby("stkcd")["always_treated_ctrl"].max()
    print(f"[TREAT] entry-treated firms = {int(g.groupby('stkcd').ever.max().sum()):,}")
    print(f"[TREAT] always-treated (left-truncated) firms = {int(at.sum()):,}")
    print(f"[TREAT] never-treated firms = {int((g.groupby('stkcd').ever.max() == 0).sum()) - at.sum():,}")
    print(f"[TREAT] ctrl口径: entry={int(g.groupby('stkcd').ever_ctrl.max().sum()):,} "
          f"always={int(atc.sum()):,}")
    print(f"[TREAT] first_treat years="
          f"{sorted(g.loc[g.ever==1,'first_treat'].dropna().unique().astype(int))}")
    return g


# ======================================================================
# 4. company info + equity nature + employees
# ======================================================================
def build_company():
    p = os.path.join(FAIR, "上市公司基本信息年度表_简化版.dta")
    df = pd.read_stata(p)
    df.columns = [c.lower() for c in df.columns]
    keep = [c for c in ["symbol", "id", "year", "shortname", "industry1", "industry2",
                         "industryname", "stpt", "金融业", "east", "west", "mid",
                         "province", "city", "provincecode", "citycode",
                         "listingdate", "establishdate", "mainbusiness"]
             if c in df.columns]
    df = df[keep].copy()
    idcol = "symbol" if "symbol" in df.columns else "id"
    df["stkcd"] = df[idcol].astype(str).str.zfill(6)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    out = df[["stkcd", "year"] + [c for c in keep if c not in ("stkcd", "year", idcol)]].copy()
    if "mainbusiness" in out.columns:
        # 主营业务常是超长文本，截断以控制文件体积
        out["mainbusiness"] = out["mainbusiness"].astype(str).str.slice(0, 300)
    print(f"[CO] rows={len(out):,} cols={list(out.columns)}")
    return out


def build_equity():
    p = os.path.join(FAIR, "EN_EquityNatureAll.xlsx")
    wb = CalamineWorkbook.from_path(p)
    df = pd.DataFrame(wb.get_sheet_by_name(wb.sheet_names[0]).to_python(skip_empty_area=False))
    df.columns = df.iloc[0].astype(str).str.strip()
    df = df.iloc[2:].reset_index(drop=True)
    idcol = next((c for c in df.columns if c.lower() in ("symbol", "stkcd", "code")), None)
    ycol = next((c for c in df.columns
                 if c.lower() in ("enddate", "year", "reportdate", "reptdt")), None)
    if ycol is None:
        raise RuntimeError(f"year column not found in equity file; cols={list(df.columns)}")
    df = df[df[idcol].astype(str).str.match(r"^\d{6}$")]
    df["stkcd"] = df[idcol].astype(str).str.zfill(6)
    df["year"] = pd.to_numeric(pd.to_datetime(df[ycol], errors="coerce").dt.year,
                               errors="coerce").astype("Int64")
    wanted = ["ActualControllerName", "ActualControllerNatureID", "SharesNature",
              "EquityNature", "EquityNatureID", "Hierarchy", "Seperation",
              "TopTenHoldersRate", "LargestHolder", "LargestHolderRate"]
    cols = [c for c in wanted if c in df.columns]
    out = df[["stkcd", "year"] + cols].copy()
    out = out.drop_duplicates(subset=["stkcd", "year"], keep="last")
    print(f"[EQ] rows={len(out):,} cols={cols}")
    return out


def build_employees():
    if not os.path.exists(EMP):
        return None
    df = pd.read_stata(EMP)
    job = ["生产人员人数", "销售人员人数", "客服人员人数", "技术人员人数",
           "财务人员人数", "人事人员人数", "行政人员人数", "综合管理人员人数",
           "风控稽核人员人数", "采购仓储人员人数", "其它专业人员人数"]
    job = [j for j in job if j in df.columns]
    df["emp_total"] = df[job].sum(axis=1, min_count=1)
    df["emp_prod"] = df.get("生产人员人数")
    df["emp_tech"] = df.get("技术人员人数")
    df["emp_admin"] = df[[c for c in ["行政人员人数", "综合管理人员人数",
                                      "人事人员人数", "财务人员人数"] if c in df.columns]].sum(axis=1, min_count=1)
    df["stkcd"] = df["stkcd"].astype(str).str.zfill(6)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    cols = ["emp_total", "emp_prod", "emp_tech", "emp_admin"]
    out = df[["stkcd", "year"] + cols].copy()
    out = out.drop_duplicates(subset=["stkcd", "year"], keep="last")
    print(f"[EMP] rows={len(out):,} firms={out.stkcd.nunique():,} "
          f"valid emp_total={int(out.emp_total.notna().sum()):,}")
    return out


def build_controller():
    p = pick_file("上市公司控制人文件105327083(仅供暨南大学使用)__HLD_Contrshr.xlsx")
    if p is None:
        return None
    df = load_csmar(p, ["Stkcd", "Reptdt", "S0701a", "S0702a", "S0701b"])
    df["year"] = to_year(df["Reptdt"])
    df = df[df["year"] >= 2014]
    df = df.rename(columns={"Stkcd": "stkcd", "S0701a": "ctrl_std",
                            "S0702a": "ctrl_direct", "S0701b": "ctrl_actual"})
    df = df.drop_duplicates(subset=["stkcd", "year"], keep="last")
    print(f"[CTRL] rows={len(df):,}")
    return df[["stkcd", "year", "ctrl_std", "ctrl_direct", "ctrl_actual"]]


# ======================================================================
# main
# ======================================================================
def main():
    parts = {}

    parts["bs"] = build_balance()
    parts["is"] = build_income()
    parts["treat"] = build_treatment()
    parts["co"] = build_company()
    parts["eq"] = build_equity()
    parts["emp"] = build_employees()
    parts["ctrl"] = build_controller()

    # ---- merge -------------------------------------------------------
    panel = parts["treat"]
    for k in ["bs", "is", "co", "eq", "emp", "ctrl"]:
        d = parts.get(k)
        if d is None:
            continue
        panel = panel.merge(d, on=["stkcd", "year"], how="left",
                             suffixes=("", f"_{k}"))
        print(f"[MERGE] after {k}: rows={len(panel):,}")

    # ---- derived variables ------------------------------------------
    panel["roa"] = panel["np_parent"] / panel["assets"]
    panel["roe"] = panel["np_parent"] / panel["equity_par"]
    panel["lev"] = panel["liab"] / panel["assets"]
    panel["ln_asset"] = np.log(panel["assets"].clip(lower=1))
    panel["rev_growth"] = panel.groupby("stkcd")["revenue"].pct_change()
    panel["emp_share_tech"] = panel["emp_tech"] / panel["emp_total"]
    panel["capital_proxy"] = panel["fixed"] + panel["cip"]
    panel["soe_ratio"] = panel["soe_share_clean"] / 100.0

    # ---------------------------------------------------------------
    # 新能源行业界定
    #
    # 用证监会 2012 行业代码（Cxx）而非中文名称，因为名称是全称
    # （"电气机械和器材制造业"），关键词表容易漏配。
    # 主口径：新能源产业链上中游制造 + 新能源发电。
    # ---------------------------------------------------------------
    NE_CODES = {
        "C38",  # 电气机械和器材制造业
        "C36",  # 汽车制造业
        "C39",  # 计算机、通信和其他电子设备制造业
        "C26",  # 化学原料和化学制品制造业
        "C42",  # 专业技术设备制造业
        "C34",  # 通用设备制造业
        "C40",  # 仪器仪表制造业
        "D44",  # 电力、热力生产和供应业
    }
    ind1 = panel.get("industry1")
    if ind1 is not None:
        code = ind1.astype(str).str.strip().str.upper()
        panel["is_newenergy"] = code.isin(NE_CODES).astype(int)
    else:
        panel["is_newenergy"] = 0
    # 行业代码口径的稳健性检查：主营业务关键词
    new_energy_kw = ["新能源", "光伏", "风电", "储能", "锂电", "动力电池",
                     "太阳能", "氢能", "核电", "风电设备", "光伏设备", "电池",
                     "电动汽车", "充电桩", "逆变器", "风电设备制造"]
    mainb = panel.get("mainbusiness")
    if mainb is not None:
        hit2 = mainb.astype(str).str.contains("|".join(new_energy_kw), na=False)
        panel["is_ne_kw"] = hit2.astype(int)
    else:
        panel["is_ne_kw"] = 0
    indn = panel.get("industryname")
    if indn is not None:
        hit3 = indn.astype(str).str.contains("|".join(new_energy_kw), na=False)
        panel["is_ne_ind"] = hit3.astype(int)
    else:
        panel["is_ne_ind"] = 0

    # 样本剔除标记
    panel["sample_ok"] = 1
    if "stpt" in panel.columns:
        panel.loc[panel["stpt"].fillna(0).astype(float) != 0, "sample_ok"] = 0
    if "金融业" in panel.columns:
        panel.loc[panel["金融业"].fillna(0).astype(float) != 0, "sample_ok"] = 0

    # ---- 民企识别 ----------------------------------------------------
    # EquityNature 是企业自身性质；"民营" 为主口径。
    # 混合所有制（"民营,外资"）保留，"国企,民营" 剔除（实控人为国有）。
    if "EquityNature" in panel.columns:
        en = panel["EquityNature"].astype(str).str.strip()
        panel["is_private"] = 0
        panel.loc[en.isin(["民营"]), "is_private"] = 1
        panel.loc[en.isin(["民营,外资", "外资,民营"]), "is_private"] = 1
    elif "ActualControllerNatureID" in panel.columns:
        panel["is_private"] = 0
    # 实控人层面：ActualControllerNatureID 首位数字 1 表示国有
    if "ActualControllerNatureID" in panel.columns:
        ac = (panel["ActualControllerNatureID"].astype(str).str.split(",").str[0]
              .str.strip().replace("nan", ""))
        panel["ctrl_is_state"] = np.where(ac.str.startswith("1"), 1, 0)
        # 实控人为国有 => 非民企
        panel.loc[panel["ctrl_is_state"] == 1, "is_private"] = 0
    else:
        panel["ctrl_is_state"] = np.nan
    if "is_private" in panel.columns:
        panel["private_ok"] = panel["is_private"].fillna(0).astype(int)
    else:
        panel["private_ok"] = 1

    panel = panel.sort_values(["stkcd", "year"]).reset_index(drop=True)

    out = os.path.join(INTERIM, "panel_annual.csv")
    panel.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[OUT] {out}  shape={panel.shape}")

    # ---- diagnostic summary -----------------------------------------
    print("\n" + "=" * 66)
    print("PANEL DIAGNOSTIC")
    print("=" * 66)
    print(f"firms (all)          : {panel.stkcd.nunique():,}")
    print(f"firm-years           : {len(panel):,}")
    print(f"year range           : {int(panel.year.min())}-{int(panel.year.max())}")
    gmax = panel.groupby("stkcd")
    print(f"entry-treated firms  : {int(gmax.ever.max().sum()):,}")
    print(f"always-treated firms : {int(gmax.always_treated.max().sum()):,}")
    print(f"never-treated firms  : "
          f"{int(gmax.ever.max().eq(0).sum()) - int(gmax.always_treated.max().sum()):,}")

    an = panel[panel["sample_ok"] == 1]
    print(f"\nafter STPT/金融业 filter: firms={an.stkcd.nunique():,}  obs={len(an):,}")
    pv = an[an["private_ok"] == 1]
    print(f"民企子样本 (private_ok=1): firms={pv.stkcd.nunique():,}  obs={len(pv):,}")
    pvg = pv.groupby("stkcd")
    print(f"  其中 entry-treated={int(pvg.ever.max().sum()):,}  "
          f"always={int(pvg.always_treated.max().sum()):,}  "
          f"never={int(pvg.ever.max().eq(0).sum()) - int(pvg.always_treated.max().sum()):,}")
    print(f"  新能源子样本: firms={pv[pv.is_newenergy==1].stkcd.nunique():,}  "
          f"obs={len(pv[pv.is_newenergy==1]):,}")

    need = ["roa", "roe", "assets", "revenue", "equity_par", "emp_total", "fixed"]
    print("\nnon-missing coverage (民企样本):")
    for c in need:
        if c in pv.columns:
            n = pv[c].notna().sum()
            print(f"  {c:14s} {n:>8,}  ({100*n/len(pv):5.1f}%)")

    # DEA-ready subset
    dea = pv[pv[["emp_total", "capital_proxy", "revenue"]].notna().all(axis=1)]
    dea = dea[dea["emp_total"] > 0]
    print(f"\nDEA-ready (L, K, Y 全齐): firms={dea.stkcd.nunique():,}  obs={len(dea):,}")
    if len(dea):
        print(f"  处理组占比: {100*dea.did.mean():.1f}%")
        print("  年份:", sorted(dea.year.unique().tolist()))

    ft = panel.loc[panel.ever == 1, ["stkcd", "first_treat"]].drop_duplicates()
    if len(ft):
        print("\nfirst_treat distribution (entry events):")
        print(ft["first_treat"].value_counts().sort_index().to_string())

    print("\nDONE")


if __name__ == "__main__":
    sys.exit(main())
