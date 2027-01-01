* ==============================================================================
* 01_描述统计_TWFE基准与附表A1_A3_A5.do
* 功能：复现正文表4-2、表5-1、表5-2（原始量纲DEA部分）及网络附录表A1、表A5（5%门槛）、表A6 Panel C
* 样本口径：
*   - 主样本（1%进入门槛）：2015-2024年，2,829家企业（628处理+2,201对照），16,967观测
*   - 5%门槛稳健性样本：2015-2024年，3,205家企业（158处理+3,047对照），19,153观测
* 随机种子：rseed(20261201)，1,000次企业聚类乘子 bootstrap
* ==============================================================================
clear all
set more off
set varabbrev off
set matsize 11000

* 自动识别项目根目录（支持独立运行或由 00_master.do 调用）
if "$ROOT" == "" {
    capture confirm file "01_分析面板数据_dta\phase1_master.dta"
    if _rc == 0 {
        global ROOT "`c(pwd)'"
    }
    else {
        capture confirm file "..\01_分析面板数据_dta\phase1_master.dta"
        if _rc == 0 {
            local cur "`c(pwd)'"
            cd ..
            global ROOT "`c(pwd)'"
            cd "`cur'"
        }
        else {
            display as error "请先设置 global ROOT 为 02_核心论文项目 目录路径！"
            exit 601
        }
    }
}
global DATA    "$ROOT\01_分析面板数据_dta"
global DO_DIR  "$ROOT\02_Stata代码_do"
global OUT_LOG "$ROOT\04_实证结果与图表_output\logs"
adopath ++ "$DO_DIR\ado_csdid_v2"

capture log close
log using "$OUT_LOG\01_描述统计_TWFE基准与附表A1_A3_A5.log", replace text

* ==============================================================================
* 第一部分：表 4-2 主要变量描述性统计（25个核心变量，精确核对正文表4-2）
* ==============================================================================
display _newline "=================================================================="
display "PART 1: 表 4-2 主要变量描述性统计 (phase1_master.dta)"
display "=================================================================="
use "$DATA\phase1_master.dta", clear
assert _N == 16967
qui tab stkcd
assert r(r) == 2829
qui tab stkcd if gvar > 0
assert r(r) == 628
qui tab stkcd if gvar == 0
assert r(r) == 2201

local desc_vars "TE PTE SE ROA ROE SOE_share lnK_raw lnL_raw lnY_raw lnYL_raw ln_assets ln_equity ln_paidin_surp ln_liab Lev I_ltborrow ltb_assets_z_w financial_expense_assets finexp_liab_w intexp_id_nm_w Growth Cashflow Indep Sep RD"
tabstat `desc_vars', statistics(n mean sd p25 p50 p75) columns(statistics) format(%10.4f)

* ==============================================================================
* 第二部分：表 5-1 基准估计结果（传统 TWFE 与交错 CS-DID 对比）
* ==============================================================================
display _newline "=================================================================="
display "PART 2: 表 5-1 传统 TWFE vs 交错 CS-DID (notyet, bal(pair))"
display "=================================================================="
xtset stkcd year
gen byte _treat_post = (gvar > 0 & year >= gvar)

display "--- 2a. 传统双向固定效应 (TWFE, 企业聚类标准误) ---"
foreach v in TE PTE SE ROA ROE {
    qui xtreg `v' _treat_post i.year, fe vce(cluster stkcd)
    local b  = _b[_treat_post]
    local se = _se[_treat_post]
    local t  = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`t'))
    display as res "TWFE | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | t=" %8.4f `t' " | p=" %8.6f `p' " | N=" e(N)
}
drop _treat_post

display _newline "--- 2b. 基准交错 CS-DID (尚未处理对照 notyet, bal(pair), estat simple) ---"
foreach v in TE PTE SE ROA ROE {
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    local prep = e(wald_pvalue)
    qui csdid_estat simple
    tempname T
    matrix `T' = r(table)
    display as res "CSDID_BASE | `v' | ATT=" %10.6f `T'[1,1] " | SE=" %9.6f `T'[2,1] " | p=" %8.6f `T'[4,1] " | PreP=" %8.6f `prep'
}

* ==============================================================================
* 第三部分：附录表 A1 对照池、聚合口径与 10 年严格全平衡面板稳健性
* ==============================================================================
display _newline "=================================================================="
display "PART 3: 附录表 A1 (estat group / nevertreated / bal(full) 10年全平衡)"
display "=================================================================="
qui csdid TE, ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
display "--- 3a. TE 按队列等权聚合 (estat group) ---"
csdid_estat group

display _newline "--- 3b. TE 严格从未处理对照池 (nevertreated) ---"
qui csdid TE, ivar(stkcd) time(year) gvar(gvar) bal(pair) nevertreated rseed(20261201)
local prep_nv = e(wald_pvalue)
qui csdid_estat simple
tempname Tnv
matrix `Tnv' = r(table)
display as res "CSDID_NEVER | TE | ATT=" %10.6f `Tnv'[1,1] " | SE=" %9.6f `Tnv'[2,1] " | p=" %8.6f `Tnv'[4,1] " | PreP=" %8.6f `prep_nv'

display _newline "--- 3c. 10 年严格全平衡面板 (bal(full), 580家/5,800观测) ---"
foreach v in TE PTE SE ROA ROE {
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(full) rseed(20261201)
    local prep_f = e(wald_pvalue)
    qui csdid_estat simple
    tempname Tf
    matrix `Tf' = r(table)
    display as res "CSDID_BALFULL | `v' | ATT=" %10.6f `Tf'[1,1] " | SE=" %9.6f `Tf'[2,1] " | p=" %8.6f `Tf'[4,1] " | PreP=" %8.6f `prep_f'
}

* ==============================================================================
* 第四部分：附录表 A6 Panel C 公司治理与研发创新检验
* ==============================================================================
display _newline "=================================================================="
display "PART 4: 附录表 A6 Panel C 公司治理与研发创新 (Indep / Sep / RD)"
display "=================================================================="
foreach v in Indep Sep RD {
    qui count if !missing(`v')
    local n_obs = r(N)
    qui tab stkcd if !missing(`v') & gvar > 0
    local n_tr = r(r)
    qui tab stkcd if !missing(`v') & gvar == 0
    local n_co = r(r)
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    local prep_g = e(wald_pvalue)
    qui csdid_estat simple, dropmissing
    tempname Tg
    matrix `Tg' = r(table)
    display as res "GOV_RD | `v' | ATT=" %10.6f `Tg'[1,1] " | SE=" %9.6f `Tg'[2,1] " | p=" %8.6f `Tg'[4,1] " | PreP=" %8.6f `prep_g' " | N=`n_obs' (`n_tr'/`n_co')"
}

* ==============================================================================
* 第五部分：表 5-2 原始量纲 DEA 三套前沿（panel_dea_matrix_clean.dta）
* ==============================================================================
display _newline "=================================================================="
display "PART 5: 表 5-2 与 表 A3 原始量纲 DEA 三套前沿 (panel_dea_matrix_clean.dta)"
display "=================================================================="
use "$DATA\panel_dea_matrix_clean.dta", clear
assert _N == 16967
foreach v in TE_lv PTE_lv TE_lvi PTE_lvi TE_sz PTE_sz {
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    local prep_d = e(wald_pvalue)
    qui csdid_estat simple, dropmissing
    tempname Td
    matrix `Td' = r(table)
    display as res "DEA_RAWLEVEL | `v' | ATT=" %10.6f `Td'[1,1] " | SE=" %9.6f `Td'[2,1] " | p=" %8.6f `Td'[4,1] " | PreP=" %8.6f `prep_d'
}

* ==============================================================================
* 第六部分：附录表 A5 5% 进入门槛稳健性检验（panel_csdid_clean_thresh5.dta）
* ==============================================================================
display _newline "=================================================================="
display "PART 6: 附录表 A5 5% 进入门槛检验 (panel_csdid_clean_thresh5.dta)"
display "=================================================================="
use "$DATA\panel_csdid_clean_thresh5.dta", clear
assert _N == 19153
gen int gvar = cond(missing(first_treat), 0, first_treat)
qui tab stkcd if gvar > 0
assert r(r) == 158
qui tab stkcd if gvar == 0
assert r(r) == 3047
foreach v in TE PTE SE {
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    local prep_5 = e(wald_pvalue)
    qui csdid_estat simple, dropmissing
    tempname T5
    matrix `T5' = r(table)
    display as res "THRESH_5PCT | `v' | ATT=" %10.6f `T5'[1,1] " | SE=" %9.6f `T5'[2,1] " | p=" %8.6f `T5'[4,1] " | PreP=" %8.6f `prep_5'
}

display _newline "=================================================================="
display "SCRIPT 01 COMPLETED SUCCESSFULLY"
display "=================================================================="
log close
