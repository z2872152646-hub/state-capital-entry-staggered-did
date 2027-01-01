* ==============================================================================
* 05_公开数据补算_E4价格平减_E5工具变量与纾困DDD.do
* 用途：基于公开国家统计局 PPI/CPI（E4）与公开省级纾困基金/同省同行业 LOO IV（E5）
*       执行可复核的补充稳健性检验，输出完整日志与 CSV 结果表。
* 运行环境：Stata 14 MP（内置离线 csdid 2.0.3 / drdid）
* ==============================================================================

clear all
set more off
set matsize 2000
set seed 20261201

* 自动识别项目根目录（便携相对路径，无需修改）
if "$ROOT" == "" {
    capture confirm file "01_分析面板数据_dta\phase4_e4_e5_panel.dta"
    if _rc == 0 {
        global ROOT "`c(pwd)'"
    }
    else {
        capture confirm file "..\01_分析面板数据_dta\phase4_e4_e5_panel.dta"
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
global DATA "$ROOT\01_分析面板数据_dta"
global LOG  "$ROOT\04_实证结果与图表_output\logs"
global TAB  "$ROOT\04_实证结果与图表_output\tables_csv"
global ADO  "$ROOT\02_Stata代码_do\ado_csdid_v2"

adopath ++ "$ADO"
cap log close
log using "$LOG\05_公开数据补算_E4_E5.log", replace text

use "$DATA\phase4_e4_e5_panel.dta", clear
assert _N == 16967
xtset stkcd year

* 结果输出文件
tempname fh
postfile `fh' str24 module str32 varname double coef se tstat pval pretrend_p first_F long N using "$TAB\phase4_e4_e5_results.dta", replace

* ==============================================================================
* MODULE 1: E4 分部门价格指数平减（工业 B-E 用 PPI，非工业用 CPI，2015=100）
* ==============================================================================
display _newline "=================================================================="
display "MODULE 1: E4 CS-DID on NBS Sector-Differentiated Real Variables"
display "=================================================================="

foreach v in lnY_real_sec lnK_real_sec lnYL_real_sec ln_assets_real_sec ln_paidin_real_sec d_lnY_real_sec {
    qui count if !missing(`v')
    local n_obs = r(N)
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) notyet bal(pair) wboot reps(1000) rseed(20261201)
    local pp = e(wald_pvalue)
    qui estat simple
    matrix M = r(table)
    local b  = M[1,1]
    local se = M[2,1]
    local z  = M[3,1]
    local p  = M[4,1]
    display as res "E4_CS | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | p=" %8.4f `p' " | PreP=" %8.4f `pp' " | N=" `n_obs'
    post `fh' ("E4_REAL_CSDID") ("`v'") (`b') (`se') (`z') (`p') (`pp') (.) (`n_obs')
}

* 工业子样本（B,C,D,E：制造业等，占比 82.5%）单独校验
preserve
keep if is_goods_ind == 1
display "--- E4b: Goods/Industrial subsample (is_goods_ind==1) ---"
foreach v in lnY_real_sec lnK_real_sec lnYL_real_sec ln_paidin_real_sec {
    qui count if !missing(`v')
    local n_obs = r(N)
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) notyet bal(pair) wboot reps(500) rseed(20261201)
    local pp = e(wald_pvalue)
    qui estat simple
    matrix M = r(table)
    local b  = M[1,1]
    local se = M[2,1]
    local z  = M[3,1]
    local p  = M[4,1]
    display as res "E4_IND | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | p=" %8.4f `p' " | PreP=" %8.4f `pp' " | N=" `n_obs'
    post `fh' ("E4_REAL_IND_ONLY") ("`v'") (`b') (`se') (`z') (`p') (`pp') (.) (`n_obs')
}
restore

* ==============================================================================
* MODULE 2: E5a 同省×同行业（剔除本企业）国资进入率工具变量 2SLS（Firm FE + Year FE）
* ==============================================================================
display _newline "=================================================================="
display "MODULE 2: E5a Leave-One-Out Peer State-Entry IV (2SLS, Firm + Year FE)"
display "=================================================================="

* 第一阶段：同省×一级行业（单元格他企 >=3）
qui xtreg D_it iv_loo_p_ind1 i.year if !missing(iv_loo_p_ind1), fe vce(cluster stkcd)
local fs_b1 = _b[iv_loo_p_ind1]
local fs_se1 = _se[iv_loo_p_ind1]
local fs_t1 = `fs_b1' / `fs_se1'
local fs_F1 = `fs_t1'^2
local fs_p1 = 2 * ttail(e(df_r), abs(`fs_t1'))
display as res "FS_p_ind1 | b=" %9.4f `fs_b1' " | SE=" %8.4f `fs_se1' " | t=" %7.3f `fs_t1' " | F=" %8.2f `fs_F1' " | p=" %8.5f `fs_p1' " | N=" e(N)
post `fh' ("E5a_FS_PIND1") ("D_it") (`fs_b1') (`fs_se1') (`fs_t1') (`fs_p1') (.) (`fs_F1') (e(N))

* 第一阶段：同省×二级行业（单元格他企 >=3）
qui xtreg D_it iv_loo_p_ind2 i.year if !missing(iv_loo_p_ind2), fe vce(cluster stkcd)
local fs_b2 = _b[iv_loo_p_ind2]
local fs_se2 = _se[iv_loo_p_ind2]
local fs_t2 = `fs_b2' / `fs_se2'
local fs_F2 = `fs_t2'^2
local fs_p2 = 2 * ttail(e(df_r), abs(`fs_t2'))
display as res "FS_p_ind2 | b=" %9.4f `fs_b2' " | SE=" %8.4f `fs_se2' " | t=" %7.3f `fs_t2' " | F=" %8.2f `fs_F2' " | p=" %8.5f `fs_p2' " | N=" e(N)
post `fh' ("E5a_FS_PIND2") ("D_it") (`fs_b2') (`fs_se2') (`fs_t2') (`fs_p2') (.) (`fs_F2') (e(N))

* 第一阶段：同省×年度（单元格他企 >=3）
qui xtreg D_it iv_loo_prov i.year if !missing(iv_loo_prov), fe vce(cluster stkcd)
local fs_bp = _b[iv_loo_prov]
local fs_sep = _se[iv_loo_prov]
local fs_tp = `fs_bp' / `fs_sep'
local fs_Fp = `fs_tp'^2
local fs_pp = 2 * ttail(e(df_r), abs(`fs_tp'))
display as res "FS_prov   | b=" %9.4f `fs_bp' " | SE=" %8.4f `fs_sep' " | t=" %7.3f `fs_tp' " | F=" %8.2f `fs_Fp' " | p=" %8.5f `fs_pp' " | N=" e(N)
post `fh' ("E5a_FS_PROV") ("D_it") (`fs_bp') (`fs_sep') (`fs_tp') (`fs_pp') (.) (`fs_Fp') (e(N))

* 2SLS 第二阶段（使用第一阶段最强且细粒度的 iv_loo_p_ind1；组内去均值等价于 FE-2SLS + 企业聚类标准误）
foreach v in ln_paidin_surp ln_equity ln_assets lnL_raw lnY_raw lnYL_raw Lev TE I_ltborrow finexp_liab_w {
    preserve
    keep if !missing(iv_loo_p_ind1) & !missing(`v')
    bysort stkcd: gen _cnt = _N
    drop if _cnt < 2
    drop _cnt
    * Generate year dummies (base 2015)
    qui tab year, gen(_yr_)
    local ylist ""
    foreach yv of varlist _yr_2-_yr_10 {
        qui bysort stkcd: egen _m_`yv' = mean(`yv')
        gen _dm_`yv' = `yv' - _m_`yv'
        local ylist "`ylist' _dm_`yv'"
    }
    qui bysort stkcd: egen _my = mean(`v')
    qui bysort stkcd: egen _md = mean(D_it)
    qui bysort stkcd: egen _mz = mean(iv_loo_p_ind1)
    gen _dmy = `v' - _my
    gen _dmd = D_it - _md
    gen _dmz = iv_loo_p_ind1 - _mz
    qui ivregress 2sls _dmy `ylist' (_dmd = _dmz), nocons vce(cluster stkcd)
    local b  = _b[_dmd]
    local se = _se[_dmd]
    local z  = `b' / `se'
    local p  = 2 * normal(-abs(`z'))
    * Exact matched first-stage F on this outcome's non-missing sample
    qui reg _dmd _dmz `ylist', nocons vce(cluster stkcd)
    local ff = (_b[_dmz] / _se[_dmz])^2
    display as res "2SLS_pind1 | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | z=" %7.3f `z' " | p=" %8.4f `p' " | F=" %7.2f `ff' " | N=" e(N)
    post `fh' ("E5a_2SLS_PIND1") ("`v'") (`b') (`se') (`z') (`p') (.) (`ff') (e(N))
    restore
}

* ==============================================================================
* MODULE 3: E5b 2018Q4 省级纾困基金 × 事前高杠杆 三重差分（DDD）
* ==============================================================================
display _newline "=================================================================="
display "MODULE 3: E5b 2018Q4 Bailout-Fund Provinces x HighLev_pre DDD"
display "=================================================================="

gen byte p18_x_hl     = post2018 * highlev_pre18
gen byte p18_x_bf     = post2018 * bailout_prov_2018
gen byte ddd_bf_hl    = post2018 * bailout_prov_2018 * highlev_pre18
gen byte p18_x_oct    = post2018 * bailout_early_oct2018
gen byte ddd_oct_hl   = post2018 * bailout_early_oct2018 * highlev_pre18

* 3a: 12 个省级纾困基金省份 vs 其他省份 × 事前高杠杆
foreach v in D_it SOE_share ln_paidin_surp ln_equity lnL_raw lnY_raw Lev TE {
    qui xtreg `v' p18_x_hl p18_x_bf ddd_bf_hl i.year if !missing(highlev_pre18), fe vce(cluster stkcd)
    local b  = _b[ddd_bf_hl]
    local se = _se[ddd_bf_hl]
    local t  = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`t'))
    display as res "DDD_BF12 | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | t=" %7.3f `t' " | p=" %8.4f `p' " | N=" e(N)
    post `fh' ("E5b_DDD_BF12") ("`v'") (`b') (`se') (`t') (`p') (.) (.) (e(N))
}

* 3b: 2018年10月首批先行省份（粤京湘） vs 其他省份 × 事前高杠杆
foreach v in D_it SOE_share ln_paidin_surp ln_equity lnL_raw lnY_raw Lev TE {
    qui xtreg `v' p18_x_hl p18_x_oct ddd_oct_hl i.year if !missing(highlev_pre18), fe vce(cluster stkcd)
    local b  = _b[ddd_oct_hl]
    local se = _se[ddd_oct_hl]
    local t  = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`t'))
    display as res "DDD_OCT3 | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | t=" %7.3f `t' " | p=" %8.4f `p' " | N=" e(N)
    post `fh' ("E5b_DDD_OCT3") ("`v'") (`b') (`se') (`t') (`p') (.) (.) (e(N))
}

* 3c: 简化双重差分：12 纾困省内部 Post2018 x HighLev_pre（第一阶段与资本金响应）
foreach v in D_it SOE_share ln_paidin_surp Lev TE {
    qui xtreg `v' p18_x_hl i.year if bailout_prov_2018 == 1 & !missing(highlev_pre18), fe vce(cluster stkcd)
    local b  = _b[p18_x_hl]
    local se = _se[p18_x_hl]
    local t  = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`t'))
    display as res "DD_BF12_HL | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | t=" %7.3f `t' " | p=" %8.4f `p' " | N=" e(N)
    post `fh' ("E5b_DD_BF12_HL") ("`v'") (`b') (`se') (`t') (`p') (.) (.) (e(N))
}

postclose `fh'
use "$TAB\phase4_e4_e5_results.dta", clear
export delimited using "$TAB\phase4_e4_e5_results.csv", replace
erase "$TAB\phase4_e4_e5_results.dta"

display _newline "DONE: ALL PHASE 4 (E4 & E5) PUBLIC DATA CHECKS COMPLETED."
log close
exit, clear
