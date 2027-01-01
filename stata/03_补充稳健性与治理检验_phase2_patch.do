* ==============================================================================
* 03_补充稳健性与治理检验_phase2_patch.do
* 功能：复现正文表5-6补充项（实收资本+资本公积、总资产的行业×年份去均值与Sun-Abraham）、
*       表5-7 Panel A 制度分期（实收资本+资本公积）、表A2（2016-2021队列共同窗口 e=0..3）
*       以及次新企业62家预趋势识别诊断
* ==============================================================================
clear all
set more off
set varabbrev off
set matsize 11000

* 自动识别项目根目录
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
log using "$OUT_LOG\03_补充稳健性与治理检验_phase2_patch.log", replace text

use "$DATA\phase1_master.dta", clear
assert _N == 16967

* Helper: CS-DID 稳健估计与输出
capture program drop run_show_cs
program define run_show_cs
    syntax varname, LABEL(string)
    qui csdid `varlist', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    local prep = e(wald_pvalue)
    qui csdid_estat simple, dropmissing
    tempname T
    matrix `T' = r(table)
    display as res "RES|`label'|`varlist'|ATT=" %10.6f `T'[1,1] "|SE=" %9.6f `T'[2,1] "|p=" %8.6f `T'[4,1] "|PreP=" %8.6f `prep'
end

* Helper: Sun & Abraham (2021) 交互加权估计（含行业大类×年份固定效应）
capture program drop run_sunab_exact
program define run_sunab_exact
    syntax varname
    preserve
    gen int _rel = year - gvar if gvar > 0
    local all_int ""
    local pre_terms ""
    quietly count if gvar > 0 & inrange(_rel, 0, 5) & !missing(`varlist')
    local tot_post = r(N)
    local lin_expr ""
    local first_p = 1
    forvalues g = 2016/2024 {
        forvalues e = -4/5 {
            if `e' == -1 continue
            local nm = cond(`e'<0, "g`g'_m`=abs(`e')'", "g`g'_p`e'")
            qui count if gvar == `g' & _rel == `e' & !missing(`varlist')
            local cnt = r(N)
            if `cnt' > 0 {
                gen byte `nm' = (gvar == `g' & _rel == `e')
                local all_int "`all_int' `nm'"
                if `e' >= 0 {
                    local w = `cnt' / `tot_post'
                    if `first_p' {
                        local lin_expr "`w'*`nm'"
                        local first_p = 0
                    }
                    else {
                        local lin_expr "`lin_expr' + `w'*`nm'"
                    }
                }
                else {
                    local pre_terms "`pre_terms' `nm'"
                }
            }
        }
    }
    qui xtset stkcd year
    qui xtreg `varlist' `all_int' i.ind1_yr, fe vce(cluster stkcd)
    qui test `pre_terms'
    local prep = r(p)
    qui lincom `lin_expr'
    local att = r(estimate)
    local se  = r(se)
    local pv  = 2 * normal(-abs(`att'/`se'))
    display as res "RES|SunAb_Ind1xYr_FE|`varlist'|ATT=" %10.6f `att' "|SE=" %9.6f `se' "|p=" %8.6f `pv' "|PreP=" %8.6f `prep'
    restore
end

* ======================================================================
* 1. 表 A2：2016-2021 固定队列事件窗口（e=0..3 共同窗口 vs e=0..5 六期均值）
* ======================================================================
display _newline "=== 1. 2016-2021 固定队列窗口核验 ==="
preserve
keep if gvar == 0 | inrange(gvar, 2016, 2021)
qui csdid TE, ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
display "FIX2021_PRETREND_P = " e(wald_pvalue) " WALD = " e(wald_stat) " DF = " e(wald_df)
csdid_estat simple
csdid_estat event, window(0 3)
csdid_estat event, window(-4 5)
restore

* ======================================================================
* 2. 62家次新企业事前事件期观测分布与预趋势识别核验
* ======================================================================
display _newline "=== 2. 62家次新企业事前事件期核验 ==="
preserve
xtset stkcd year
gen double _d_te  = TE - L.TE
gen double _d_roa = ROA - L.ROA
gen byte _cov_ok = !missing(TE, _d_te, ROA, _d_roa, Size, Lev, Cashflow) if year == gvar - 1
bysort stkcd: egen byte eb_ok = max(_cov_ok)
replace eb_ok = 0 if missing(eb_ok)
keep if gvar == 0 | (inrange(gvar, 2017, 2024) & eb_ok == 0)
gen int _e = year - gvar if gvar > 0
tab _e if gvar > 0
qui csdid TE, ivar(stkcd) time(year) gvar(gvar) bal(pair) nevertreated rseed(20261201)
display "NEW62_PRETREND_P = " e(wald_pvalue) " WALD = " e(wald_stat) " DF = " e(wald_df)
csdid_estat event, window(-4 5) dropmissing
restore

* ======================================================================
* 3. 表 5-6 与 表 A7：ln_paidin_surp & ln_assets 行业×年份去均值与 Sun-Abraham
* ======================================================================
display _newline "=== 3. ln_paidin_surp & ln_assets 行业×年份稳健性 ==="
foreach v in ln_paidin_surp ln_assets {
    bysort ind1_yr: egen double _mu1_`v' = mean(`v')
    gen double dm1_`v' = `v' - _mu1_`v'
    run_show_cs dm1_`v', label("CS_Ind1xYr_Demean")

    bysort ind_csrc2_id year: egen double _mu2_`v' = mean(`v')
    gen double dm2_`v' = `v' - _mu2_`v'
    run_show_cs dm2_`v', label("CS_Ind2xYr_Demean")
}
run_sunab_exact ln_paidin_surp
run_sunab_exact ln_assets

* ======================================================================
* 4. 表 5-7 Panel A：ln_paidin_surp 三个制度分期估计
* ======================================================================
display _newline "=== 4. ln_paidin_surp 三个制度分期 ==="
preserve
keep if gvar == 0 | inrange(gvar, 2016, 2017)
run_show_cs ln_paidin_surp, label("Period_2016_2017")
restore

preserve
keep if gvar == 0 | inrange(gvar, 2018, 2020)
run_show_cs ln_paidin_surp, label("Period_2018_2020")
restore

preserve
keep if gvar == 0 | inrange(gvar, 2021, 2024)
run_show_cs ln_paidin_surp, label("Period_2021_2024")
restore

display _newline "=== SCRIPT 03 COMPLETED SUCCESSFULLY ==="
log close
