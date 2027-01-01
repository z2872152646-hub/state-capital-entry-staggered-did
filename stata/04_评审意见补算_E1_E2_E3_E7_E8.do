* ==============================================================================
* 04_评审意见补算_E1_E2_E3_E7_E8.do
* 功能：落实《学术评审意见与修改路径》实证补做清单（E1/E2/E3/E7/E8）
*   Part 1 (E1): 剔除榜单截断噪声样本（433家处理 / 15,544观测）全套核心变量重估
*   Part 2 (E2a): 持续进入（连续>=2年 297家；全程未退出 182家）vs 短期退出（238家）对照
*   Part 3 (E2b): 直接检验“进入深度—功能分工”理论（1%内 <5% vs >=5% 分层 + 独立 5% 举牌门槛全样本）
*   Part 4 (E3 & E7): 导出核心资本扩充与预趋势被拒方程的精确 e(b) 与 e(V) 矩阵供 HonestDiD 计算
*   Part 5 (E8): 纯固定资产净额（不含在建工程）四套 DEA 前沿与资本存量稳健性检验
* 随机种子：rseed(20261201)，逐 2x2 平衡 bal(pair)，1,000次企业聚类乘子 bootstrap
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
global OUT_CSV "$ROOT\04_实证结果与图表_output\tables_csv"
adopath ++ "$DO_DIR\ado_csdid_v2"

capture log close
log using "$OUT_LOG\04_评审意见补算_E1_E2_E3_E7_E8.log", replace text

* Helper 1: run csdid + estat simple and post row
capture program drop run_p3_row
program define run_p3_row
    syntax varname, Posthandle(name) Task(string) Label(string) [Control(string)]
    local y "`varlist'"
    local copts "ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)"
    if "`control'" != "" local copts "`copts' `control'"

    qui count if !missing(`y')
    local n_obs = r(N)
    qui tab stkcd if !missing(`y') & gvar > 0
    local n_tr = r(r)
    qui tab stkcd if !missing(`y') & gvar == 0
    local n_co = r(r)

    capture qui csdid `y', `copts'
    if _rc != 0 {
        display as error "ERROR [`task'|`label'] `y': rc=" _rc
        post `posthandle' ("`task'") ("`label'") ("`y'") (.) (.) (.) (.) (.) (.) (.) (`n_obs') (`n_tr') (`n_co')
        exit
    }
    local pre_p = e(wald_pvalue)
    local pre_stat = e(wald_stat)
    local pre_df = e(wald_df)

    capture qui csdid_estat simple, dropmissing
    if _rc == 0 {
        tempname T
        matrix `T' = r(table)
        local att = `T'[1, 1]
        local se  = `T'[2, 1]
        local z   = `T'[3, 1]
        local pv  = `T'[4, 1]
    }
    else {
        local att = .
        local se  = .
        local z   = .
        local pv  = .
    }
    display as res "P3 | `task' | `label' | `y' | ATT=" %10.6f `att' " | SE=" %9.6f `se' " | p=" %8.6f `pv' " | PreP=" %8.6f `pre_p' " | N=`n_obs' (`n_tr'/`n_co')"
    post `posthandle' ("`task'") ("`label'") ("`y'") (`att') (`se') (`z') (`pv') (`pre_p') (`pre_stat') (`pre_df') (`n_obs') (`n_tr') (`n_co')
end

* Helper 2: export exact event-study e(b) and e(V) for HonestDiD (window -4..5)
capture program drop export_p3_bv
program define export_p3_bv
    syntax varname, Tag(string) Outdir(string)
    local y "`varlist'"
    qui csdid `y', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    qui csdid_estat event, window(-4 5) dropmissing post
    tempname B V
    matrix `B' = e(b)
    matrix `V' = e(V)
    local cnames : colnames `B'
    local k = colsof(`B')

    preserve
    clear
    set obs `k'
    gen str16 term = ""
    gen double b = .
    forvalues i = 1/`k' {
        local cn : word `i' of `cnames'
        qui replace term = "`cn'" in `i'
        qui replace b    = `B'[1, `i'] in `i'
    }
    export delimited using "`outdir'\honest_b_`tag'.csv", replace
    restore

    preserve
    clear
    set obs `k'
    gen str16 term = ""
    forvalues j = 1/`k' {
        local cj : word `j' of `cnames'
        gen double v_`cj' = .
    }
    forvalues i = 1/`k' {
        local ci : word `i' of `cnames'
        qui replace term = "`ci'" in `i'
        forvalues j = 1/`k' {
            local cj : word `j' of `cnames'
            qui replace v_`cj' = `V'[`i', `j'] in `i'
        }
    }
    export delimited using "`outdir'\honest_V_`tag'.csv", replace
    restore
    display "Exported honest_b_`tag'.csv & honest_V_`tag'.csv (k=`k')"
end

* Postfile setup
tempname p3file
postfile `p3file' str20 task str36 label str28 var ///
    double(att se z pvalue pretrend_p pretrend_stat pretrend_df) ///
    long(n_obs n_treated n_control) ///
    using "$OUT_CSV\phase3_stata_summary.dta", replace

* Load master + merge phase3 E2/E8 variables
use "$DATA\phase1_master.dta", clear
assert _N == 16967
merge 1:1 stkcd year using "$DATA\phase3_e2_e8_vars.dta", assert(match) nogen
assert _N == 16967

local core16 "TE PTE lnK_raw lnL_raw lnY_raw lnYL_raw ln_assets ln_equity ln_paidin_surp ln_liab Lev I_ltborrow ltb_assets_z_w financial_expense_assets finexp_liab_w intexp_id_nm_w Indep Sep RD"
local mech14 "TE lnL_raw lnY_raw lnYL_raw ln_assets ln_equity ln_paidin_surp ln_liab Lev I_ltborrow ltb_assets_z_w finexp_liab_w intexp_id_nm_w Indep Sep RD"

* ==============================================================================
* PART 1 (E1): 剔除榜单截断噪声样本（433家处理）与严格清洗（567家）全量核心表
* ==============================================================================
display _newline "=================================================================="
display "PART 1 (E1): TOP-10 RANK-TRUNCATION CLEANED FULL BATTERY"
display "=================================================================="
preserve
drop if trunc_suspect_ge1 == 1
qui tab stkcd if gvar > 0
assert r(r) == 433
foreach v of local core16 {
    run_p3_row `v', posthandle(`p3file') task("E1_Clean433") label("Drop_Rank10_ge1_433")
}
restore

preserve
drop if trunc_suspect_strict == 1
qui tab stkcd if gvar > 0
assert r(r) == 567
foreach v of local mech14 {
    run_p3_row `v', posthandle(`p3file') task("E1_Strict567") label("Drop_Strict61_567")
}
restore

* ==============================================================================
* PART 2 (E2a): 持续进入 vs 短期退出对照检验
* ==============================================================================
display _newline "=================================================================="
display "PART 2 (E2a): PERSISTENT ENTRY (>=2yr / NEVER-EXIT) vs TRANSIENT EXIT"
display "=================================================================="
preserve
keep if gvar == 0 | persist_2yr == 1
qui tab stkcd if gvar > 0
assert r(r) == 297
foreach v of local mech14 {
    run_p3_row `v', posthandle(`p3file') task("E2a_Persist") label("Persist_ge2yr_297")
}
restore

preserve
keep if gvar == 0 | persist_2yr == 0
qui tab stkcd if gvar > 0
assert r(r) == 238
foreach v of local mech14 {
    run_p3_row `v', posthandle(`p3file') task("E2a_Persist") label("Transient_Exit1_238")
}
restore

preserve
keep if gvar == 0 | persist_never_exit == 1
qui tab stkcd if gvar > 0
assert r(r) == 182
foreach v of local mech14 {
    run_p3_row `v', posthandle(`p3file') task("E2a_Persist") label("NeverExit_2016_23_182")
}
restore

* ==============================================================================
* PART 3 (E2b): 进入深度—功能分工检验（1%内 <5% vs >=5% + 独立 5% 举牌门槛）
* ==============================================================================
display _newline "=================================================================="
display "PART 3 (E2b): ENTRY DEPTH GRADIENT (<5% vs >=5% & 5% PLACARD THRESHOLD)"
display "=================================================================="
preserve
keep if gvar == 0 | depth_ge5 == 0
qui tab stkcd if gvar > 0
assert r(r) == 522
foreach v of local mech14 {
    run_p3_row `v', posthandle(`p3file') task("E2b_Depth1pct") label("Entry_1to5pct_522")
}
restore

preserve
keep if gvar == 0 | depth_ge5 == 1
qui tab stkcd if gvar > 0
assert r(r) == 106
foreach v of local mech14 {
    run_p3_row `v', posthandle(`p3file') task("E2b_Depth1pct") label("Entry_ge5pct_106")
}
restore

* Independent 5% placard-threshold full sample (158 treated / 3,047 control)
preserve
use "$DATA\panel_thresh5_enriched.dta", clear
assert _N == 19153
qui tab stkcd if gvar > 0
assert r(r) == 158
foreach v in SOE_share I_SOE_5pct TE PTE SE lnK_raw lnL_raw lnY_raw lnYL_raw ln_assets ln_equity ln_paidin_surp ln_liab Lev I_ltborrow ltb_assets_z_w financial_expense_assets finexp_liab_w intexp_id_nm_w Indep Sep RD {
    run_p3_row `v', posthandle(`p3file') task("E2b_Thresh5") label("Thresh5_Placard_158")
}
restore

* ==============================================================================
* PART 4 (E3 & E7): 导出 HonestDiD 所需精确 e(b) 与 e(V) 矩阵
* ==============================================================================
display _newline "=================================================================="
display "PART 4 (E3 & E7): EXPORT EXACT e(b) & e(V) FOR CAPITAL & PRETREND-REJ"
display "=================================================================="
foreach v in ln_paidin_surp ln_equity ln_assets lnK_raw ROA ln_liab {
    export_p3_bv `v', tag("`v'") outdir("$OUT_CSV")
}
* Also export Ind1xYr demeaned TE for E7 smoothness check
bysort ind1_yr: egen double _mu1_te = mean(TE)
gen double dm1_TE = TE - _mu1_te
export_p3_bv dm1_TE, tag("dm1_TE") outdir("$OUT_CSV")
drop _mu1_te dm1_TE

* Also export E1 433-firm clean sample TE & ln_paidin_surp b & V
preserve
drop if trunc_suspect_ge1 == 1
export_p3_bv TE, tag("TE_clean433") outdir("$OUT_CSV")
export_p3_bv ln_paidin_surp, tag("ln_paidin_surp_clean433") outdir("$OUT_CSV")
restore

* ==============================================================================
* PART 5 (E8): 纯固定资产净额（不含在建工程）四套 DEA 前沿与 lnK_fix
* ==============================================================================
display _newline "=================================================================="
display "PART 5 (E8): PURE FIXED-ASSETS NET (EXCL. CIP) DEA FRONTIERS & lnK_fix"
display "=================================================================="
foreach v in lnK_fix TE_fix_log_yr PTE_fix_log_yr TE_fix_log_ind PTE_fix_log_ind TE_fix_lv_yr PTE_fix_lv_yr TE_fix_lv_ind PTE_fix_lv_ind {
    run_p3_row `v', posthandle(`p3file') task("E8_FixedDEA") label("PureFixed_ExclCIP")
}

* Save & export summary table
postclose `p3file'
use "$OUT_CSV\phase3_stata_summary.dta", clear
export delimited using "$OUT_CSV\phase3_stata_summary.csv", replace
erase "$OUT_CSV\phase3_stata_summary.dta"

display _newline "=================================================================="
display "SCRIPT 04 (E1/E2/E3/E7/E8) COMPLETED SUCCESSFULLY"
display "=================================================================="
log close
