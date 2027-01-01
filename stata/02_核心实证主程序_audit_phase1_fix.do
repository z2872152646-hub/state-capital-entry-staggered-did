* ==============================================================================
* audit_phase1_fix.do
* Phase 1 Econometric Audit, Bug Fixes, and Full Re-estimation (Tasks 1 - 8)
*
* Read-only on original workspace files; all inputs/outputs live under:
*   $ROOT\01_分析面板数据_dta\ & $ROOT\04_实证结果与图表_output\
*
* Baseline sample (strictly unchanged):
*   2015-2024, 2,829 firms (628 treated, 2,201 never-treated), 16,967 obs
*   csdid ..., ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
* ==============================================================================
clear all
set more off
set varabbrev off
set matsize 11000

* 自动识别项目根目录（支持独立运行或由 00_一键运行全部Stata脚本_master.do 调用）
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

local data_dir "$DATA"
local out_csv  "$OUT_CSV"

capture log close
log using "$OUT_LOG\02_audit_phase1_fix.log", replace text

* Helper program: run csdid + estat simple (+ optional event) and post to results file
capture program drop run_csdid_row
program define run_csdid_row
    syntax varname, Posthandle(name) Task(string) Label(string) [Dropmissing Eventwin(string) Control(string)]
    local y "`varlist'"
    local copts "ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)"
    if "`control'" != "" local copts "`copts' `control'"

    qui count if !missing(`y')
    local n_obs = r(N)
    qui tab stkcd if !missing(`y') & gvar > 0
    local n_tr = r(r)
    qui tab stkcd if !missing(`y') & gvar == 0
    local n_co = r(r)

    display "----- [`task'] `label' (`y', N=`n_obs', tr=`n_tr', co=`n_co') -----"
    capture qui csdid `y', `copts'
    if _rc != 0 {
        display as error "ERROR running csdid for `y': rc=" _rc
        post `posthandle' ("`task'") ("`label'") ("`y'") (.) (.) (.) (.) (.) (.) (.) (`n_obs') (`n_tr') (`n_co')
        exit
    }
    local pre_p = e(wald_pvalue)
    local pre_stat = e(wald_stat)
    local pre_df = e(wald_df)

    local eopts ""
    if "`dropmissing'" != "" local eopts ", dropmissing"
    capture noisily csdid_estat simple `eopts'
    if _rc != 0 {
        capture noisily csdid_estat simple, dropmissing
    }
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
    display "  SIMPLE: ATT=" %10.6f `att' "  SE=" %9.6f `se' "  p=" %8.6f `pv' "  PreP=" %8.6f `pre_p'
    post `posthandle' ("`task'") ("`label'") ("`y'") (`att') (`se') (`z') (`pv') (`pre_p') (`pre_stat') (`pre_df') (`n_obs') (`n_tr') (`n_co')

    if "`eventwin'" != "" {
        capture noisily csdid_estat event, window(`eventwin') `dropmissing'
    }
end

* Helper program: export event study table from r(table) to CSV
capture program drop export_event_csv
program define export_event_csv
    syntax, Filename(string) Varlabel(string)
    tempname T
    matrix `T' = r(table)
    local cnames : colnames `T'
    local ncols = colsof(`T')
    preserve
    clear
    set obs `ncols'
    gen str32 var = "`varlabel'"
    gen str16 term = ""
    gen double b = .
    gen double se = .
    gen double z = .
    gen double pvalue = .
    gen double ll = .
    gen double ul = .
    forvalues j = 1/`ncols' {
        local cn : word `j' of `cnames'
        qui replace term   = "`cn'" in `j'
        qui replace b      = `T'[1, `j'] in `j'
        qui replace se     = `T'[2, `j'] in `j'
        qui replace z      = `T'[3, `j'] in `j'
        qui replace pvalue = `T'[4, `j'] in `j'
        qui replace ll     = `T'[5, `j'] in `j'
        qui replace ul     = `T'[6, `j'] in `j'
    }
    export delimited using "`filename'", replace
    restore
end

* Helper program: export e(b) and e(V) after `csdid_estat event, window(-4 5) post`
capture program drop export_honest_bv
program define export_honest_bv
    syntax varname, Outdir(string)
    local y "`varlist'"
    qui csdid `y', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    qui csdid_estat event, window(-4 5) post
    tempname B V
    matrix `B' = e(b)
    matrix `V' = e(V)
    local cnames : colnames `B'
    local k = colsof(`B')

    * Export b vector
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
    export delimited using "`outdir'\honest_b_`y'.csv", replace
    restore

    * Export V matrix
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
    export delimited using "`outdir'\honest_V_`y'.csv", replace
    restore
    display "Exported honest_b_`y'.csv & honest_V_`y'.csv (k=`k')"
end

* Helper program: Exact Sun & Abraham (2021) IW estimator with i.ind#i.year FE
capture program drop run_sunab_indyr
program define run_sunab_indyr
    syntax varname, Indyr(varname) Posthandle(name) Label(string)
    local y "`varlist'"
    preserve
    qui keep if !missing(`y')
    qui count
    local n_obs = r(N)
    qui tab stkcd if gvar > 0
    local n_tr = r(r)
    qui tab stkcd if gvar == 0
    local n_co = r(r)

    * Create cohort x relative-time dummies (omit e = -1 for every cohort)
    local dvars ""
    local prevars ""
    local post_lc ""
    local tot_post_w = 0

    forvalues g = 2016/2024 {
        forvalues t = 2015/2024 {
            local e = `t' - `g'
            if `e' == -1 continue
            qui count if gvar == `g' & year == `t'
            local ngt = r(N)
            if `ngt' == 0 continue
            local em = cond(`e' < 0, "m`=abs(`e')'", "p`e'")
            local dv "D_`g'_`em'"
            qui gen byte `dv' = (gvar == `g' & year == `t')
            local dvars "`dvars' `dv'"
            if `e' < -1 {
                local prevars "`prevars' `dv'"
            }
            if `e' >= 0 {
                local tot_post_w = `tot_post_w' + `ngt'
            }
        }
    }

    qui xtset stkcd year
    qui xtreg `y' `dvars' i.`indyr', fe vce(cluster stkcd)
    * Test pre-trends jointly (only non-omitted pre vars)
    local pre_ok ""
    foreach pv of local prevars {
        if _se[`pv'] > 0 local pre_ok "`pre_ok' `pv'"
    }
    qui test `pre_ok'
    local pre_p = r(p)
    local pre_f = r(F)
    local pre_df = r(df)

    * Re-normalize post weights over non-omitted post cells and run lincom
    local tot_ok_w = 0
    forvalues g = 2016/2024 {
        forvalues t = `g'/2024 {
            local e = `t' - `g'
            local dv "D_`g'_p`e'"
            capture confirm variable `dv'
            if _rc != 0 continue
            if _se[`dv'] == 0 continue
            qui count if gvar == `g' & year == `t'
            local tot_ok_w = `tot_ok_w' + r(N)
        }
    }
    local post_lc ""
    forvalues g = 2016/2024 {
        forvalues t = `g'/2024 {
            local e = `t' - `g'
            local dv "D_`g'_p`e'"
            capture confirm variable `dv'
            if _rc != 0 continue
            if _se[`dv'] == 0 continue
            qui count if gvar == `g' & year == `t'
            local wt : display %15.10f (r(N) / `tot_ok_w')
            local wt = strtrim("`wt'")
            if "`post_lc'" == "" local post_lc "`wt'*`dv'"
            else local post_lc "`post_lc' + `wt'*`dv'"
        }
    }
    qui lincom `post_lc'
    local att = r(estimate)
    local se  = r(se)
    local z   = `att' / `se'
    local pv  = 2 * ttail(r(df), abs(`z'))
    display "  SUNAB(`indyr') `y': ATT=" %10.6f `att' "  SE=" %9.6f `se' "  p=" %8.6f `pv' "  PreP=" %8.6f `pre_p'
    post `posthandle' ("Task8_SunAb") ("`label'") ("`y'") (`att') (`se') (`z') (`pv') (`pre_p') (`pre_f') (`pre_df') (`n_obs') (`n_tr') (`n_co')
    restore
end

* ==============================================================================
* MASTER RESULTS POSTFILE
* ==============================================================================
tempname resfile
postfile `resfile' str20 task str48 label str32 var ///
    double(att se z pvalue pretrend_p pretrend_stat pretrend_df) ///
    long(n_obs n_treated n_control) ///
    using "`out_csv'\phase1_stata_summary.dta", replace

* Load unified master dataset and verify sample counts
use "`data_dir'\phase1_master.dta", clear
assert _N == 16967
qui tab stkcd
assert r(r) == 2829
qui tab stkcd if gvar > 0
assert r(r) == 628
qui tab stkcd if gvar == 0
assert r(r) == 2201
display "VERIFIED MASTER SAMPLE: N=16,967, firms=2,829 (628 treated, 2,201 never-treated)"

* ==============================================================================
* TASK 1: Diagnose & Fix Table 5-5 Algebraic Identity Violation (HIGHEST PRIORITY)
* ==============================================================================
display _newline "=================================================================="
display "TASK 1: TABLE 5-5 ALGEBRAIC IDENTITY AUDIT & CLOSURE ASSERTIONS"
display "=================================================================="

* 1a. Reproduce OLD discrepancy using stored separately-winsorized columns (lnK_old, lnL_old, lnY_old, lnYL_old)
foreach v in lnK_old lnL_old lnY_old lnYL_old lnYL_old_diff {
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    local pp_`v' = e(wald_pvalue)
    qui csdid_estat simple
    tempname Ts
    matrix `Ts' = r(table)
    local s_`v' = `Ts'[1,1]
    local sse_`v' = `Ts'[2,1]
    qui csdid_estat event, window(-3 5)
    tempname Te
    matrix `Te' = r(table)
    local nc = colsof(`Te')
    local pa_`v' = `Te'[1,`nc']
    local pase_`v' = `Te'[2,`nc']
    display "OLD_CHECK `v': Simple=" %10.6f `s_`v'' " (SE=" %8.6f `sse_`v'' ") | EventPostAvg(-3,5)=" %10.6f `pa_`v'' " (SE=" %8.6f `pase_`v'' ") | PreP=" %8.6f `pp_`v''
}
local old_gap_pa = (`pa_lnY_old' - `pa_lnL_old') - `pa_lnYL_old'
local old_gap_s  = (`s_lnY_old' - `s_lnL_old') - `s_lnYL_old'
local fix_old_gap_pa = (`pa_lnY_old' - `pa_lnL_old') - `pa_lnYL_old_diff'
local fix_old_gap_s  = (`s_lnY_old' - `s_lnL_old') - `s_lnYL_old_diff'
display "ROOT CAUSE VERIFIED:"
display "  Old Table 5-5 Event Post_avg gap: (ATT_lnY_old - ATT_lnL_old) - ATT_lnYL_old = " %12.9f `old_gap_pa'
display "  Old Simple gap:                   (ATT_lnY_old - ATT_lnL_old) - ATT_lnYL_old = " %12.9f `old_gap_s'
display "  With exact lnY_old - lnL_old:     Event gap = " %12.9f `fix_old_gap_pa' "  Simple gap = " %12.9f `fix_old_gap_s'
assert abs(`fix_old_gap_pa') < 1e-6
assert abs(`fix_old_gap_s')  < 1e-6

* 1b. Canonical TRUE UNWINSORIZED inputs/outputs (consistent with DEA inputs & paper's unwinsorized claim)
foreach v in lnK_raw lnL_raw lnY_raw lnYL_raw {
    run_csdid_row `v', posthandle(`resfile') task("Task1_IO") label("Canonical_Unwinsor_Simple")
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    qui csdid_estat simple
    tempname Ts
    matrix `Ts' = r(table)
    local cs_`v' = `Ts'[1,1]
    local csse_`v' = `Ts'[2,1]
    local csp_`v' = `Ts'[4,1]
    local cpre_`v' = e(wald_pvalue)

    qui csdid_estat event, window(-4 5)
    tempname Te
    matrix `Te' = r(table)
    local nc = colsof(`Te')
    local ce_`v' = `Te'[1,`nc']
    local cese_`v' = `Te'[2,`nc']
    local cep_`v' = `Te'[4,`nc']
    export_event_csv, filename("`out_csv'\task1_event_`v'.csv") varlabel("`v'")
    post `resfile' ("Task1_IO_Evt") ("Canonical_Unwinsor_PostAvg_m4p5") ("`v'") (`ce_`v'') (`cese_`v'') (`Te'[3,`nc']) (`cep_`v'') (`cpre_`v'') (e(wald_stat)) (e(wald_df)) (16967) (628) (2201)
    display "CANONICAL `v': Simple=" %10.6f `cs_`v'' " (p=" %8.6f `csp_`v'' ") | PostAvg(-4,5)=" %10.6f `ce_`v'' " (p=" %8.6f `cep_`v'' ") | PreP=" %8.6f `cpre_`v''
}

* MANDATORY CLOSURE ASSERTIONS (Task 1)
local err_simple = abs((`cs_lnY_raw' - `cs_lnL_raw') - `cs_lnYL_raw')
local err_event  = abs((`ce_lnY_raw' - `ce_lnL_raw') - `ce_lnYL_raw')
display "TASK 1 CLOSURE ASSERTION (Unwinsorized Simple): |ATT(lnY) - ATT(lnL) - ATT(lnY/L)| = " %15.12f `err_simple'
display "TASK 1 CLOSURE ASSERTION (Unwinsorized Event):  |ATT(lnY) - ATT(lnL) - ATT(lnY/L)| = " %15.12f `err_event'
assert `err_simple' < 1e-6
assert `err_event'  < 1e-6
display ">>> TASK 1 CLOSURE ASSERTION PASSED (err < 1e-6) <<<"

* Also post consistent-winsorized lnK_old, lnL_old, lnY_old, lnYL_old_diff for audit table comparison
foreach v in lnK_old lnL_old lnY_old lnYL_old_diff {
    run_csdid_row `v', posthandle(`resfile') task("Task1_IO_Win") label("Winsor_Consistent_Simple")
}

* ==============================================================================
* TASK 2: Diagnose ln Y (+10%) vs Growth (-0.89%) Direction Contradiction
* ==============================================================================
display _newline "=================================================================="
display "TASK 2: DIAGNOSE ln Y vs GROWTH CONTRADICTION"
display "=================================================================="

* 2a. Full event study e = -4..5 for Growth (already exported lnY_raw above!)
run_csdid_row Growth, posthandle(`resfile') task("Task2_Growth") label("Growth_Winsor_NonMiss") dropmissing
qui csdid Growth, ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
qui csdid_estat event, window(-4 5) dropmissing
export_event_csv, filename("`out_csv'\task2_event_Growth.csv") varlabel("Growth")

* 2b. Exact same non-missing Growth subsample (N=14,381):
*     (1) Growth (winsorized)
*     (2) Growth_raw_gsub (unwinsorized pct change)
*     (3) d_lnY_gsub (unwinsorized log first difference lnY_t - lnY_{t-1})
*     (4) lnY_raw_gsub (lnY_raw restricted to Growth non-missing observations)
foreach v in Growth_raw_gsub d_lnY_gsub lnY_raw_gsub {
    run_csdid_row `v', posthandle(`resfile') task("Task2_Growth") label("SameSubsample_14381") dropmissing
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    qui csdid_estat event, window(-4 5) dropmissing
    export_event_csv, filename("`out_csv'\task2_event_`v'.csv") varlabel("`v'")
}

* 2c. Also check d_lnY_panel (within-panel consecutive diff) and check pre-treatment Growth mean at e=-4..-1
run_csdid_row d_lnY_panel, posthandle(`resfile') task("Task2_Growth") label("WithinPanel_Consec_dlnY") dropmissing

* Diagnostic table: mean Growth & d_lnY_gsub by event time e = -4..5 for treated vs calendar-year-matched controls
preserve
gen int e_rel = year - first_treat if !missing(first_treat)
display "Treated raw mean of Growth and d_lnY_gsub by event time e = -4..5:"
tabstat Growth d_lnY_gsub lnY_raw if inrange(e_rel, -4, 5), by(e_rel) stats(n mean p50) format(%9.4f)
restore

* ==============================================================================
* TASK 3: Debt Numerator/Denominator, Extensive Margin & True Financing Cost
* ==============================================================================
display _newline "=================================================================="
display "TASK 3: DEBT DECOMPOSITION, EXTENSIVE MARGIN & FINANCING COST"
display "=================================================================="

* 3.1 Scale & Numerator/Denominator Decomposition
foreach v in ln_assets Size ln_equity ln_equity_par ln_paidin_surp ln_liab ln_noncur_p1 ln_ltborrow_p1 ln_intdebt_p1 Lev {
    run_csdid_row `v', posthandle(`resfile') task("Task3_Scale") label("NumDenom_Decomp") dropmissing
}
* Export event studies for key balance-sheet mechanics (ln_assets, ln_equity, ln_paidin_surp, ln_liab, Lev)
foreach v in ln_assets ln_equity ln_paidin_surp ln_liab Lev {
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    qui csdid_estat event, window(-4 5) dropmissing
    export_event_csv, filename("`out_csv'\task3_event_`v'.csv") varlabel("`v'")
}

* 3.2 Long-Term Borrowing Extensive & Full-Sample Margins vs Non-Missing Intensive Margin
foreach v in I_ltborrow ltb_assets_z_w ltb_assets_z_raw ltb_liab_z_w ltb_liab_z_raw longterm_borrow_assets longterm_borrow_share ltb_assets_nm_raw ltb_liab_nm_raw {
    run_csdid_row `v', posthandle(`resfile') task("Task3_LTB") label("Extensive_vs_Intensive") dropmissing
}

* 3.3 True Financing Cost Stripping Deleveraging Denominator Effect
foreach v in financial_expense_assets finexp_liab_w finexp_liab_raw intexp_liab_nm_w intexp_liab_nm_raw intexp_liab_z_w intexp_liab_z_raw intexp_id_nm_w intexp_id_z_w finexp_id_w intinc_assets_nm_w intinc_assets_z_w cash_assets_w {
    run_csdid_row `v', posthandle(`resfile') task("Task3_Cost") label("DebtScaled_FinCost") dropmissing
}

* ==============================================================================
* TASK 4: Unconditional First Stage, Top-10 Truncation & Symmetric Non-Attrition
* ==============================================================================
display _newline "=================================================================="
display "TASK 4: FIRST STAGE, TOP-10 TRUNCATION & SYMMETRIC NON-ATTRITION"
display "=================================================================="

* 4.1 Unconditional First-Stage Dynamic Path (no bad controls)
foreach v in SOE_share I_SOE_1pct {
    run_csdid_row `v', posthandle(`resfile') task("Task4_FirstStage") label("Unconditional_FirstStage")
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    qui csdid_estat event, window(-4 5)
    export_event_csv, filename("`out_csv'\task4_event_`v'.csv") varlabel("`v'")
}

* 4.2 Top-10 Shareholder Rank-Truncation Noise Robustness
* (a) Drop all 195 treated firms where rank10_share(g-1) >= 1.0%
preserve
drop if trunc_suspect_ge1 == 1
foreach v in TE lnL_raw lnY_raw Lev {
    run_csdid_row `v', posthandle(`resfile') task("Task4_Trunc") label("Drop_Rank10_ge1pct_195")
}
restore

* (b) Drop 61 strict suspect treated firms where rank10_share(g-1) >= 1.0% AND SOE_share(g) <= rank10_share(g-1)
preserve
drop if trunc_suspect_strict == 1
foreach v in TE lnL_raw lnY_raw Lev {
    run_csdid_row `v', posthandle(`resfile') task("Task4_Trunc") label("Drop_StrictSuspect_61")
}
restore

* 4.3 Symmetric Non-Attrition Subsample (2016-2019 cohorts, 185 continuous treated)
* (a) Reference: asymmetric (185 continuous treated + all 2,201 controls)
preserve
keep if (gvar == 0) | (sym_tr19_stay == 1)
run_csdid_row TE, posthandle(`resfile') task("Task4_SymAttr") label("Asym_185tr_2201ctrl")
qui csdid TE, ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
qui csdid_estat event, window(-4 5)
export_event_csv, filename("`out_csv'\task4_event_TE_asym185.csv") varlabel("TE_asym185")
restore

* (b) Strict Symmetric 10-year continuous controls (185 continuous treated + 323 continuous 2015-2024 controls)
preserve
keep if (sym_tr19_stay == 1) | (gvar == 0 & sym_ctrl_10yr == 1)
foreach v in TE lnL_raw lnY_raw Lev {
    run_csdid_row `v', posthandle(`resfile') task("Task4_SymAttr") label("SymStrict_185tr_323ctrl10yr")
}
qui csdid TE, ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
qui csdid_estat event, window(-4 5)
export_event_csv, filename("`out_csv'\task4_event_TE_sym10yr.csv") varlabel("TE_sym10yr")
restore

* (c) Symmetric 7-year-window controls union (185 continuous treated + 681 controls surviving >=1 full 7yr cohort window)
preserve
keep if (sym_tr19_stay == 1) | (gvar == 0 & sym_ctrl_any7 == 1)
foreach v in TE lnL_raw lnY_raw Lev {
    run_csdid_row `v', posthandle(`resfile') task("Task4_SymAttr") label("SymUnion7_185tr_681ctrl")
}
qui csdid TE, ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
qui csdid_estat event, window(-4 5)
export_event_csv, filename("`out_csv'\task4_event_TE_sym7yr.csv") varlabel("TE_sym7yr")
restore

* ==============================================================================
* TASK 5: DEA Joint Monetary Unit Shift & Log Industry/Size Frontiers
* ==============================================================================
display _newline "=================================================================="
display "TASK 5: DEA JOINT MONETARY UNIT SHIFT & LOG FRONTIERS"
display "=================================================================="

preserve
use "`data_dir'\phase1_dea.dta", clear
assert _N == 16967
foreach v in TE_base0 TE_j_k3 TE_j_w4 TE_j_m6 TE_j_m4 TE_j_m8 TE_j_p8 TE_yonly_w4 TE_m4 TE_m8 TE_p8 ///
             PTE_base0 PTE_j_k3 PTE_j_w4 PTE_j_m6 PTE_j_m4 PTE_j_m8 PTE_j_p8 PTE_yonly_w4 ///
             TE_log_ind PTE_log_ind SE_log_ind TE_log_indraw PTE_log_indraw ///
             TE_log_sz PTE_log_sz SE_log_sz TE_lv_indfill PTE_lv_indfill {
    run_csdid_row `v', posthandle(`resfile') task("Task5_DEA") label("DEA_Spec") dropmissing
}
restore

* ==============================================================================
* TASK 6: Export Exact Event-Study b & V for Formal Rambachan-Roth HonestDiD
* ==============================================================================
display _newline "=================================================================="
display "TASK 6: EXPORT EXACT e(b) AND e(V) FOR FORMAL HONESTDID"
display "=================================================================="

foreach v in TE lnL_raw lnY_raw Lev {
    export_honest_bv `v', outdir("`out_csv'")
}

* ==============================================================================
* TASK 7: Standard Semi-Parametric Gross-Output TFP (FE-OLS, Wooldridge-LP, ACF)
* ==============================================================================
display _newline "=================================================================="
display "TASK 7: STANDARD GROSS-OUTPUT TFP (FE-OLS, WOOLDRIDGE-LP, ACF)"
display "=================================================================="

preserve
use "`data_dir'\phase1_tfp.dta", clear
assert _N == 16967
foreach v in TFP_LP03_fix TFP_WLP_fix TFP_ACF_fix TFP_OLS_fix TFP_FEgo_fix TFP_FE2f_fix ///
             TFP_LP03_dea TFP_WLP_dea TFP_ACF_dea TFP_OLS_dea TFP_FEgo_dea TFP_FE2f_dea {
    run_csdid_row `v', posthandle(`resfile') task("Task7_TFP") label("GrossOutput_TFP") dropmissing
}
* Export event studies for primary fixed-asset gross-output TFP specs
foreach v in TFP_LP03_fix TFP_WLP_fix TFP_ACF_fix TFP_OLS_fix TFP_FEgo_fix {
    qui csdid `v', ivar(stkcd) time(year) gvar(gvar) bal(pair) rseed(20261201)
    qui csdid_estat event, window(-4 5) dropmissing
    export_event_csv, filename("`out_csv'\task7_event_`v'.csv") varlabel("`v'")
}
restore

* ==============================================================================
* TASK 8: Unweighted TE 503/62 Split, IndxYear Shock Control & Institutional Het
* ==============================================================================
display _newline "=================================================================="
display "TASK 8: TE 503/62 SPLIT, INDxYEAR CONTROL & INSTITUTIONAL HET"
display "=================================================================="

* 8.1b Unweighted TE decomposition: 2017-2024 all 565 vs 503 mature vs 62 newly-listed
* Pure Stata definition identical to audit_task2_stata.do
qui xtset stkcd year
qui gen double _d_te  = TE  - L.TE
qui gen double _d_roa = ROA - L.ROA
qui gen byte _cov_ok = (year == first_treat - 1) & ///
    !missing(TE, _d_te, ROA, _d_roa, Lev, Size, Cashflow) if first_treat >= 2017 & !missing(first_treat)
qui bysort stkcd: egen byte eb_ok = max(_cov_ok)

* Verify counts (must be 565 = 503 + 62)
qui tab stkcd if inrange(gvar, 2017, 2024)
display "2017-2024 all treated firms = " r(r)
assert r(r) == 565
qui tab stkcd if inrange(gvar, 2017, 2024) & eb_ok == 1
display "2017-2024 mature 503 firms  = " r(r)
assert r(r) == 503
qui tab stkcd if inrange(gvar, 2017, 2024) & eb_ok == 0
display "2017-2024 new 62 firms      = " r(r)
assert r(r) == 62

* All 565 (notyet & nevertreated)
preserve
keep if gvar == 0 | inrange(gvar, 2017, 2024)
run_csdid_row TE, posthandle(`resfile') task("Task8_TE503") label("TE_2017_24_All565_notyet")
run_csdid_row TE, posthandle(`resfile') task("Task8_TE503") label("TE_2017_24_All565_never") control("nevertreated")
restore

* Mature 503 (notyet & nevertreated)
preserve
keep if gvar == 0 | (inrange(gvar, 2017, 2024) & eb_ok == 1)
run_csdid_row TE, posthandle(`resfile') task("Task8_TE503") label("TE_Mature503_notyet")
run_csdid_row TE, posthandle(`resfile') task("Task8_TE503") label("TE_Mature503_never") control("nevertreated")
restore

* Newly-listed 62 (nevertreated, dropmissing)
preserve
keep if gvar == 0 | (inrange(gvar, 2017, 2024) & eb_ok == 0)
run_csdid_row TE, posthandle(`resfile') task("Task8_TE503") label("TE_New62_never") dropmissing control("nevertreated")
restore
drop _d_te _d_roa _cov_ok eb_ok

* 8.2 Industry x Year Shock Controls
* (a) Industry x Year demeaned CS-DID (1-digit sector x year & 2-char industry x year)
local core_vars "TE lnL_raw lnY_raw lnYL_raw Lev ln_equity ln_liab ln_ltborrow_p1 I_ltborrow finexp_liab_w financial_expense_assets"
foreach v of local core_vars {
    * Demean by 1-digit sector x year (ind1_yr)
    bysort ind1_yr: egen double _mu1_`v' = mean(`v')
    gen double dm1_`v' = `v' - _mu1_`v'
    run_csdid_row dm1_`v', posthandle(`resfile') task("Task8_IndYrDM1") label("CS_Ind1xYr_Demean") dropmissing

    * Demean by 2-char CSRC industry x year (ind_csrc2_id x year)
    bysort ind_csrc2_id year: egen double _mu2_`v' = mean(`v')
    gen double dm2_`v' = `v' - _mu2_`v'
    run_csdid_row dm2_`v', posthandle(`resfile') task("Task8_IndYrDM2") label("CS_Ind2xYr_Demean") dropmissing
}

* (b) Exact Sun & Abraham (2021) Interaction-Weighted Estimator with i.ind1_yr FE & firm FE
foreach v of local core_vars {
    run_sunab_indyr `v', indyr(ind1_yr) posthandle(`resfile') label("SunAb_Ind1xYr_FE")
}

* 8.3 Institutional Heterogeneity
* (a) Time-Period Cohorts: 2016-2017 (Early) vs 2018-2020 (Bailout Wave) vs 2021-2024 (Late)
local het_vars "TE lnL_raw lnY_raw Lev ln_equity ln_liab ln_ltborrow_p1 I_ltborrow finexp_liab_w financial_expense_assets"

preserve
keep if gvar == 0 | inlist(gvar, 2016, 2017)
foreach v of local het_vars {
    run_csdid_row `v', posthandle(`resfile') task("Task8_Period") label("Period_2016_2017_Early") dropmissing
}
restore

preserve
keep if gvar == 0 | inlist(gvar, 2018, 2019, 2020)
foreach v of local het_vars {
    run_csdid_row `v', posthandle(`resfile') task("Task8_Period") label("Period_2018_2020_Bailout") dropmissing
}
restore

preserve
keep if gvar == 0 | inlist(gvar, 2021, 2022, 2023, 2024)
foreach v of local het_vars {
    run_csdid_row `v', posthandle(`resfile') task("Task8_Period") label("Period_2021_2024_Late") dropmissing
}
restore

* (b) Pre-Treatment Financial Constraint Split (High vs Low Lev, Small vs Large Size, Low vs High Cashflow)
sort stkcd year
by stkcd: gen double _lev_init  = Lev[1]
by stkcd: gen double _size_init = Size[1]
by stkcd: gen double _cf_init   = Cashflow[1]
* For treated firms, use exact g-1 value
gen double _lev_gm1  = Lev      if year == first_treat - 1
gen double _size_gm1 = Size     if year == first_treat - 1
gen double _cf_gm1   = Cashflow if year == first_treat - 1
bysort stkcd: egen double pre_Lev  = max(_lev_gm1)
bysort stkcd: egen double pre_Size = max(_size_gm1)
bysort stkcd: egen double pre_CF   = max(_cf_gm1)
replace pre_Lev  = _lev_init  if gvar == 0
replace pre_Size = _size_init if gvar == 0
replace pre_CF   = _cf_init   if gvar == 0

* Split by firm-level median across the 2,829 firms
bysort stkcd: gen byte _first = (_n == 1)
qui sum pre_Lev if _first == 1, detail
local med_lev = r(p50)
qui sum pre_Size if _first == 1, detail
local med_size = r(p50)
qui sum pre_CF if _first == 1, detail
local med_cf = r(p50)
display "Pre-treatment firm medians: Lev=" %8.4f `med_lev' "  Size=" %8.4f `med_size' "  CF=" %8.4f `med_cf'

gen byte hi_Lev  = (pre_Lev  >= `med_lev')
gen byte hi_Size = (pre_Size >= `med_size')
gen byte lo_CF   = (pre_CF   <  `med_cf')

foreach grp in "hi_Lev == 1" "hi_Lev == 0" "hi_Size == 0" "hi_Size == 1" "lo_CF == 1" "lo_CF == 0" {
    local glbl = subinstr(subinstr("`grp'", " == ", "_", .), " ", "", .)
    preserve
    keep if `grp'
    foreach v in TE lnL_raw lnY_raw Lev ln_equity ln_liab I_ltborrow finexp_liab_w {
        run_csdid_row `v', posthandle(`resfile') task("Task8_FinConst") label("`glbl'") dropmissing
    }
    restore
}
drop _lev_init _size_init _cf_init _lev_gm1 _size_gm1 _cf_gm1 pre_Lev pre_Size pre_CF _first hi_Lev hi_Size lo_CF

* Close and export master Stata summary table to CSV
postclose `resfile'
use "`out_csv'\phase1_stata_summary.dta", clear
export delimited using "`out_csv'\phase1_stata_summary.csv", replace
display _newline "=================================================================="
display "ALL PHASE 1 STATA TASKS COMPLETED SUCCESSFULLY"
display "=================================================================="
log close
