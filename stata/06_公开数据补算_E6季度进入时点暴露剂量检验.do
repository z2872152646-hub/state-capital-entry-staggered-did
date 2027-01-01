* ==============================================================================
* 06_公开数据补算_E6季度进入时点暴露剂量检验.do
* 用途：检验 H1（Q1—Q2 上半年进入，297 家，当年暴露 6—12 月） vs.
*       H2（Q3—Q4 下半年进入，331 家，当年暴露 1—6 月）在 e=0 与总体 ATT 的差异
* ==============================================================================

clear all
set more off
set matsize 2000
set seed 20261201

* 自动识别项目根目录（便携相对路径，无需修改）
if "$ROOT" == "" {
    capture confirm file "01_分析面板数据_dta\e6_quarterly_master_merge.dta"
    if _rc == 0 {
        global ROOT "`c(pwd)'"
    }
    else {
        capture confirm file "..\01_分析面板数据_dta\e6_quarterly_master_merge.dta"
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
log using "$LOG\06_E6季度进入时点检验.log", replace text

tempname fh
postfile `fh' str16 grp str24 varname double att se pval pre_p e0_b e0_se e0_p long N_obs using "$TAB\e6_h1_h2_results.dta", replace

foreach g in H1 H2 {
    foreach v in ln_paidin_surp ln_equity ln_assets lnL_raw lnY_raw Lev TE {
        use "$DATA\e6_quarterly_master_merge.dta", clear
        if "`g'" == "H1" {
            keep if gvar == 0 | is_h1_entry == 1
        }
        else {
            keep if gvar == 0 | is_h1_entry == 0
        }
        qui count if !missing(`v')
        local n_obs = r(N)
        qui csdid `v', ivar(stkcd) time(year) gvar(gvar) notyet bal(pair) wboot reps(500) rseed(20261201)
        local pp = e(wald_pvalue)
        qui estat simple
        matrix MS = r(table)
        local b  = MS[1,1]
        local se = MS[2,1]
        local p  = MS[4,1]
        qui estat event, window(-4 5)
        matrix ME = r(table)
        local c0 = colnumb(ME, "Tp0")
        if missing(`c0') local c0 = colnumb(ME, "e=0")
        if missing(`c0') local c0 = colnumb(ME, "T0")
        if missing(`c0') {
            local cnames : colnames ME
            display as text "EVENT COLNAMES: `cnames'"
            local c0 = 6
        }
        local e0_b = ME[1, `c0']
        local e0_se = ME[2, `c0']
        local e0_p = ME[4, `c0']
        display as res "`g' | `v' | ATT=" %9.5f `b' " (p=" %6.4f `p' ") [Pre=" %6.4f `pp' "] | e0=" %9.5f `e0_b' " (p=" %6.4f `e0_p' ")"
        post `fh' ("`g'") ("`v'") (`b') (`se') (`p') (`pp') (`e0_b') (`e0_se') (`e0_p') (`n_obs')
    }
}

postclose `fh'
use "$TAB\e6_h1_h2_results.dta", clear
export delimited using "$TAB\e6_h1_h2_results.csv", replace
erase "$TAB\e6_h1_h2_results.dta"
log close
exit, clear
