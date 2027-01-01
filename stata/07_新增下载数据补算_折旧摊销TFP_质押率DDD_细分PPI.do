* ==============================================================================
* 07_新增下载数据补算_折旧摊销TFP_质押率DDD_细分PPI.do
* 用途：基于用户新下载的三份官方原始表跑完：
*   1. 问题 8：扣除折旧摊销后的净中间投入 TFP（LP / GNR-ACF / Ind×Yr OLS / FE-OLS）CS-DID
*   2. E4 升级：国家统计局 8 大分类子指数 PPI + CPI 平减 CS-DID
*   3. E5b 升级：2018Q4 12 省纾困基金 × 事前个股股权质押率（中位/20%门槛/连续）DDD & DD
* ==============================================================================

clear all
set more off
set matsize 2000
set seed 20261201

* 自动识别项目根目录（便携相对路径，无需修改）
if "$ROOT" == "" {
    capture confirm file "01_分析面板数据_dta\phase5_da_pledge_ppi.dta"
    if _rc == 0 {
        global ROOT "`c(pwd)'"
    }
    else {
        capture confirm file "..\01_分析面板数据_dta\phase5_da_pledge_ppi.dta"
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
log using "$LOG\07_Phase5_DA_Pledge_SubPPI.log", replace text

use "$DATA\phase5_da_pledge_ppi.dta", clear
assert _N == 16967
xtset stkcd year

tempname fh
postfile `fh' str24 module str32 varname double coef se tstat pval pretrend_p long N using "$TAB\phase5_results.dta", replace

* ==============================================================================
* MODULE 1: 问题 8 — 营业成本减折旧摊销 TFP (CS-DID)
* ==============================================================================
display _newline "=================================================================="
display "MODULE 1: Problem 8 — D&A-Stripped Gross-Output TFP (CS-DID)"
display "=================================================================="

foreach v in tfp_GO_LP2003_exDA tfp_GO_GNR_ACF_exDA tfp_GO_OLS_IndYr_exDA tfp_GO_FE_OLS_exDA {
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
    display as res "P8_EXDA | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | p=" %8.4f `p' " | PreP=" %8.4f `pp' " | N=" `n_obs'
    post `fh' ("P8_TFP_EXDA") ("`v'") (`b') (`se') (`z') (`p') (`pp') (`n_obs')
}

* ==============================================================================
* MODULE 2: E4 升级 — 国家统计局 8 大分类子指数 PPI + CPI 平减 (CS-DID)
* ==============================================================================
display _newline "=================================================================="
display "MODULE 2: E4 Upgrade — NBS 8-Category Sub-Index PPI/CPI Deflation"
display "=================================================================="

foreach v in lnY_real_sub lnK_real_sub lnYL_real_sub ln_assets_real_sub ln_paidin_real_sub {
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
    display as res "E4_SUB | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | p=" %8.4f `p' " | PreP=" %8.4f `pp' " | N=" `n_obs'
    post `fh' ("E4_SUBPPI_CSDID") ("`v'") (`b') (`se') (`z') (`p') (`pp') (`n_obs')
}

* ==============================================================================
* MODULE 3: E5b 升级 — 2018Q4 12 省纾困基金 × 事前个股股权质押率 (DDD & DD)
* ==============================================================================
display _newline "=================================================================="
display "MODULE 3: E5b Upgrade — Bailout Funds x Pre-2018 Equity Pledge DDD"
display "=================================================================="

gen byte p18_x_hp     = post2018 * high_pledge_pre18
gen byte p18_x_hp20   = post2018 * high_pledge_20pct
gen byte p18_x_bf     = post2018 * bailout_prov_2018
gen byte ddd_bf_hp    = post2018 * bailout_prov_2018 * high_pledge_pre18
gen byte ddd_bf_hp20  = post2018 * bailout_prov_2018 * high_pledge_20pct
gen double p18_x_pl   = post2018 * pledge_pre18
gen double ddd_bf_pl  = post2018 * bailout_prov_2018 * pledge_pre18

* 3a: 12 纾困省 × 事前高质押率（高于中位数）DDD
foreach v in D_it SOE_share ln_paidin_surp ln_equity lnL_raw lnY_raw Lev TE {
    qui xtreg `v' p18_x_hp p18_x_bf ddd_bf_hp i.year if !missing(high_pledge_pre18), fe vce(cluster stkcd)
    local b  = _b[ddd_bf_hp]
    local se = _se[ddd_bf_hp]
    local t  = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`t'))
    display as res "DDD_PL_MED | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | p=" %8.4f `p' " | N=" e(N)
    post `fh' ("E5b_DDD_PL_MED") ("`v'") (`b') (`se') (`t') (`p') (.) (e(N))
}

* 3b: 12 纾困省 × 事前重度质押（>=20%）DDD
foreach v in D_it SOE_share ln_paidin_surp Lev TE {
    qui xtreg `v' p18_x_hp20 p18_x_bf ddd_bf_hp20 i.year if !missing(high_pledge_20pct), fe vce(cluster stkcd)
    local b  = _b[ddd_bf_hp20]
    local se = _se[ddd_bf_hp20]
    local t  = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`t'))
    display as res "DDD_PL_20 | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | p=" %8.4f `p' " | N=" e(N)
    post `fh' ("E5b_DDD_PL_20") ("`v'") (`b') (`se') (`t') (`p') (.) (e(N))
}

* 3c: 连续事前质押率 × Post2018（12 纾困省内部 DD）
foreach v in D_it SOE_share ln_paidin_surp Lev TE {
    qui xtreg `v' p18_x_pl i.year if bailout_prov_2018 == 1 & !missing(pledge_pre18), fe vce(cluster stkcd)
    local b  = _b[p18_x_pl]
    local se = _se[p18_x_pl]
    local t  = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`t'))
    display as res "DD_BF12_PL | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | p=" %8.4f `p' " | N=" e(N)
    post `fh' ("E5b_DD_BF12_PL") ("`v'") (`b') (`se') (`t') (`p') (.) (e(N))
}

* 3d: 全样本 Post2018 × 事前质押率（>=20%）DD（第一阶段验证国资是否定向进入重质押企业！）
foreach v in D_it SOE_share ln_paidin_surp Lev TE {
    qui xtreg `v' p18_x_hp20 i.year if !missing(high_pledge_20pct), fe vce(cluster stkcd)
    local b  = _b[p18_x_hp20]
    local se = _se[p18_x_hp20]
    local t  = `b' / `se'
    local p  = 2 * ttail(e(df_r), abs(`t'))
    display as res "DD_ALL_PL20 | `v' | b=" %10.6f `b' " | SE=" %9.6f `se' " | p=" %8.4f `p' " | N=" e(N)
    post `fh' ("E5b_DD_ALL_PL20") ("`v'") (`b') (`se') (`t') (`p') (.) (e(N))
}

* ==============================================================================
* MODULE 4: 额外核查 — 国有资本首次进入对企业当年股权质押率自身的影响 (CS-DID)
* ==============================================================================
foreach v in pledge_pct_all pledge_pct_ctrl {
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
    display as res "PLEDGE_OUT | `v' | b=" %10.4f `b' " | SE=" %9.4f `se' " | p=" %8.4f `p' " | PreP=" %8.4f `pp' " | N=" `n_obs'
    post `fh' ("PLEDGE_OUTCOME") ("`v'") (`b') (`se') (`z') (`p') (`pp') (`n_obs')
}

postclose `fh'
use "$TAB\phase5_results.dta", clear
export delimited using "$TAB\phase5_results.csv", replace
erase "$TAB\phase5_results.dta"

display _newline "DONE: ALL PHASE 5 (D&A TFP, PLEDGE DDD/OUTCOME, SUB-PPI) COMPLETED."
log close
exit, clear
