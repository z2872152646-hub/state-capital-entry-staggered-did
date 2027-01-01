* ==============================================================================
* 00_一键运行全部Stata脚本_master.do
* 论文：《国有资本首次进入如何影响民营企业？——来自资本扩充、经营规模与技术效率的证据》
* 作者：庄嘉锋，暨南大学国际商学院金融工程系
* 说明：一键按顺序运行论文全部 Stata 实证代码（正文表1至表9、扩展资料表A1至表A13）
*
* 【使用方法】
*   方式 1（推荐）：直接把下面第 17 行改为本文件夹（02_核心论文项目）在您电脑上的路径，点击运行。
*   方式 2（免修改）：在 Stata 中先 cd 到 02_核心论文项目 或 02_Stata代码_do 目录，直接运行即可自动识别。
* ==============================================================================
clear all
set more off
set varabbrev off
set matsize 11000

* --- 如自动路径识别失败，请取消下行注释并修改为 02_核心论文项目 的绝对路径 ---
* global ROOT "D:\您的路径\02_核心论文项目"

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
            display as error "请在第 17 行设置 global ROOT 为 02_核心论文项目 的完整路径！"
            exit 601
        }
    }
}

* 定义标准相对子目录
global DATA    "$ROOT\01_分析面板数据_dta"
global DO_DIR  "$ROOT\02_Stata代码_do"
global OUT_LOG "$ROOT\04_实证结果与图表_output\logs"
global OUT_CSV "$ROOT\04_实证结果与图表_output\tables_csv"

* 优先加载本复现包内置的 csdid 2.0.3 与 drdid 命令包（无需联网额外安装）
adopath ++ "$DO_DIR\ado_csdid_v2"

display _newline "=================================================================="
display "复现包根目录 (ROOT): $ROOT"
display "分析数据目录 (DATA): $DATA"
display "日志输出目录 (LOG) : $OUT_LOG"
display "结果表格目录 (CSV) : $OUT_CSV"
display "=================================================================="

* 1. 描述统计（表4-2）、TWFE与CS-DID基准（表5-1）、表5-2原始量纲DEA、表A1/A5/A6C
do "$DO_DIR\01_描述统计_TWFE基准与附表A1_A3_A5.do"

* 2. 核心实证主程序（任务1-8：投入产出闭合、增速辨析、资产负债表拆解、第一阶段与对称无流失、
*    货币平移与对数行业前沿、HonestDiD矩阵导出、规范TFP、503/62拆解、行业×年份控制、异质性）
do "$DO_DIR\02_核心实证主程序_audit_phase1_fix.do"

* 3. 补充稳健性与窗口核验（表5-6实收资本/总资产行业×年份与Sun-Abraham、表5-7A分期、表A2共同窗口）
do "$DO_DIR\03_补充稳健性与治理检验_phase2_patch.do"

* 4. 评审升级补算（E1 433家榜单清洗全表、E2 持续在位与进入深度检验、E3/E7 矩阵导出、E8 纯固定资产DEA）
do "$DO_DIR\04_评审意见补算_E1_E2_E3_E7_E8.do"

* 5. 公开数据补算（E4 国家统计局 PPI/CPI 分部门平减、E5 同省同行业 LOO 工具变量诊断与 12 省纾困 DDD，表 A11）
do "$DO_DIR\05_公开数据补算_E4价格平减_E5工具变量与纾困DDD.do"

* 6. 季度进入时点与暴露剂量检验（E6 上半年 H1 vs. 下半年 H2 进入当年 e=0 响应与总体 ATT，表 A12）
do "$DO_DIR\06_公开数据补算_E6季度进入时点暴露剂量检验.do"

* 7. 新增数据补算（问题 8 扣除折旧摊销 TFP、E4 8 大分类子指数 PPI 平减、E5b 12 省纾困×股权质押率，表 A13）
do "$DO_DIR\07_新增下载数据补算_折旧摊销TFP_质押率DDD_细分PPI.do"

display _newline "=================================================================="
display "全部 Stata 实证脚本运行完成！日志已保存至: $OUT_LOG"
display "=================================================================="
