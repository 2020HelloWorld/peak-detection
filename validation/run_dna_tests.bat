@echo off
REM validation/run_dna_tests.bat —— Windows 一键 DNA 模块验证
REM 流程：dna_test_runner → dna_evaluator → subfeature_checker → report_generator

setlocal
cd /d "%~dp0.."

echo ============================================================
echo  [1/4] DNA Test Runner — 扫描 datasets 并逐文件分析
echo ============================================================
.venv\Scripts\python.exe validation\dna_test_runner.py ^
    --input validation\datasets --output validation\results\dna_test
if errorlevel 1 goto :err

echo.
echo ============================================================
echo  [2/4] DNA Evaluator — 计算 TP/FP/FN 指标
echo ============================================================
.venv\Scripts\python.exe validation\dna_evaluator.py ^
    --input validation\results\dna_test\all_results.csv ^
    --output validation\results\dna_test\evaluation_summary.csv
if errorlevel 1 goto :err

echo.
echo ============================================================
echo  [3/4] Subfeature Checker — 6 项子功能验证
echo ============================================================
.venv\Scripts\python.exe validation\subfeature_checker.py ^
    --input validation\results\dna_test\all_results.csv ^
    --output validation\results\dna_test\subfeature_check.csv
if errorlevel 1 goto :err

echo.
echo ============================================================
echo  [4/4] Report Generator — 生成 DNA 验证报告
echo ============================================================
.venv\Scripts\python.exe validation\report_generator.py ^
    --mode dna --results validation\results\dna_test ^
    --out validation\results\dna_test\dna_report.md
if errorlevel 1 goto :err

echo.
echo ============================================================
echo  全部完成！
echo  报告：validation\results\dna_test\dna_report.md
echo ============================================================
goto :eof

:err
echo.
echo [ERROR] 某一步骤失败，请检查上方日志。
exit /b 1
