#!/usr/bin/env bash
# validation/run_dna_tests.sh —— Linux/macOS 一键 DNA 模块验证
#
# 流程：dna_test_runner → dna_evaluator → subfeature_checker → report_generator

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"

echo "============================================================"
echo " [1/4] DNA Test Runner"
echo "============================================================"
"$PYTHON" validation/dna_test_runner.py \
    --input validation/datasets \
    --output validation/results/dna_test

echo
echo "============================================================"
echo " [2/4] DNA Evaluator"
echo "============================================================"
"$PYTHON" validation/dna_evaluator.py \
    --input validation/results/dna_test/all_results.csv \
    --output validation/results/dna_test/evaluation_summary.csv

echo
echo "============================================================"
echo " [3/4] Subfeature Checker"
echo "============================================================"
"$PYTHON" validation/subfeature_checker.py \
    --input validation/results/dna_test/all_results.csv \
    --output validation/results/dna_test/subfeature_check.csv

echo
echo "============================================================"
echo " [4/4] Report Generator"
echo "============================================================"
"$PYTHON" validation/report_generator.py \
    --mode dna \
    --results validation/results/dna_test \
    --out validation/results/dna_test/dna_report.md

echo
echo "============================================================"
echo " 全部完成！"
echo " 报告：validation/results/dna_test/dna_report.md"
echo "============================================================"
