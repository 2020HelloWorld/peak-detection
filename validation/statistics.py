"""statistics.py —— 多数据集校验后的统计汇总

功能：
  - 把 results/ 下所有结果 CSV 汇总成一张大表
  - 计算每个数据集的 PASS / FAIL 计数
  - 计算所有数据集的加权平均 severity_score
  - 输出到 statistics_report.csv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger("statistics")


def summarize(results_root: str) -> pd.DataFrame:
    """汇总 results/ 下全部文件"""
    root = Path(results_root)
    all_records = []
    for p in sorted(root.rglob("*_result.csv")):
        try:
            df = pd.read_csv(p, encoding="utf-8-sig")
            all_records.append(df)
        except Exception as e:
            logger.warning("跳过 %s: %s", p.name, e)
    if not all_records:
        return pd.DataFrame()
    return pd.concat(all_records, ignore_index=True)


def make_overview(summary: pd.DataFrame) -> dict:
    if summary.empty:
        return {}
    n = len(summary)
    n_pass = int((summary["pass"] == True).sum())
    n_fail = int((summary["pass"] == False).sum())
    mean_severity = float(summary["severity_score"].mean())
    max_severity = float(summary["severity_score"].max())
    min_severity = float(summary["severity_score"].min())
    return {
        "n_files": n,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "pass_rate": n_pass / n if n > 0 else 0.0,
        "mean_severity": mean_severity,
        "max_severity": max_severity,
        "min_severity": min_severity,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="校验统计")
    p.add_argument("--results", default="validation/results")
    p.add_argument("--out", default="validation/results/statistics_report.csv")
    args = p.parse_args()

    summary = summarize(args.results)
    if summary.empty:
        print("没有校验结果。")
        exit(1)

    overview = make_overview(summary)
    summary.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"已汇总 {len(summary)} 条结果 → {args.out}")
    print(f"总体通过率: {overview['pass_rate']*100:.1f}%")
    print(f"平均 severity: {overview['mean_severity']:.4f}")
