"""report_generator.py —— 生成校验报告

支持两种模式：
  1. 通用模式（DEFAULT）：扫描 validation/results/ 传统校验结果，生成 report.md
  2. DNA 模式 (--mode dna)：基于 dna_test/ 输出，生成 dna_report.md

产出：
  - report.md           通用校验报告
  - dna_report.md       DNA 模块验证报告（TP/FP/FN + 子功能 pass 率）
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import pandas as pd


def _status_badge(s: str) -> str:
    s = (s or "Normal").lower()
    if s == "normal":
        return "🟢 Normal"
    if s == "warning":
        return "🟡 Warning"
    if s == "critical":
        return "🔴 Critical"
    return f"⚪ {s}"


# ---------------------------------------------------------------------------
# 通用模式（旧接口兼容）
# ---------------------------------------------------------------------------
def generate_markdown(summary: pd.DataFrame,
                      overview: dict,
                      out_path: str) -> str:
    lines = [
        "# 色谱数据集噪声校验报告",
        "",
        "## 总体统计",
        f"- 文件数：{overview['n_files']}",
        f"- PASS：{overview['n_pass']} / FAIL：{overview['n_fail']}",
        f"- 通过率：{overview['pass_rate']*100:.1f}%",
        f"- 平均 severity：{overview['mean_severity']:.4f}",
        "",
        "## 明细",
        "",
        "| 文件 | 数据集 | 状态 | severity | warnings | suggestions |",
        "|------|--------|------|----------|----------|-------------|",
    ]
    for _, row in summary.iterrows():
        file = html.unescape(str(row.get("file", "")))
        cls = html.unescape(str(row.get("dataset_class", "")))
        status = _status_badge(str(row.get("instrument_status", "Normal")))
        sev = f"{row.get('severity', row.get('severity_score', 0)):.4f}"
        warns = int(row.get("n_warnings", 0))
        suggs = row.get("suggestions", [])
        if isinstance(suggs, list):
            suggs_str = " / ".join(suggs) if suggs else ""
        else:
            suggs_str = str(suggs)
        lines.append(
            f"| {file} | {cls} | {status} | {sev} | {warns} | {suggs_str} |"
        )
    content = "\n".join(lines)
    Path(out_path).write_text(content, encoding="utf-8")
    return content


# ---------------------------------------------------------------------------
# DNA 模式
# ---------------------------------------------------------------------------
SUBFEATURE_NAMES = [
    "1_NoiseProfile",
    "2_NoiseStats",
    "3_AdaptiveFilter",
    "4_PeakBoundary",
    "5_DynamicSNR",
    "6_AnomalyDetection",
]


def generate_dna_report(
    all_results_csv: str,
    evaluation_csv: str,
    subfeature_csv: str,
    out_path: str,
) -> str:
    df_all = pd.read_csv(all_results_csv, encoding="utf-8-sig")
    df_eval = pd.read_csv(evaluation_csv, encoding="utf-8-sig")
    df_sub = pd.read_csv(subfeature_csv, encoding="utf-8-sig")

    lines = [
        "# DNA 动态噪声识别模块验证报告",
        "",
        "## 1. 数据统计概览",
        "",
        f"- 总测试文件数：{len(df_all)}",
        f"- 数据集类别：{', '.join(sorted(df_all['dataset_class'].unique()))}",
        "",
        "### 1.1 各数据集文件数",
        "",
        "| 类别 | 文件数 | Mean Severity | Normal | Warning | Critical | Error |",
        "|------|--------|---------------|--------|---------|----------|-------|",
    ]

    for cls in sorted(df_all["dataset_class"].unique()):
        sub = df_all[df_all["dataset_class"] == cls]
        sev = f"{sub['severity_score'].mean():.4f}" if len(sub) > 0 else "N/A"
        n_nrm = int((sub["instrument_status"].str.lower() == "normal").sum())
        n_wrn = int((sub["instrument_status"].str.lower() == "warning").sum())
        n_crt = int((sub["instrument_status"].str.lower() == "critical").sum())
        n_err = int(sub["error_message"].fillna("").astype(str).str.len().gt(0).sum())
        lines.append(
            f"| {cls} | {len(sub)} | {sev} | {n_nrm} | {n_wrn} | {n_crt} | {n_err} |"
        )

    # 2. 分类指标
    lines += [
        "",
        "## 2. 分类指标 (TP/FP/FN)",
        "",
        "| 类别 | N | TP | TN | FP | FN | Accuracy | Precision | Recall | F1-score |",
        "|------|---|----|----|----|----|----------|-----------|--------|----------|",
    ]
    for _, row in df_eval.iterrows():
        lines.append(
            f"| {row['group']} | {row['n_files']} | {row['TP']} | {row['TN']} "
            f"| {row['FP']} | {row['FN']} | {row['Accuracy']:.4f} "
            f"| {row['Precision']:.4f} | {row['Recall']:.4f} | {row['F1-score']:.4f} |"
        )

    # 3. 子功能通过率
    lines += [
        "",
        "## 3. 6 项子功能通过率",
        "",
        "| 子功能 | PASS | TOTAL | 通过率 |",
        "|--------|------|-------|--------|",
    ]
    for sf in SUBFEATURE_NAMES:
        n_pass = int((df_sub[sf] == True).sum())
        n_total = len(df_sub)
        pct = f"{100*n_pass/n_total:.1f}%" if n_total > 0 else "N/A"
        lines.append(f"| {sf} | {n_pass} | {n_total} | {pct} |")

    # 4. 失败案例分析
    fails = df_all[
        df_all["instrument_status"].str.lower().isin(["error"]) |
        (df_all["error_message"].fillna("").astype(str).str.len() > 0)
    ]
    lines += [
        "",
        "## 4. 运行错误案例",
        f"- 错误文件数：{len(fails)}",
    ]
    if len(fails) > 0:
        lines.append("")
        lines.append("| 文件 | 数据集 | error_message |")
        lines.append("|------|--------|---------------|")
        for _, row in fails.iterrows():
            err = str(row.get("error_message", ""))[:200]
            lines.append(f"| {row.get('file')} | {row.get('dataset_class')} | {err} |")

    # 子功能失败案例
    sub_fails = df_sub[
        df_sub[SUBFEATURE_NAMES].apply(lambda col: col == False).any(axis=1)
    ]
    lines += [
        "",
        "## 5. 子功能失败案例",
        f"- 包含失败子功能的文件数：{len(sub_fails)}",
    ]
    if len(sub_fails) > 0:
        lines.append("")
        lines.append("| 文件 | 数据集 | 失败的子功能 |")
        lines.append("|------|--------|------------|")
        for _, row in sub_fails.iterrows():
            failed = [sf for sf in SUBFEATURE_NAMES if row[sf] == False]
            lines.append(
                f"| {row.get('file')} | {row.get('dataset_class')} | "
                f"{', '.join(failed)} |"
            )

    content = "\n".join(lines)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(content, encoding="utf-8")
    return content


def run_common_mode(results_root: str, out_path: str):
    root = Path(results_root)
    all_records = []
    for p in sorted(root.rglob("*_result.csv")):
        if p.name == "statistics_report.csv":
            continue
        try:
            sub = pd.read_csv(p, encoding="utf-8-sig")
            if "dataset_class" not in sub.columns:
                continue
            all_records.append(sub)
        except Exception:
            pass
    if not all_records:
        print("没有结果可汇总")
        return
    summary = pd.concat(all_records, ignore_index=True)
    overview = {
        "n_files": len(summary),
        "n_pass": int((summary.get("instrument_status", pd.Series(dtype=str))
                         .str.lower() == "normal").sum()),
        "n_fail": int((summary.get("instrument_status", pd.Series(dtype=str))
                         .str.lower() != "normal").sum()),
    }
    overview["pass_rate"] = (
        overview["n_pass"] / overview["n_files"] if overview["n_files"] > 0 else 0.0
    )
    overview["mean_severity"] = float(summary["severity_score"].mean())
    content = generate_markdown(summary, overview, out_path)
    print(f"已生成报告: {out_path}")


def run_dna_mode(results_root: str, out_path: str):
    root = Path(results_root)
    all_results = root / "all_results.csv"
    evaluation = root / "evaluation_summary.csv"
    subfeature = root / "subfeature_check.csv"
    for p in (all_results, evaluation, subfeature):
        if not p.exists():
            print(f"缺少 {p}")
            return
    content = generate_dna_report(
        str(all_results), str(evaluation), str(subfeature), out_path
    )
    print(f"已生成 DNA 验证报告: {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="生成校验报告")
    p.add_argument("--mode", choices=["common", "dna"], default="common",
                   help="common=传统校验报告 / dna=DNA 验证测试报告")
    p.add_argument("--results", default="validation/results",
                   help="校验结果目录")
    p.add_argument("--out", default="",
                   help="输出 Markdown 报告文件")
    args = p.parse_args()

    if args.mode == "dna":
        out = args.out or "validation/results/dna_test/dna_report.md"
        run_dna_mode("validation/results/dna_test", out)
    else:
        out = args.out or "validation/results/report.md"
        run_common_mode(args.results, out)
