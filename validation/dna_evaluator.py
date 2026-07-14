"""validation/dna_evaluator.py

读取 dna_test_runner 汇总的 all_results.csv，计算分类评测指标：
- benchmark / bubble / negative / interference → FP = status != Normal
- noise → TP = status in (Warning, Critical)

输出 evaluation_summary.csv

用法：
    python validation/dna_evaluator.py --input validation/results/dna_test/all_results.csv
"""
from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dna_evaluator")

# 各类别期望不被识别为"异常"（True label = Normal）
POSITIVE_CLASSES = {"noise"}
NEGATIVE_CLASSES = {"benchmark", "bubble", "negative", "interference"}


def classify(row: pd.Series) -> pd.Series:
    """给每行打标 predicted / actual"""
    cls = (row.get("dataset_class") or "").strip().lower()
    status = (row.get("instrument_status") or "").strip().lower()

    err = row.get("error_message")
    if err is None or (isinstance(err, float) and math.isnan(err)):
        err = ""
    is_error = str(err).strip() != ""

    # True label: noise → Positive, others → Negative
    actual = "positive" if cls in POSITIVE_CLASSES else "negative"

    # Prediction: status in (warning, critical) → Positive; Normal or Error → Negative
    predicted = (
        "positive" if status in ("warning", "critical") else "negative"
    )

    return pd.Series({
        "dataset_class": cls,
        "file": row.get("file"),
        "actual": actual,
        "predicted": predicted,
        "is_error": is_error,
        "severity_score": float(row.get("severity_score") or 0.0),
        "instrument_status": row.get("instrument_status"),
    })


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """按类别 + 总体 计算 TP/TN/FP/FN + Accuracy/Precision/Recall/F1"""
    out_rows: list[dict] = []

    # 整体统计
    for scope, sub in [("ALL", df)] + [
        (c, df[df["dataset_class"] == c]) for c in
        ["benchmark", "noise", "bubble", "negative", "interference"]
        if c in df["dataset_class"].dropna().unique().tolist()
    ]:
        if sub.empty:
            continue
        tp = int(((sub["actual"] == "positive") & (sub["predicted"] == "positive")).sum())
        tn = int(((sub["actual"] == "negative") & (sub["predicted"] == "negative")).sum())
        fp = int(((sub["actual"] == "negative") & (sub["predicted"] == "positive")).sum())
        fn = int(((sub["actual"] == "positive") & (sub["predicted"] == "negative")).sum())
        n = len(sub)

        # 避零
        accuracy = (tp + tn) / n if n > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )

        # 每类别平均 severity
        severity_mean = float(sub["severity_score"].mean()) if n > 0 else 0.0

        out_rows.append({
            "group": scope,
            "n_files": n,
            "actual_positives": int((sub["actual"] == "positive").sum()),
            "actual_negatives": int((sub["actual"] == "negative").sum()),
            "predicted_positives": int((sub["predicted"] == "positive").sum()),
            "predicted_negatives": int((sub["predicted"] == "negative").sum()),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "Accuracy": round(accuracy, 6),
            "Precision": round(precision, 6),
            "Recall": round(recall, 6),
            "F1-score": round(f1, 6),
            "severity_mean": round(severity_mean, 6),
        })

    return pd.DataFrame(out_rows)


def evaluate(input_csv: str, output_csv: str):
    input_path = Path(input_csv)
    if not input_path.exists():
        logger.error("输入文件不存在: %s", input_path)
        return

    df = pd.read_csv(input_path, encoding="utf-8-sig")
    logger.info("加载 %d 条结果", len(df))

    # 打标
    tagged = df.apply(classify, axis=1, result_type="expand")

    # 汇总 — 直接用 tagged 作为评测输入
    summary = compute_metrics(tagged)

    # 汇总
    summary = compute_metrics(tagged)

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_csv, index=False, encoding="utf-8-sig")
    logger.info("汇总指标 → %s", output_csv)
    print(summary.to_string(index=False))

    # 明细也写一份
    detail_path = Path(output_csv).with_stem(
        Path(output_csv).stem + "_detail"
    )
    tagged.to_csv(detail_path, index=False, encoding="utf-8-sig")
    logger.info("明细类标注 → %s", detail_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="DNA 模块评测")
    p.add_argument("--input",
                    default="validation/results/dna_test/all_results.csv")
    p.add_argument("--output",
                    default="validation/results/dna_test/evaluation_summary.csv")
    args = p.parse_args()

    evaluate(args.input, args.output)
