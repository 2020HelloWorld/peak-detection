"""validation/subfeature_checker.py

读取 dna_test_runner 的 all_results.csv，验证 DNA 6 项子功能：

1 Noise Profile: noise_mean/median/max/min 非空，max > min
2 Noise Stats: stability_score ∈ [0, 1]，range_ratio ≥ 1.0
3 Adaptive Filter: status != ERROR（含运行成功就视为 PASS；数值稳定性单独加噪声数据的波形差异）
4 Peak Boundary: instrument_status != ERROR（基于 noise/anomaly 多路径联合给的 status）
5 Dynamic SNR: severity_score 非空且有限
6 Anomaly Detection: n_warnings 字段存在，且不是异常字符串崩溃

输出 subfeature_check.csv (per-file × per-subfeature PASS/FAIL)

用法：
    python validation/subfeature_checker.py --input validation/results/dna_test/all_results.csv
"""
from __future__ import annotations

import argparse
import math
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("subfeature_checker")

SUBFEATURES = [
    "1_NoiseProfile",
    "2_NoiseStats",
    "3_AdaptiveFilter",
    "4_PeakBoundary",
    "5_DynamicSNR",
    "6_AnomalyDetection",
]


def check_row(row: pd.Series) -> dict:
    status = (row.get("instrument_status") or "").strip()
    err = row.get("error_message")
    if err is None or (isinstance(err, float) and math.isnan(err)):
        err = ""
    is_error = str(err).strip() != ""
    sev = row.get("severity_score")

    n_mean = row.get("noise_mean")
    n_median = row.get("noise_median")
    n_max = row.get("noise_max")
    n_min = row.get("noise_min")
    stab = row.get("stability_score")
    rr = row.get("range_ratio")
    n_warn = row.get("n_warnings")

    # ① Noise Profile
    checks = {}
    checks["1_NoiseProfile"] = (
        not is_error
        and _isnum(n_mean) and _isnum(n_median)
        and _isnum(n_max) and _isnum(n_min)
        and float(n_max) > float(n_min)
    )

    # ② Noise Stats
    checks["2_NoiseStats"] = (
        not is_error
        and _isnum(stab) and 0.0 <= float(stab) <= 1.0
        and _isnum(rr) and float(rr) >= 1.0
    )

    # ③ Adaptive Filter — 基于 status/error 判定
    checks["3_AdaptiveFilter"] = not is_error

    # ④ Peak Boundary — DNA 流程整体通过这一列，也代表边界判定无错误
    checks["4_PeakBoundary"] = not is_error and status != "ERROR"

    # ⑤ Dynamic SNR — severity_score 非空且有限
    checks["5_DynamicSNR"] = (
        not is_error and _isnum(sev) and math.isfinite(float(sev))
    )

    # ⑥ Anomaly Detection — n_warnings 字段有效值整数
    checks["6_AnomalyDetection"] = (
        not is_error
        and _isnum(n_warn) and int(n_warn) >= 0
    )

    return checks


def _isnum(v) -> bool:
    if v is None:
        return False
    try:
        math.isnan(float(v))
    except (TypeError, ValueError):
        return False
    try:
        f = float(v)
        return math.isfinite(f)
    except Exception:
        return False


def check(input_csv: str, output_csv: str):
    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    logger.info("加载 %d 条结果", len(df))

    rows: list[dict] = []
    for _, r in df.iterrows():
        base = {
            "dataset_class": r.get("dataset_class"),
            "file": r.get("file"),
            "instrument_status": r.get("instrument_status"),
        }
        checks = check_row(r)
        row = {**base, **checks}
        rows.append(row)

    out_df = pd.DataFrame(rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    logger.info("子功能检查结果 → %s", output_csv)

    # 汇总通过率
    total = len(out_df)
    if total > 0:
        print(f"\n总计 {total} 条记录：")
        for sf in SUBFEATURES:
            n_pass = int((out_df[sf] == True).sum())
            print(f"  {sf}: {n_pass}/{total} PASS ({100*n_pass/total:.1f}%)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="DNA 子功能验证")
    p.add_argument("--input",
                    default="validation/results/dna_test/all_results.csv")
    p.add_argument("--output",
                    default="validation/results/dna_test/subfeature_check.csv")
    args = p.parse_args()

    check(args.input, args.output)
