"""validation/dna_test_runner.py

自动扫描 datasets/ 下全部 CSV，逐文件调 DynamicNoiseAnalyzer.analyze()
输出到 validation/results/dna_test/<class>/<file>_dna_result.csv

用法：
    python validation/dna_test_runner.py --input validation/datasets --output validation/results/dna_test
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

# 让脚本可以 import 项目根目录
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import AppConfig
from algorithms import preprocess, run_detection_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("dna_test_runner")


def load_csv(path: str, x_col: str = "x", y_col: str = "Curvel"):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    if x_col not in df.columns or y_col not in df.columns:
        raise KeyError(
            f"列名 {x_col!r} / {y_col!r} 不存在，实际: {list(df.columns)}"
        )
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    return df, x, y


def run_one(path: str, cfg: AppConfig) -> dict:
    file_name = Path(path).stem
    dataset_class = Path(path).parent.name
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    record = {
        "dataset_class": dataset_class,
        "file": file_name,
        "instrument_status": None,
        "severity_score": None,
        "noise_mean": None,
        "noise_median": None,
        "noise_max": None,
        "noise_min": None,
        "stability_score": None,
        "range_ratio": None,
        "n_warnings": 0,
        "n_artifacts": 0,
        "n_predetection_exclusions": 0,
        "warnings_json": "[]",
        "suggestions": "[]",
        "error_message": "",
        "timestamp": now,
    }

    try:
        _, x, y = load_csv(path, cfg.x_col, cfg.y_col)
        pipeline = run_detection_pipeline(x, y, cfg)
        sigma_local = pipeline.sigma_local
        peak_mask = pipeline.peak_mask
        peak_windows = pipeline.peak_windows
        anomaly = pipeline.anomaly
        noise_stats = pipeline.noise_stats

        # 保存 Noise Stats
        record.update({
            "instrument_status": anomaly.instrument_status,
            "severity_score": float(anomaly.severity_score),
            "noise_mean": float(noise_stats.mean),
            "noise_median": float(noise_stats.median),
            "noise_max": float(noise_stats.max),
            "noise_min": float(noise_stats.min),
            "stability_score": float(noise_stats.stability_score),
            "range_ratio": float(noise_stats.range_ratio),
            "n_warnings": len(anomaly.warnings),
            "n_artifacts": len(pipeline.gate.artifacts),
            "n_predetection_exclusions": len(pipeline.gate.artifacts),
            "warnings_json": json.dumps(anomaly.warnings, ensure_ascii=False),
            "suggestions": json.dumps(anomaly.suggestions, ensure_ascii=False),
        })

    except Exception as e:
        logger.exception("处理 %s 失败: %s", path, e)
        record["error_message"] = str(e)
        record["instrument_status"] = "ERROR"
        record["severity_score"] = 1.0

        # 即使是错误，也尝试填充噪声的"全局估算"
        try:
            _, x, y = load_csv(path, cfg.x_col, cfg.y_col)
            y_smooth, baseline, y_corrected = preprocess(x, y, cfg.preprocess)
            d = y_corrected.astype(float)
            diffs = d[1:] - d[:-1]
            mad = float(pd.Series(diffs).median())
            # 失败 → 这里也没法保存了，留空
        except Exception:
            pass

    return record


def run_all(input_root: str, output_root: str, cfg: AppConfig | None = None):
    cfg = cfg or AppConfig()
    input_root = Path(input_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    files = sorted(input_root.rglob("*.csv"))
    logger.info("扫描到 %d 个 CSV 文件", len(files))

    for csv_path in files:
        cls = csv_path.parent.name
        out_dir = output_root / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{csv_path.stem}_dna_result.csv"

        rec = run_one(str(csv_path), cfg)
        pd.DataFrame([rec]).to_csv(out_path, index=False, encoding="utf-8-sig")
        records.append(rec)
        logger.info("  [%s/%s] status=%s severity=%.3f warnings=%d → %s",
                     cls, rec["file"], rec["instrument_status"],
                     rec["severity_score"] or 0, rec["n_warnings"], out_path)

    # 汇总
    summary_path = output_root / "all_results.csv"
    pd.DataFrame(records).to_csv(summary_path, index=False, encoding="utf-8-sig")
    logger.info("全部结果汇总 → %s", summary_path)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="DNA 模块数据测试")
    p.add_argument("--input", default="validation/datasets",
                   help="datasets 根目录")
    p.add_argument("--output", default="validation/results/dna_test",
                   help="输出目录")
    args = p.parse_args()

    run_all(args.input, args.output)
