"""validator.py —— 色谱峰数据集噪声校验单文件入口

输入：datasets/ 子目录（benchmark / noise / bubble / negative /干扰）
流程：
    1. 加载 CSV
    2. 预处理（平滑 + ALS 基线）
    3. Dynamic Noise 模块分析
    4. 根据 instrument_status / severity_score 做 PASS / FAIL 判定
    5. PASS → results/   FAIL → results/fail/
"""
from __future__ import annotations

import os
import sys
import glob
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

# 让该脚本可以访问到项目根目录（main.py / config.py）
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import AppConfig
from algorithms import run_detection_pipeline

logger = logging.getLogger("validator")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")


def load_csv(path: str, x_col: str = "x", y_col: str = "Curvel"):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    return df, x, y


def run_one(path: str, cfg: AppConfig) -> dict:
    tag = Path(path).stem
    logger.info("处理文件: %s", tag)
    try:
        _, x, y = load_csv(path, cfg.x_col, cfg.y_col)
        pipeline = run_detection_pipeline(x, y, cfg)
        sigma_local = pipeline.sigma_local
        anomaly = pipeline.anomaly
        stats = pipeline.noise_stats

        result = {
            "file": tag,
            "instrument_status": anomaly.instrument_status,
            "severity_score": float(anomaly.severity_score),
            "n_warnings": len(anomaly.warnings),
            "warnings": anomaly.warnings,
            "suggestions": anomaly.suggestions,
            "noise_mean": float(stats.mean),
            "noise_median": float(stats.median),
            "noise_max": float(stats.max),
            "noise_min": float(stats.min),
            "stability_score": float(stats.stability_score),
            "n_artifacts": len(pipeline.gate.artifacts),
            "n_predetection_exclusions": len(pipeline.gate.artifacts),
            "pass": anomaly.instrument_status != "Critical",
        }
        return result
    except Exception as e:
        logger.exception("处理 %s 失败: %s", tag, e)
        return {
            "file": tag,
            "instrument_status": "ERROR",
            "severity_score": 1.0,
            "n_warnings": 0,
            "warnings": [str(e)],
            "suggestions": [],
            "noise_mean": 0.0,
            "noise_median": 0.0,
            "noise_max": 0.0,
            "noise_min": 0.0,
            "stability_score": 0.0,
            "n_artifacts": 0,
            "n_predetection_exclusions": 0,
            "pass": False,
        }


def run_all(root: str, cfg: Optional[AppConfig] = None) -> list[dict]:
    cfg = cfg or AppConfig()
    datasets_root = Path(root)
    results: list[dict] = []
    for csv_path in sorted(datasets_root.rglob("*.csv")):
        result = run_one(str(csv_path), cfg)
        results.append(result)
    return results


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="数据集噪声校验工具")
    p.add_argument("--datasets", default="validation/datasets",
                   help="datasets 目录根路径")
    p.add_argument("--out", default="validation/results",
                   help="结果输出目录")
    args = p.parse_args()

    cfg = AppConfig()
    results = run_all(args.datasets, cfg)

    # 分 PASS / FAIL 写出（文件名加 _pass / _fail 后缀避免覆盖）
    out_pass = Path(args.out) / "pass"
    out_fail = Path(args.out) / "fail"
    out_pass.mkdir(parents=True, exist_ok=True)
    out_fail.mkdir(parents=True, exist_ok=True)

    pass_cnt = 0
    fail_cnt = 0
    for r in results:
        suffix = "_pass" if r["pass"] else "_fail"
        out_dir = out_pass if r["pass"] else out_fail
        out_path = out_dir / f"{r['file']}{suffix}_result.csv"
        pd.DataFrame([r]).to_csv(out_path, index=False, encoding="utf-8-sig")
        if r["pass"]:
            pass_cnt += 1
        else:
            fail_cnt += 1

    print(f"\n校验完成: PASS={pass_cnt} / FAIL={fail_cnt}")
    print(f"结果已输出到 {args.out}")
