"""main.py —— 命令行入口（三级架构版）

流程：
    CSV → Preprocess → PeakDetector (候选峰) → PeakFeatureExtractor (特征)
         → PeakQualityFilter (质量过滤) → Excel + PNG (仅 keep=True)

用法示例：
    python main.py --input data/老师数据.csv
    python main.py --input data/老师数据.csv --no-baseline --pos-height 1.0
    python main.py --input data/老师数据.csv --f-min-height 3 --f-min-area 1.0 --f-min-prom 1.0
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import AppConfig
from algorithms import (
    PeakQualityFilter,
    plot_baseline,
    plot_peaks,
    run_detection_pipeline,
)


def load_csv(path: str, x_col: str, y_col: str):
    """读 CSV（老师文件中列名是 x, Curvel）。"""
    try:
        df = pd.read_csv(path, sep=None, engine="python")
    except Exception:
        df = pd.read_csv(path)
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]

    if x_col not in df.columns or y_col not in df.columns:
        raise KeyError(
            f"在 {path!r} 中未找到列 {x_col!r} 与 {y_col!r}，"
            f"实际列名为: {list(df.columns)}"
        )
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    return df, x, y


def save_features(features: list[dict], out_path: str, kept_only: bool) -> pd.DataFrame:
    """导出峰参数表。

    features 是 PeakQualityFilter.filter() 输出（带 keep 字段）。
    kept_only=True 表示只导出 keep=True 的峰（Excel + 绘图都只看这些）。
    """
    rows = [f for f in features if f["keep"]] if kept_only else features
    df = pd.DataFrame(rows)
    if len(df) == 0:
        df = pd.DataFrame(columns=[
            "peak_index", "x_position", "height", "prominence",
            "width", "width_left_x", "width_right_x", "area", "polarity",
            "keep", "rejection_reasons",
        ])

    df = df.rename(columns={
        "peak_index": "峰序号(索引)",
        "x_position": "峰位(x)",
        "height": "峰高",
        "prominence": "相对 prominence",
        "width": "半高宽(采样点)",
        "width_left_x": "峰左(x)",
        "width_right_x": "峰右(x)",
        "area": "面积(梯形)",
        "polarity": "极性",
        "local_noise": "局部噪声",
        "snr": "动态SNR",
        "artifact_masked": "峰前已排除区",
        "peak_start_idx": "动态起点索引",
        "peak_end_idx": "动态终点索引(不含)",
        "peak_start_x": "动态起点(x)",
        "peak_end_x": "动态终点(x)",
        "boundary_method": "边界方法",
        "boundary_snr_floor": "边界SNR阈值",
        "keep": "保留",
        "rejection_reasons": "过滤原因",
    })
    df.to_excel(out_path, index=False)
    return df


def save_artifacts(artifacts: list, out_path: str) -> pd.DataFrame:
    """导出峰前已排除波动；它们不属于仪器异常告警。"""
    rows = [event.to_dict() for event in artifacts]
    columns = [
        "start_idx", "end_idx", "apex_idx", "x_start", "x_end", "x_apex",
        "artifact_type", "polarity", "amplitude", "local_noise", "snr",
        "snr_threshold",
        "width_pts", "confidence", "reason",
    ]
    df = pd.DataFrame(rows, columns=columns).rename(columns={
        "start_idx": "起点索引",
        "end_idx": "终点索引(不含)",
        "apex_idx": "波动顶点索引",
        "x_start": "起点(x)",
        "x_end": "终点(x)",
        "x_apex": "波动顶点(x)",
        "artifact_type": "事件类型",
        "polarity": "极性",
        "amplitude": "残差幅度",
        "local_noise": "局部噪声",
        "snr": "残差SNR",
        "snr_threshold": "判定SNR阈值k(x)",
        "width_pts": "半高宽(采样点)",
        "confidence": "置信度",
        "reason": "判定原因",
    })
    df.to_excel(out_path, index=False)
    return df


def save_noise_model(x: np.ndarray, result, out_path: str) -> pd.DataFrame:
    """导出 DNA 的主要输出；仪器诊断不混入该模型表。"""
    model = result.noise_model
    df = pd.DataFrame({
        "x": x,
        "local_noise_sigma": model.sigma_local,
        "dynamic_snr_threshold_k": model.snr_threshold,
        "positive_detection_threshold": model.detection_threshold,
        "negative_detection_threshold": -model.detection_threshold,
        "boundary_amplitude_threshold": model.boundary_threshold,
        "adaptive_filter_window": model.filter_window,
        "protected_peak": result.gate.protected_peak_mask,
        "predetection_excluded_waveform": result.gate.artifact_mask,
    })
    df.to_excel(out_path, index=False)
    return df


def save_diagnostics(result, out_path: str) -> pd.DataFrame:
    """单独导出辅助仪器诊断，不与 DNA 动态模型或峰前已排除波动混合。"""
    report = result.anomaly
    stats = result.noise_stats
    df = pd.DataFrame([{
        "instrument_status": report.instrument_status,
        "severity_score": report.severity_score,
        "warning_count": len(report.warnings),
        "warnings": " | ".join(report.warnings),
        "suggestions": " | ".join(report.suggestions),
        "spike_points": int(report.spike_mask.sum()),
        "ripple_points": int(report.hump_mask.sum()),
        "drift_points": int(report.drift_mask.sum()),
        "noise_mean": stats.mean,
        "noise_median": stats.median,
        "noise_max": stats.max,
        "noise_min": stats.min,
        "noise_stability": stats.stability_score,
        "noise_range_ratio": stats.range_ratio,
    }])
    df.to_excel(out_path, index=False)
    return df


def run(cfg: AppConfig, input_path: str, tag: str = ""):
    """峰前噪声门控 → 正式峰检测 → 峰后质量复核的统一主流程。"""
    tag = tag or os.path.splitext(os.path.basename(input_path))[0]
    out_dir = cfg.output_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/6] 读取数据: {input_path}")
    _, x, y = load_csv(input_path, cfg.x_col, cfg.y_col)
    print(f"       采样点数 = {len(x):,}   x∈[{x.min():.4f}, {x.max():.4f}]"
          f"   y∈[{y.min():.4f}, {y.max():.4f}]")

    print("[2/6] 峰前动态噪声门控 + 预处理 + 局部噪声估计")
    result = run_detection_pipeline(x, y, cfg)
    sigma_local = result.sigma_local
    anomaly = result.anomaly
    noise_stats = result.noise_stats
    y_smooth = result.y_smooth
    baseline = result.baseline
    y_detection = result.y_detection
    det = result.detection
    features = result.features
    print(f"       峰前已排除波动: {len(result.gate.artifacts)} 个事件 / "
          f"{int(result.gate.artifact_mask.sum())} 个采样点（非仪器告警）")
    print(f"       σ_local: median={float(np.median(sigma_local)):.4g}  "
          f"min={float(np.min(sigma_local)):.4g}  max={float(np.max(sigma_local)):.4g}")
    print(f"       Noise Stats: mean={noise_stats.mean:.4g}  "
          f"stability={noise_stats.stability_score:.3f}  "
          f"range_ratio={noise_stats.range_ratio:.1f}×")
    if cfg.dna.enable and cfg.dna.adaptive_filter_enable:
        print("       已使用自适应滤波后的净化信号进行正式峰检测")
    if anomaly.warnings:
        for warning in anomaly.warnings:
            print(f"       - {warning}")

    # ---- Step 3: 已经过峰前门控的正式候选峰 ----
    n_pos, n_neg = len(det["positive"]["peaks"]), len(det["negative"]["peaks"])
    print(f"[3/6] 正式候选峰检测：共 {n_pos + n_neg}（正 {n_pos}，负 {n_neg}）")
    print(f"[4/6] 特征计算：{len(features)} 个候选峰，已写入峰顶局部噪声/SNR")

    # ---- Step 5: 峰后质量复核 ----
    qf = PeakQualityFilter(cfg.filter, noise_sigma=result.noise)
    features = qf.filter(features)                      # 打标 keep=True/False
    n_keep = sum(1 for f in features if f["keep"])
    n_reject = len(features) - n_keep
    print(f"[5/6] 峰后质量复核：保留 {n_keep} / 共 {len(features)}（过滤 {n_reject}）")
    if n_reject:
        print(f"       过滤原因分布（前 5）:")
        from collections import Counter
        reasons = Counter()
        for f in features:
            if not f["keep"]:
                for r in f["rejection_reasons"]:
                    reasons[r] += 1
        for r, n in reasons.most_common(5):
            print(f"         - {r}: {n}")

    # ---- Step 6: 输出（峰表 + 峰前已排除波动表 + 动态模型 + PNG）----
    baseline_png = os.path.join(out_dir, f"baseline_{tag}.png")
    result_png = os.path.join(out_dir, f"result_{tag}.png")
    peaks_xlsx_all = os.path.join(out_dir, f"peaks_{tag}_all.xlsx")
    peaks_xlsx_kept = os.path.join(out_dir, f"peaks_{tag}.xlsx")
    artifacts_xlsx = os.path.join(out_dir, f"noise_artifacts_{tag}.xlsx")
    noise_model_xlsx = os.path.join(out_dir, f"noise_model_{tag}.xlsx")
    diagnostics_xlsx = os.path.join(out_dir, f"noise_diagnostics_{tag}.xlsx")

    kept_features = [f for f in features if f["keep"]]
    plot_baseline(x, y, y_smooth, baseline, y_detection, baseline_png, cfg)
    plot_peaks(x, y_detection, kept_features, result_png, cfg,
               title=f"峰检测 · {tag} （保留 {n_keep}/{len(features)}）",
               artifact_events=result.gate.artifacts)
    save_features(features, peaks_xlsx_all, kept_only=False)   # 全部候选
    save_features(features, peaks_xlsx_kept, kept_only=True)  # 仅保留
    save_artifacts(result.gate.artifacts, artifacts_xlsx)
    save_noise_model(x, result, noise_model_xlsx)
    save_diagnostics(result, diagnostics_xlsx)

    print("[6/6] 输出完成")
    print(f"      基线图       : {baseline_png}")
    print(f"      峰标注图     : {result_png}")
    print(f"      全部候选 Excel: {peaks_xlsx_all}")
    print(f"      保留峰 Excel  : {peaks_xlsx_kept}")
    print(f"      峰前已排除波动: {artifacts_xlsx}")
    print(f"      动态噪声模型  : {noise_model_xlsx}")
    print(f"      仪器辅助诊断  : {diagnostics_xlsx}")
    return features


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="色谱峰检测（峰前动态噪声门控 → 正式峰检测 → 质量复核）"
    )
    p.add_argument("--input", required=True, help="CSV 文件路径")
    p.add_argument("--output-dir", default="output", help="输出目录")
    p.add_argument("--x-col", default="x")
    p.add_argument("--y-col", default="Curvel")

    # 预处理
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--als-lam", type=float, default=1e6)
    p.add_argument("--als-p", type=float, default=0.01)
    p.add_argument("--smooth-method", default="savgol",
                   choices=["savgol", "gaussian", "moving_avg"])
    p.add_argument("--smooth-window", type=int, default=15)

    # 正峰候选检测（宽松阈值，让更多候选峰先漏进来）
    p.add_argument("--pos-height", type=float, default=0.5)
    p.add_argument("--pos-prom", type=float, default=0.3)
    p.add_argument("--pos-dist", type=int, default=20)
    p.add_argument("--pos-width", type=int, default=3)

    # 负峰
    p.add_argument("--no-negative", action="store_true",
                   help="关闭负峰检测（只识别正峰）")
    p.add_argument("--neg-height", type=float, default=0.5)
    p.add_argument("--neg-prom", type=float, default=0.3)
    p.add_argument("--neg-dist", type=int, default=20)
    p.add_argument("--neg-width", type=int, default=3)

    # 峰质量过滤（第三级：收紧参数踢除假峰）
    f = p.add_argument_group("峰质量过滤")
    f.add_argument("--f-min-height", type=float, default=1.0,
                   help="最小峰高（默认绝对阈值 1.0 mAU；加 --f-height-relative 则视为 ×噪声 σ）")
    f.add_argument("--f-height-relative", action="store_true", default=False,
                   help="峰高阈值以噪声 σ 的倍数表示（默认关闭，用绝对阈值）")
    f.add_argument("--f-min-prom", type=float, default=0.05,
                   help="最小 prominence（默认 0.05）")
    f.add_argument("--f-min-area", type=float, default=0.05,
                   help="最小面积（默认 0.05）")
    f.add_argument("--f-min-width", type=float, default=0.015,
                   help="最小半高宽（采样点，默认 0.015）")
    f.add_argument("--f-max-width", type=float, default=500.0,
                   help="最大半高宽（0 表示不限制）")
    f.add_argument("--f-min-snr", type=float, default=3.0,
                   help="峰后质量复核的最小动态 SNR（默认 3）")

    # 动态噪声分析（DNA）
    d = p.add_argument_group("动态噪声分析 (DNA)")
    d.add_argument("--dna-disable", action="store_true", default=False,
                   help="关闭 DNA 模块（退化为全局固定噪声）")
    d.add_argument("--dna-window", type=int, default=60,
                   help="局部噪声估计窗口（采样点，默认 60）")
    d.add_argument("--dna-step", type=int, default=30, help="滑动步长（默认 30）")
    d.add_argument("--dna-no-prefilter", action="store_true", default=False,
                   help="关闭正式峰检测前的脉冲候选门控/标记")
    d.add_argument("--dna-artifact-sigma", type=float, default=8.0,
                   help="脉冲残差相对局部噪声阈值（默认 8σ）")
    d.add_argument("--dna-artifact-max-width", type=float, default=2.5,
                   help="自动清理脉冲候选的最大半高宽，采样点（默认 2.5）")
    d.add_argument("--dna-predetect-snr", type=float, default=3.0,
                   help="自适应 SNR 阈值的基准 k0（默认 3，实际使用 k(x)）")
    d.add_argument("--dna-no-adaptive-filter", action="store_true", default=False,
                   help="关闭自适应滤波（保留原始预处理信号）")
    d.add_argument("--dna-no-anomaly", action="store_true", default=False,
                   help="关闭异常检测（略提速，无告警输出）")

    return p.parse_args()


def apply_args(args: argparse.Namespace, cfg: AppConfig):
    cfg.output_dir = args.output_dir
    cfg.x_col = args.x_col
    cfg.y_col = args.y_col

    cfg.preprocess.baseline_enabled = not args.no_baseline
    cfg.preprocess.als_lambda = args.als_lam
    cfg.preprocess.als_p = args.als_p
    cfg.preprocess.smooth_method = args.smooth_method
    cfg.preprocess.smooth_window = args.smooth_window

    cfg.peak.enable_negative = not args.no_negative
    cfg.peak.positive_height = args.pos_height
    cfg.peak.positive_prominence = args.pos_prom
    cfg.peak.positive_distance = args.pos_dist
    cfg.peak.positive_width = args.pos_width

    cfg.peak.negative_height = args.neg_height
    cfg.peak.negative_prominence = args.neg_prom
    cfg.peak.negative_distance = args.neg_dist
    cfg.peak.negative_width = args.neg_width

    # 过滤配置
    cfg.filter.use_min_height = True
    cfg.filter.min_peak_height = args.f_min_height
    cfg.filter.height_is_relative = args.f_height_relative
    cfg.filter.use_min_prominence = True
    cfg.filter.min_prominence = args.f_min_prom
    cfg.filter.use_min_area = True
    cfg.filter.min_area = args.f_min_area
    cfg.filter.use_min_width = True
    cfg.filter.min_width = args.f_min_width
    cfg.filter.use_max_width = args.f_max_width > 0
    cfg.filter.max_width = args.f_max_width
    cfg.filter.use_min_snr = True
    cfg.filter.min_snr = args.f_min_snr

    # DNA 配置
    cfg.dna.enable = not args.dna_disable
    cfg.dna.window = args.dna_window
    cfg.dna.step = args.dna_step
    cfg.dna.prefilter_enable = not args.dna_no_prefilter
    cfg.dna.artifact_sigma = args.dna_artifact_sigma
    cfg.dna.artifact_max_width = args.dna_artifact_max_width
    cfg.dna.predetection_snr = args.dna_predetect_snr
    cfg.dna.adaptive_filter_enable = not args.dna_no_adaptive_filter
    cfg.dna.anomaly_enable = not args.dna_no_anomaly


def main():
    args = parse_args()
    cfg = AppConfig()
    apply_args(args, cfg)
    run(cfg, args.input)


if __name__ == "__main__":
    main()
