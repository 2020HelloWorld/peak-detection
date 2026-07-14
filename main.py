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

from config import AppConfig, PreprocessConfig, PeakDetectConfig, FilterConfig, DynamicNoiseConfig
from algorithms import (
    preprocess,
    detect_all_peaks,
    compute_peak_features,
    assign_polarity,
    PeakQualityFilter,
    DynamicNoiseAnalyzer,
    plot_baseline,
    plot_peaks,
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
        "keep": "保留",
        "rejection_reasons": "过滤原因",
    })
    df.to_excel(out_path, index=False)
    return df


def run(cfg: AppConfig, input_path: str, tag: str = ""):
    """三级架构主流程。
    Step 1: 预处理（平滑 + ALS 基线校正）
    Step 2: 候选峰检测（find_peaks，宽松阈值）
    Step 3: 峰特征计算（峰高/面积/半高宽/prominence）
    Step 4: 峰质量过滤（打标 keep）
    Step 5: 输出 Excel（全部候选峰 + keep 列） + 绘图（仅 keep=True）
    """
    tag = tag or os.path.splitext(os.path.basename(input_path))[0]
    out_dir = cfg.output_dir
    os.makedirs(out_dir, exist_ok=True)

    # ---- Step 1: 读数据 + 预处理 ----
    print(f"[1/5] 读取数据: {input_path}")
    _, x, y = load_csv(input_path, cfg.x_col, cfg.y_col)
    print(f"       采样点数 = {len(x):,}   x∈[{x.min():.4f}, {x.max():.4f}]"
          f"   y∈[{y.min():.4f}, {y.max():.4f}]")

    print("[2/5] 预处理（平滑 + 基线）")
    y_smooth, baseline, y_corrected = preprocess(x, y, cfg.preprocess)

    # ---- Step 2.5: 动态噪声分析（DNA）----
    dna = DynamicNoiseAnalyzer(cfg.dna)
    # 第一次：仅获取 Noise Profile (sigma_local) 和统计；Step 3.5 会重跑以注入 PeakWindow
    sigma_local, _, anomaly, noise_stats = dna.analyze(x, y_corrected)
    print(f"[2.5] σ_local: median={float(np.median(sigma_local)):.4g}  "
          f"min={float(np.min(sigma_local)):.4g}  max={float(np.max(sigma_local)):.4g}")
    print(f"       Noise Stats: mean={noise_stats.mean:.4g}  "
          f"fluctuation={noise_stats.fluctuation_rate:.3f}  "
          f"stability={noise_stats.stability_score:.3f}  "
          f"range_ratio={noise_stats.range_ratio:.1f}×")

    # DNA ③ 自适应滤波 —— 替换 y_corrected 给后续候选峰检测用
    if cfg.dna.adaptive_filter_enable:
        y_corrected = dna._adaptive_filter(y_corrected, sigma_local)
        print("       ✓ 已应用自适应滤波（按 σ(x) 动态调节 savgol 窗口）")

    if anomaly.warnings:
        print("       ⚠ 异常告警:")
        for w in anomaly.warnings:
            print(f"         - {w}")
        print(f"       仪器状态: {anomaly.instrument_status}  "
              f"(severity={anomaly.severity_score:.3f})")
        if anomaly.suggestions:
            print(f"       建议检查: {' / '.join(anomaly.suggestions)}")

    # ---- Step 3: 候选峰（宽松阈值的 find_peaks）----
    noise = float(np.median(sigma_local))   # 用局部噪声的中位作为兼容性 σ
    det = detect_all_peaks(x, y_corrected, cfg.peak, noise=noise)
    n_pos, n_neg = len(det["positive"]["peaks"]), len(det["negative"]["peaks"])
    print(f"[3/5] 候选峰检测（宽松）：共 {n_pos + n_neg}（正 {n_pos}，负 {n_neg}）")

    # ---- Step 3.5: DNA 重跑，传入候选峰以生成 PeakWindow（⑤ SNR Tracking）+ 异常检测（⑥）----
    peak_windows = None
    if cfg.dna.enable:
        all_peaks = np.concatenate([det["positive"]["peaks"], det["negative"]["peaks"]])
        sigma_local, peak_windows, anomaly, noise_stats = dna.analyze(
            x, y_corrected, peak_indices=all_peaks
        )
        print(f"       ✓ DNA PeakWindow: {len(peak_windows)} 个峰的 Height/LocalNoise/SNR")
        if anomaly.warnings:
            print("       ⚠ 异常告警:")
            for w in anomaly.warnings:
                print(f"         - {w}")
            print(f"       仪器状态: {anomaly.instrument_status}  "
                  f"(severity={anomaly.severity_score:.3f})")
            if anomaly.suggestions:
                print(f"       建议检查: {' / '.join(anomaly.suggestions)}")

    # ---- Step 4: 特征计算 ----
    features: list[dict] = []
    if n_pos:
        fp = compute_peak_features(
            x, y_corrected, det["positive"]["peaks"],
            det["positive"]["properties"],
            rel_height=cfg.peak.positive_rel_height,
        )
        assign_polarity(fp, [False] * len(fp))
        features.extend(fp)
    if cfg.peak.enable_negative and n_neg:
        y_inv = -y_corrected
        fn = compute_peak_features(
            x, y_inv, det["negative"]["peaks"],
            det["negative"]["properties"],
            rel_height=cfg.peak.negative_rel_height,
        )
        for f in fn:
            f["height"] = -f["height"]
            f["area"] = -f["area"]
        assign_polarity(fn, [True] * len(fn))
        features.extend(fn)
    features = sorted(features, key=lambda f: f["x_position"])
    print(f"       特征计算完成：{len(features)} 个候选峰")

    # DNA ⑤ 把 PeakWindow 的 local_noise / snr 合并到 features
    if cfg.dna.enable and peak_windows:
        features = PeakQualityFilter.enrich_with_peak_windows(
            features, peak_windows
        )
        print(f"       ✓ 已为 {len(features)} 个候选峰补入 DNA 动态 SNR / 局部噪声")

    # ---- Step 4: 质量过滤（打标 keep，不删除数据）----
    qf = PeakQualityFilter(cfg.filter, noise_sigma=noise)
    features = qf.filter(features)                      # 打标 keep=True/False
    n_keep = sum(1 for f in features if f["keep"])
    n_reject = len(features) - n_keep
    print(f"[5/5] 峰质量过滤：保留 {n_keep} / 共 {len(features)}（过滤 {n_reject}）")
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

    # ---- Step 5: 输出（Excel + PNG）----
    baseline_png = os.path.join(out_dir, f"baseline_{tag}.png")
    result_png = os.path.join(out_dir, f"result_{tag}.png")
    peaks_xlsx_all = os.path.join(out_dir, f"peaks_{tag}_all.xlsx")
    peaks_xlsx_kept = os.path.join(out_dir, f"peaks_{tag}.xlsx")

    kept_features = [f for f in features if f["keep"]]
    plot_baseline(x, y, y_smooth, baseline, y_corrected, baseline_png, cfg)
    plot_peaks(x, y_corrected, kept_features, result_png, cfg,
               title=f"峰检测 · {tag} （保留 {n_keep}/{len(features)}）")
    save_features(features, peaks_xlsx_all, kept_only=False)   # 全部候选
    save_features(features, peaks_xlsx_kept, kept_only=True)  # 仅保留

    print(f"      基线图       : {baseline_png}")
    print(f"      峰标注图     : {result_png}")
    print(f"      全部候选 Excel: {peaks_xlsx_all}")
    print(f"      保留峰 Excel  : {peaks_xlsx_kept}")
    return features


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="色谱峰检测（三级架构：候选检测 → 特征计算 → 质量过滤）"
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

    # 动态噪声分析（DNA）
    d = p.add_argument_group("动态噪声分析 (DNA)")
    d.add_argument("--dna-disable", action="store_true", default=False,
                   help="关闭 DNA 模块（退化为全局固定噪声）")
    d.add_argument("--dna-window", type=int, default=60,
                   help="局部噪声估计窗口（采样点，默认 60）")
    d.add_argument("--dna-step", type=int, default=30, help="滑动步长（默认 30）")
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

    # DNA 配置
    cfg.dna.enable = not args.dna_disable
    cfg.dna.window = args.dna_window
    cfg.dna.step = args.dna_step
    cfg.dna.adaptive_filter_enable = not args.dna_no_adaptive_filter
    cfg.dna.anomaly_enable = not args.dna_no_anomaly


def main():
    args = parse_args()
    cfg = AppConfig()
    apply_args(args, cfg)
    run(cfg, args.input)


if __name__ == "__main__":
    main()
