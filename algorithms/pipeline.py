"""统一的峰前噪声门控 → 预处理 → 正式峰检测流水线。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import AppConfig
from .noise_analyzer import (
    AnomalyReport,
    DynamicNoiseModel,
    DynamicNoiseAnalyzer,
    NoiseGateResult,
    NoiseStats,
    PeakWindow,
)
from .peak_detector import detect_all_peaks
from .peak_features import assign_polarity, compute_peak_features
from .peak_filter import PeakQualityFilter
from .preprocess import preprocess


@dataclass
class DetectionPipelineResult:
    """一次正式峰检测之前和之后的全部内存结果。"""

    y_input_clean: np.ndarray
    y_smooth: np.ndarray
    baseline: np.ndarray
    y_detection: np.ndarray
    sigma_local: np.ndarray
    peak_mask: np.ndarray
    peak_windows: list[PeakWindow]
    anomaly: AnomalyReport
    noise_stats: NoiseStats
    noise_model: DynamicNoiseModel
    gate: NoiseGateResult
    detection: dict
    features: list[dict]
    noise: float


def run_detection_pipeline(x: np.ndarray, y: np.ndarray,
                           cfg: AppConfig) -> DetectionPipelineResult:
    """运行统一主流程，返回尚未进行峰后质量过滤的特征。

    顺序固定为：
      1. 原始信号上的高置信度脉冲门控与标记；
      2. 对净化副本做平滑和基线校正；
      3. 局部噪声估计与自适应滤波；
      4. 使用动态噪声阈值和 artifact_mask 进行正式峰检测；
      5. 写入最终峰顶对应的局部噪声与 SNR。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("x/y 必须是一维且长度一致")

    n = len(y)
    dna = DynamicNoiseAnalyzer(cfg.dna)
    if cfg.dna.enable:
        gate = dna.prefilter(x, y)
        y_input = gate.y_clean
    else:
        zeros = np.zeros(n, dtype=bool)
        sigma = np.full(n, max(float(cfg.estimate_noise(y)), 1e-12))
        gate = NoiseGateResult(y.copy(), zeros, zeros.copy(), sigma, [])
        y_input = y.copy()

    y_smooth, baseline, y_corrected = preprocess(
        x, y_input, cfg.preprocess)

    if cfg.dna.enable:
        (sigma_local, peak_mask, peak_windows, anomaly,
        noise_stats, y_denoised) = dna.analyze(x, y_corrected)
        y_detection = (y_denoised if cfg.dna.adaptive_filter_enable
                       else y_corrected)
        noise_model = dna.build_noise_model(
            sigma_local, cfg.dna.predetection_snr,
            reference_mask=~peak_mask)
        gate = dna.screen_noise_fluctuations(
            x, y_detection, sigma_local, gate, cfg.peak,
            snr_threshold=noise_model.snr_threshold)
    else:
        noise_value = max(float(cfg.estimate_noise(y_corrected)), 1e-12)
        sigma_local = np.full(n, noise_value)
        peak_mask = np.zeros(n, dtype=bool)
        peak_windows = []
        anomaly = AnomalyReport(
            spike_mask=np.zeros(n, dtype=bool),
            hump_mask=np.zeros(n, dtype=bool),
            drift_mask=np.zeros(n, dtype=bool),
        )
        noise_stats = NoiseStats(
            mean=noise_value, median=noise_value,
            max=noise_value, min=noise_value,
            stability_score=1.0, range_ratio=1.0,
        )
        y_detection = y_corrected
        noise_model = dna.build_noise_model(
            sigma_local, cfg.dna.predetection_snr)

    noise = max(float(np.median(sigma_local)), 1e-12)
    detection = detect_all_peaks(
        x, y_detection, cfg.peak, noise=noise,
        noise_profile=sigma_local if cfg.dna.enable else None,
        exclude_mask=(gate.artifact_mask
                      if cfg.dna.enable and cfg.dna.prefilter_enable else None),
        protected_mask=(gate.protected_peak_mask
                        if cfg.dna.enable and cfg.dna.prefilter_enable else None),
        min_snr=(noise_model.snr_threshold
                 if cfg.dna.enable and cfg.dna.prefilter_enable else None),
    )
    features = _compute_features(x, y_detection, detection, cfg)
    features = PeakQualityFilter.enrich_with_noise_profile(
        features, sigma_local, gate.artifact_mask)
    features = dna.assist_peak_boundaries(
        x, y_detection, features, noise_model)

    return DetectionPipelineResult(
        y_input_clean=y_input,
        y_smooth=y_smooth,
        baseline=baseline,
        y_detection=y_detection,
        sigma_local=sigma_local,
        peak_mask=peak_mask,
        peak_windows=peak_windows,
        anomaly=anomaly,
        noise_stats=noise_stats,
        noise_model=noise_model,
        gate=gate,
        detection=detection,
        features=features,
        noise=noise,
    )


def _compute_features(x: np.ndarray, y: np.ndarray, detection: dict,
                      cfg: AppConfig) -> list[dict]:
    features: list[dict] = []
    pos = detection["positive"]
    if len(pos["peaks"]):
        values = compute_peak_features(
            x, y, pos["peaks"], pos["properties"],
            rel_height=cfg.peak.positive_rel_height)
        assign_polarity(values, [False] * len(values))
        features.extend(values)

    neg = detection["negative"]
    if cfg.peak.enable_negative and len(neg["peaks"]):
        values = compute_peak_features(
            x, -y, neg["peaks"], neg["properties"],
            rel_height=cfg.peak.negative_rel_height)
        for feature in values:
            feature["height"] = -feature["height"]
            feature["area"] = -feature["area"]
        assign_polarity(values, [True] * len(values))
        features.extend(values)

    return sorted(features, key=lambda item: item["x_position"])
