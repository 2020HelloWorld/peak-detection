"""peak_detector.py —— 峰识别（正峰 / 负峰）

策略：
  1. 先对预处理后的校正曲线做一次正峰检测。
  2. 再把曲线取反做负峰检测（等价于检测倒峰）。
  3. 合并两次结果并去重（按最小距离合并重叠峰）。

此实现允许正负峰分别使用不同的灵敏度参数。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from config import PeakDetectConfig


def _abs_threshold(cfg_value: float, cfg_is_relative: bool, noise: float) -> float:
    """把相对阈值换算成绝对阈值。"""
    if cfg_is_relative and noise > 0:
        return cfg_value * noise
    return cfg_value


def _search_noise(noise: float, noise_profile: np.ndarray | None) -> float:
    """候选搜索使用低分位噪声，随后再按峰位置的局部噪声严格门控。"""
    if noise_profile is None or len(noise_profile) == 0:
        return max(float(noise), 1e-12)
    finite = np.asarray(noise_profile, dtype=float)
    finite = finite[np.isfinite(finite) & (finite > 0)]
    if len(finite) == 0:
        return max(float(noise), 1e-12)
    return max(float(np.percentile(finite, 10)), 1e-12)


def _select_properties(properties: dict, keep: np.ndarray) -> dict:
    """按峰筛选掩码同步裁剪 scipy find_peaks 的属性数组。"""
    out = {}
    n = len(keep)
    for key, value in properties.items():
        arr = np.asarray(value)
        out[key] = arr[keep] if arr.ndim > 0 and len(arr) == n else value
    return out


def _apply_predetection_gate(peaks: np.ndarray, properties: dict,
                             height_factor: float, prom_factor: float,
                             relative: bool,
                             noise_profile: np.ndarray | None,
                             exclude_mask: np.ndarray | None,
                             protected_mask: np.ndarray | None = None,
                             min_snr: float | np.ndarray | None = None):
    """在峰特征提取之前按动态局部噪声和伪峰掩码门控候选顶点。"""
    if len(peaks) == 0:
        return peaks, properties
    keep = np.ones(len(peaks), dtype=bool)
    if exclude_mask is not None:
        mask = np.asarray(exclude_mask, dtype=bool)
        keep &= ~mask[np.clip(peaks, 0, len(mask) - 1)]

    if noise_profile is not None:
        profile = np.asarray(noise_profile, dtype=float)
        local = np.maximum(profile[np.clip(peaks, 0, len(profile) - 1)], 1e-12)
        heights = np.abs(np.asarray(properties.get("peak_heights",
                                                   np.zeros(len(peaks))), dtype=float))
        prominences = np.asarray(properties.get("prominences",
                                                np.zeros(len(peaks))), dtype=float)
        if relative:
            keep &= heights >= height_factor * local
            keep &= prominences >= prom_factor * local
        if min_snr is not None:
            if np.isscalar(min_snr):
                local_snr_threshold = np.full(
                    len(peaks), float(min_snr), dtype=float)
            else:
                snr_profile = np.asarray(min_snr, dtype=float)
                local_snr_threshold = snr_profile[
                    np.clip(peaks, 0, len(snr_profile) - 1)]
            snr_ok = ((local_snr_threshold <= 0)
                      | (prominences >= local_snr_threshold * local))
            if protected_mask is not None:
                protected = np.asarray(protected_mask, dtype=bool)
                snr_ok |= protected[np.clip(peaks, 0, len(protected) - 1)]
            keep &= snr_ok
        properties = dict(properties)
        properties["local_noise"] = local
        properties["dynamic_height_threshold"] = height_factor * local
        properties["dynamic_prominence_threshold"] = prom_factor * local
        if min_snr is not None:
            properties["dynamic_snr_threshold"] = local_snr_threshold

    return peaks[keep], _select_properties(properties, keep)


def detect_positive_peaks(y: np.ndarray, cfg: PeakDetectConfig, noise: float,
                          noise_profile: np.ndarray | None = None,
                          exclude_mask: np.ndarray | None = None,
                          protected_mask: np.ndarray | None = None,
                          min_snr: float | np.ndarray | None = None):
    """检测正峰。"""
    search_noise = _search_noise(noise, noise_profile)
    height = _abs_threshold(cfg.positive_height, cfg.positive_height_is_relative, search_noise)
    prom = _abs_threshold(cfg.positive_prominence, cfg.positive_height_is_relative, search_noise)
    peaks, props = find_peaks(
        y,
        height=height,
        prominence=prom,
        distance=cfg.positive_distance,
        width=cfg.positive_width,
    )
    return _apply_predetection_gate(
        peaks, props, cfg.positive_height, cfg.positive_prominence,
        cfg.positive_height_is_relative, noise_profile, exclude_mask,
        protected_mask=protected_mask, min_snr=min_snr)


def detect_negative_peaks(y: np.ndarray, cfg: PeakDetectConfig, noise: float,
                          noise_profile: np.ndarray | None = None,
                          exclude_mask: np.ndarray | None = None,
                          protected_mask: np.ndarray | None = None,
                          min_snr: float | np.ndarray | None = None):
    """检测负峰：对曲线取反后检测。

    注意：negative_height 指负峰"下探"的绝对幅度，所以取反后仍是 height 阈值。
    """
    y_inv = -y
    search_noise = _search_noise(noise, noise_profile)
    height = _abs_threshold(cfg.negative_height, cfg.negative_height_is_relative, search_noise)
    prom = _abs_threshold(cfg.negative_prominence, cfg.negative_height_is_relative, search_noise)
    peaks, props = find_peaks(
        y_inv,
        height=height,
        prominence=prom,
        distance=cfg.negative_distance,
        width=cfg.negative_width,
    )
    # 把 peak_heights / prominence 转到原始 y 尺度（取负）
    if "peak_heights" in props:
        props = dict(props)
        props["peak_heights"] = -props["peak_heights"]
    if "prominences" in props:
        props = dict(props)
        props["prominences"] = props["prominences"]  # prominence 是相对量，保持不变
    return _apply_predetection_gate(
        peaks, props, cfg.negative_height, cfg.negative_prominence,
        cfg.negative_height_is_relative, noise_profile, exclude_mask,
        protected_mask=protected_mask, min_snr=min_snr)


def _dedupe(pos_peaks: np.ndarray, neg_peaks: np.ndarray,
            min_dist: int = 10) -> tuple[np.ndarray, list[bool]]:
    """当正负峰在 min_dist 内重叠时，保留 prominence 更大的那个。

    Returns
    -------
    merged : 峰索引的有序数组
    inv_flags : 与 merged 同长，True 表示该峰是在取反曲线上测得（负峰）
    """
    if len(pos_peaks) == 0:
        return neg_peaks.copy(), [True] * len(neg_peaks)
    if len(neg_peaks) == 0:
        return pos_peaks.copy(), [False] * len(pos_peaks)

    pos_set = set(pos_peaks.tolist())
    neg_set = set(neg_peaks.tolist())
    merged: list[int] = []
    inv_flags: list[bool] = []

    all_peaks = sorted(set(pos_peaks.tolist()) | set(neg_peaks.tolist()))
    used = set()
    for p in all_peaks:
        if p in used:
            continue
        # 收集相邻 min_dist 内的所有峰
        block = [q for q in all_peaks if abs(q - p) <= min_dist and q not in used]
        # 决定哪一个作为块代表：是正峰还是负峰
        pos_in_block = [q for q in block if q in pos_set]
        neg_in_block = [q for q in block if q in neg_set]

        if len(pos_in_block) >= len(neg_in_block) and pos_in_block:
            # 取正峰，取索引的中位
            rep = int(np.median(pos_in_block))
            merged.append(rep)
            inv_flags.append(False)
        elif neg_in_block:
            rep = int(np.median(neg_in_block))
            merged.append(rep)
            inv_flags.append(True)
        else:
            # 不应该发生
            merged.append(p)
            inv_flags.append(p in neg_set)
        used.update(block)

    order = np.argsort(merged)
    merged_arr = np.asarray(merged, dtype=int)[order]
    inv_flags_sorted = [inv_flags[i] for i in order]
    return merged_arr, inv_flags_sorted


def detect_all_peaks(x: np.ndarray, y: np.ndarray,
                     cfg: PeakDetectConfig,
                     noise: float | None = None,
                     noise_profile: np.ndarray | None = None,
                     exclude_mask: np.ndarray | None = None,
                     protected_mask: np.ndarray | None = None,
                     min_snr: float | np.ndarray | None = None) -> dict:
    """正负峰统一入口。

    Returns
    -------
    {
        "peak_indices":  NDArray[int]    # 在 x/y 中的索引
        "inv_flags":     list[bool]      # True = 负峰
        "positive":      {...}           # 正峰单独结果
        "negative":      {...}           # 负峰单独结果
    }
    """
    if noise is None:
        noise = float(np.std(np.diff(y)) / 1.4826)
    if noise == 0:
        noise = 1e-6

    if noise_profile is not None and len(noise_profile) != len(y):
        raise ValueError("noise_profile 长度必须与 y 一致")
    if exclude_mask is not None and len(exclude_mask) != len(y):
        raise ValueError("exclude_mask 长度必须与 y 一致")
    if protected_mask is not None and len(protected_mask) != len(y):
        raise ValueError("protected_mask 长度必须与 y 一致")
    if min_snr is not None and not np.isscalar(min_snr) and len(min_snr) != len(y):
        raise ValueError("min_snr 数组长度必须与 y 一致")

    pos_peaks, pos_props = detect_positive_peaks(
        y, cfg, noise, noise_profile=noise_profile,
        exclude_mask=exclude_mask, protected_mask=protected_mask,
        min_snr=min_snr)

    if cfg.enable_negative:
        neg_peaks, neg_props = detect_negative_peaks(
            y, cfg, noise, noise_profile=noise_profile,
            exclude_mask=exclude_mask, protected_mask=protected_mask,
            min_snr=min_snr)
    else:
        neg_peaks = np.asarray([], dtype=int)
        neg_props = {}

    # 去重：正负峰靠得太近时只保留一个
    min_dist = min(cfg.positive_distance, cfg.negative_distance)
    merged, inv_flags = _dedupe(pos_peaks, neg_peaks, min_dist=min_dist)

    return {
        "peak_indices": merged,
        "inv_flags": inv_flags,
        "positive": {"peaks": pos_peaks, "properties": pos_props},
        "negative": {"peaks": neg_peaks, "properties": neg_props},
        "noise": noise,
        "noise_profile": noise_profile,
        "exclude_mask": exclude_mask,
        "protected_mask": protected_mask,
        "min_snr": min_snr,
    }
