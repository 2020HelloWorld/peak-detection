"""peak_features.py —— 基于 scipy.signal.peak_widths 的峰参数计算

输入：
  * x：自变量 (采样点 / 时间)
  * y：信号（基线校正后，正峰朝上，负峰朝下）
  * peaks：peak 位置的索引（由 find_peaks 输出）
  * rel_height：半高宽时使用 (0, 1)，默认 0.5

输出 Per-peak 字段：
  * peak_index   : 数组内索引
  * x_position   : 实际坐标
  * height       : 峰高（相对于基线的净高度）
  * prominence   : prominence
  * width        : 峰宽 (x 单位)
  * width_left   : 半高宽左侧 x
  * width_right  : 半高宽右侧 x
  * area         : 峰下净面积（梯形积分）
"""

from __future__ import annotations

import numpy as np
from scipy.signal import peak_widths

# NumPy 2.x 已移除 np.trapz / trapz；兼容旧版本
if hasattr(np, "trapezoid"):
    _trapz = np.trapezoid
else:  # pragma: no cover
    _trapz = getattr(np, "trapz", None)


def _interp_width(x: np.ndarray, y: np.ndarray, base_left: float, base_right: float,
                  rel: float, peak_val: float) -> tuple[float, float, float]:
    """由 peak_widths 的插值基底计算半高宽与左右位置。"""
    # peak_widths 返回的 base 是插值后的分数位置
    # 这里直接对 x 用线性宽度近似（采样足够密时误差可忽略）
    width = (base_right - base_left)  # 已经包含 x 宽度（如果直接用 x 加权）
    left = base_left
    right = base_right
    return width, left, right


def compute_peak_features(x: np.ndarray, y: np.ndarray,
                          peaks: np.ndarray,
                          properties: dict,
                          rel_height: float = 0.5) -> list[dict]:
    """计算每个峰的详细特征。

    Parameters
    ----------
    x, y : 1-D arrays
    peaks : find_peaks 返回的索引
    properties : find_peaks(..., properties=True) 返回的字典
    rel_height : 半高宽相对比例
    """
    if len(peaks) == 0:
        return []

    widths, width_heights, left_ips, right_ips = peak_widths(
        y, peaks, rel_height=rel_height
    )
    # peak_widths 的 left_ips / right_ips 是在索引上的插值位置；
    # 转换到 x 坐标：线性插值
    left_x = np.interp(left_ips, np.arange(len(x)), x)
    right_x = np.interp(right_ips, np.arange(len(x)), x)
    widths_x = right_x - left_x

    results = []
    n = len(x)
    for i, p in enumerate(peaks):
        # 用峰下的净面积：左右 width 位置之间积分 (y - baseline)
        # 为保证数值稳定，我们用左/右 width 位置作为积分边界
        l_idx = max(0, int(np.floor(left_ips[i])))
        r_idx = min(n - 1, int(np.ceil(right_ips[i])))
        # 前后各多取几个点
        margin = max(2, int(0.2 * (r_idx - l_idx + 1)))
        l_idx = max(0, l_idx - margin)
        r_idx = min(n - 1, r_idx + margin)
        xs = x[l_idx:r_idx + 1]
        ys = y[l_idx:r_idx + 1]
        if len(xs) >= 2:
            area = float(_trapz(ys, xs))
        else:
            area = 0.0

        # 峰高：优先使用 left/right bases；否则直接用 y[p] - baseline
        if "peak_heights" in properties:
            height = float(properties["peak_heights"][i])
        else:
            height = float(y[p])

        # prominence
        prom = float(properties.get("prominences", np.zeros(len(peaks)))[i]) \
            if "prominences" in properties else None

        results.append({
            "peak_index": int(p),
            "x_position": float(x[p]),
            "height": height,
            "prominence": prom,
            "width": float(widths_x[i]),
            "width_left_x": float(left_x[i]),
            "width_right_x": float(right_x[i]),
            "area": area,
        })
    return results


def assign_polarity(features: list[dict], invert_flags: list[bool]) -> list[dict]:
    """为每个峰打上 'positive' / 'negative' 极性标签。"""
    for f, inv in zip(features, invert_flags):
        f["polarity"] = "negative" if inv else "positive"
    return features
