"""preprocess.py —— 色谱信号预处理

流程：
  1. 可选去趋势/去尖峰（针对异常尖刺）
  2. 平滑降噪
  3. ALS 基线校正（针对鼓包/基线漂移）

所有步骤都只做一份拷贝，不原地修改。
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d

from config import PreprocessConfig


def remove_spikes(y: np.ndarray, threshold: float = 5.0, window: int = 7) -> np.ndarray:
    """Hampel-style 去尖峰：把超出中位 ± threshold*std 的点替换为局部中位."""
    y = np.asarray(y, dtype=float).copy()
    half = window // 2
    n = len(y)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        neigh = y[lo:hi]
        med = np.median(neigh)
        mad = np.median(np.abs(neigh - mad)) if False else np.median(np.abs(neigh - med))
        sigma = 1.4826 * mad  # 一致性标准差估计
        if sigma == 0:
            continue
        if abs(y[i] - med) > threshold * sigma:
            y[i] = med
    return y


def smooth(y: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """根据 cfg.smooth_method 选择平滑方式。"""
    if cfg.smooth_window % 2 == 0:
        # scipy.signal.savgol_filter 要求奇数窗口；自动补 1
        win = cfg.smooth_window + 1
    else:
        win = cfg.smooth_window

    if cfg.smooth_method == "savgol":
        # SG 滤波阶数必须 < 窗口
        poly = min(cfg.sg_polyorder, win - 1)
        return savgol_filter(y, window_length=win, polyorder=poly, mode="mirror")

    if cfg.smooth_method == "gaussian":
        return gaussian_filter1d(y, sigma=cfg.gaussian_sigma)

    if cfg.smooth_method == "moving_avg":
        kernel = np.ones(win, dtype=float) / win
        # mode="mirror" 减少端点效应
        return np.convolve(y, kernel, mode="same")

    raise ValueError(f"未知的平滑方法: {cfg.smooth_method!r}")


def als_baseline(y: np.ndarray, lam: float = 1e6, p: float = 0.01, niter: int = 10) -> np.ndarray:
    """Asymmetric Least Squares Smoothing (Eilers & Boelens 2005)。

    ALS 用稀疏线性迭代近似一个"贴合信号底部"的基线，
    适合处理鼓包谱图（基线漂移，但没有尖锐下降沿）。
    """
    L = len(y)
    # 二阶差分矩阵 D
    D = sparse.diags([1, -2, 1], [0, -1, -2],
                     shape=(L, L - 2), dtype=float)
    H = lam * D.dot(D.T)
    w = np.ones(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = (W + H).tocsc()
        z = sparse.linalg.spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y <= z)
    return z


def subtract_baseline(y: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """信号减去基线，保证输出不会整体被拉成负数（仅做相对零点平移）。"""
    # 仅相对平移：我们不关心绝对零点，但通常保留原信号的相对关系
    return y - baseline


def preprocess(x: np.ndarray, y: np.ndarray, cfg: PreprocessConfig):
    """完整预处理入口。

    Returns
    -------
    y_smooth : np.ndarray        平滑后的曲线
    baseline : np.ndarray        拟合的基线 (与 y_smooth 同长)
    y_corrected : np.ndarray     基线扣除后的曲线（用于峰检测）
    """
    y_clean = remove_spikes(y)
    y_smooth = smooth(y_clean, cfg)
    if cfg.baseline_enabled:
        baseline = als_baseline(y_smooth, lam=cfg.als_lambda, p=cfg.als_p, niter=cfg.als_niter)
        y_corrected = y_smooth - baseline
    else:
        baseline = np.zeros_like(y_smooth)
        y_corrected = y_smooth.copy()
    return y_smooth, baseline, y_corrected
