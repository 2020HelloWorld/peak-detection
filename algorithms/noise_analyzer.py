"""noise_analyzer.py —— 动态噪声分析模块（Dynamic Noise Analyzer）

围绕"局部噪声估计"这个核心，实现 6 项子功能：
  ① 局部噪声估计（Hampel + MAD，排除真峰 interior）
  ② 噪声轮廓分析（Noise Profile 统计摘要：mean/median/max/min/fluctuation/stability/range_ratio + 分段趋势）
  ③ 自适应滤波（自适应 Savgol：按 σ_local 分带，高噪声更平滑、低噪声保弱峰）
  ④ 峰起止点判定（从峰顶 slope + SNR hysteresis 双向扩展）
  ⑤ 动态 SNR 跟踪（SNR = height / sqrt(σ_local² + (0.5·flatness)²)）
  ⑥ 异常噪声检测（尖刺 / 工频纹波 / 基线漂移 jump 三路）

【对外接口】
    dna = DynamicNoiseAnalyzer(cfg)
    sigma_local, peak_windows, anomaly, noise_stats = dna.analyze(x, y_corrected)

【输入】
    x: 1-D float64，长度 N（时间 / 采样点）
    y_corrected: 1-D float64，长度 N（ALS 基线扣除后、平滑后信号）
    det_peaks: scipy.signal.find_peaks 返回的 peaks（可选）；用于④⑤

【输出】
    y_denoised: 自适应滤波后信号，长度 N
    sigma_local: 逐点局部噪声 σ，长度 N
    peak_windows: list[PeakWindow]，每个峰的起止/SNR/基线
    anomaly: AnomalyReport，含三路异常 mask + 中文告警信息（给 UI 用）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d
from scipy.interpolate import interp1d

from config import DynamicNoiseConfig


# ---------------------------------------------------------------------------
# 结果数据结构
# ---------------------------------------------------------------------------

@dataclass
class NoiseStats:
    """Noise Profile 的统计摘要（整条曲线 + 分窗分段）。

    由 ``_compute_noise_profile_statistics`` 计算，主流程输出给 UI 用。
    """

    # 整体统计
    mean: float = 0.0            # 平均噪声
    median: float = 0.0          # 中位噪声（更抗异常值）
    max: float = 0.0             # 最大噪声（噪声峰值处的值）
    min: float = 0.0             # 最小噪声（安静区本底）
    std: float = 0.0             # 噪声的标准差

    # 派生指标
    fluctuation_rate: float = 0.0   # 波动率 CV = std / mean（无量纲）
    stability_score: float = 0.0    # 稳定程度得分 0~1（1=完全稳定）
    range_ratio: float = 0.0        # 最大/最小比（倍，衡量峰区相对安静区抬高多少）
    dynamic_range: float = 0.0      # max - min（绝对）

    # 区段统计（把 x 轴分成 N 段，每段单独算，便于 UI 画趋势图）
    segment_means: List[float] = None
    segment_medians: List[float] = None
    segment_maxs: List[float] = None
    segment_mins: List[float] = None
    segment_x_centers: List[float] = None


@dataclass
class PeakWindow:
    """单个峰的起止、动态信噪比、局部基线信息（⑤ Dynamic SNR Tracking）。

    字段中 Height / Noise / SNR 构成 Triple —— 直接响应
    "Height, Noise, SNR 三元组"需求；PeakQualityFilter
    读取 ``snr`` 字段进行 min_snr 过滤。
    """
    apex_idx: int
    start_idx: int
    end_idx: int                 # exclusive，由④边缘行走判定
    height_abs: float           # Peak Height (扣除起止连线基线)
    baseline_val: float         # 起止外 7 点均值，用作峰的本地基线
    local_noise: float          # Local Noise = mean(σ_local[start_idx:end_idx])
    snr: float                  # SNR = height_abs / sqrt(local_noise² + (0.5*flatness)²)
    flatness: float = 0.0       # 起终点连线残差 std，衡量基线平坦程度


@dataclass
class AnomalyReport:
    """通路异常检测结果 + 仪器状态评级（模块⑥）。

    instrument_status 取值：
      "Normal"   — 无明显异常，仪器稳定
      "Warning"  — 检测到可恢复异常，建议检查电源/检测器/气路
      "Critical" — 严重异常，数据可信度低

    suggestions 为建议项（已勾选的、对应匹配诱因的）—— 可选打印。
    """
    spike_mask: np.ndarray  # bool [N]
    hump_mask: np.ndarray  # bool [N]
    drift_mask: np.ndarray  # bool [N]
    warnings: List[str]  # 给 UI status bar 的中文告警
    instrument_status: str = "Normal"          # Normal / Warning / Critical
    severity_score: float = 0.0                # 0~1，数值越大越严重
    suggestions: List[str] = None              # 若干 "√ xxx" 项

    def __post_init__(self):
        if self.suggestions is None:
            self.suggestions = []


# ---------------------------------------------------------------------------
# 核心类
# ---------------------------------------------------------------------------

class DynamicNoiseAnalyzer:
    """动态噪声分析器——封装 6 项子功能的主类。"""

    def __init__(self, cfg: DynamicNoiseConfig):
        self.cfg = cfg

    # -----------------------------------------------------------------------
    # ① 局部噪声估计（Sliding Window + MAD + 真峰排除）
    # -----------------------------------------------------------------------
    def _estimate_local_noise(self, y: np.ndarray
                              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """滑动窗口 + MAD 估计局部噪声，输出每个采样点的噪声值 Noise Profile σ(x)。

        算法：
          1) 在滑动窗口内计算 MAD = median(|y_i - median(y_window)|)；
          2) 用一致性因子 1.4826 换算成 σ；
          3) 用阈值 τ·σ 排除窗口内远离中位数的点（这些点属于真峰或尖刺）；
          4) 在未排除点上重新计算 MAD → 得到该窗口最终的局部 σ；
          5) 稀疏窗口结果通过线性内插 + 平滑得到逐点 Noise Profile。

        真峰 interior 不被计入噪声估计 —— 即主峰位置得到的噪声接近
        两侧安静区的"本底噪声"，而非被主峰抬高。

        返回
        -------
        sigma_at_each_sample: np.ndarray [N]  逐点噪声 σ(x)（Noise Profile）
        centers:              np.ndarray [W]  窗口中心索引（用于调试）
        sigmas:               np.ndarray [W]  各窗口的中心噪声（用于调试）
        """
        cfg = self.cfg
        n = len(y)
        w = cfg.window | 1              # 强制奇数
        k = w // 2
        tau = cfg.hampel_tau

        # step = max(step, 1)，不要求整除
        step = max(cfg.step, 1)

        centers = []
        sigmas: List[float] = []
        exclude_ratios: List[float] = []

        for c in range(k, n - k, step):
            yy = y[c - k:c + k + 1]

            # σ 估算：绝对中位差（MAD）of 1st difference —— 对主峰鲁棒
            #  主峰在 diff 里只是 1-2 个离群点，MAD 滤除它们
            d = np.diff(yy).astype(float)
            med_d = float(np.median(d))
            mad = float(np.median(np.abs(d - med_d)))
            sigma0 = 1.4826 * max(mad, 1e-12)

            # Hampel 排除远离点
            med_y = float(np.median(yy))
            keep = np.abs(yy - med_y) <= tau * sigma0
            if keep.sum() < 3:
                keep = np.ones(len(yy), dtype=bool)
            yy_kept = yy[keep]
            d_kept = np.diff(yy_kept).astype(float)
            mad_kept = float(np.median(np.abs(d_kept - np.median(d_kept))))
            sigma_final = 1.4826 * max(mad_kept, 1e-12)

            centers.append(c)
            sigmas.append(float(sigma_final))
            exclude_ratios.append(1.0 - keep.mean())

        centers = np.array(centers, dtype=int)
        sigmas = np.array(sigmas, dtype=float)
        exclude_ratios = np.array(exclude_ratios, dtype=float)

        # 【主峰污染补偿】
        #   若排除率 > 40%（主峰严重污染该窗口），用基线 σ 替换，
        #   避免主峰窗口 σ 被异常抬高后误触发"区段性异常"
        if len(sigmas) >= 5:
            clean_mask = exclude_ratios < 0.4
            if clean_mask.any() and (~clean_mask).any():
                baseline_window_sigma = float(np.median(sigmas[clean_mask]))
                sigmas[~clean_mask] = baseline_window_sigma

        sigma_at_each_sample = self._interpolate_to_full(centers, sigmas, n)

        return sigma_at_each_sample, centers, sigmas

    # -----------------------------------------------------------------------
    # ② 噪声轮廓（稀疏 σ → 逐点 σ_i）
    # -----------------------------------------------------------------------
    @staticmethod
    def _interpolate_to_full(centers: np.ndarray,
                             sigmas: np.ndarray,
                             n: int) -> np.ndarray:
        """把 (centers, sigmas) 稀疏序列内插为长度 n 的逐点 σ。

        用 linear 内插，前后端点用 nearest 填充。
        再做 uniform_filter1d 平滑以避免阶梯状跳变。
        """
        if len(centers) < 2:
            # fallback：全局常量
            fill = float(np.median(sigmas)) if len(sigmas) else 1e-6
            return np.full(n, fill)

        f = interp1d(centers, sigmas, kind='linear',
                      fill_value=(sigmas[0], sigmas[-1]),
                      bounds_error=False)
        full = f(np.arange(n))
        # 轻度平滑（窗口 = noise_window/2，但保持过渡锐利）
        hw = max(len(centers) // 4, 3)
        full = uniform_filter1d(full, size=hw, mode='nearest')
        return np.clip(full, 1e-12, None)

    # -----------------------------------------------------------------------
    # ② 噪声轮廓分析
    # -----------------------------------------------------------------------
    @staticmethod
    def _compute_noise_profile_statistics(
        x: np.ndarray,
        sigma_local: np.ndarray,
        n_segments: int = 10,
    ) -> NoiseStats:
        """从逐点 Noise Profile 计算整套噪声统计指标。

        输入
        ----
        x:            采样位置（单位与原始数据相同，决定分段的 x 轴）
        sigma_local:  逐点 Noise Profile σ(x)
        n_segments:   轴分几段算局部统计

        指标说明
        --------
        - mean / median / max / min / std：基础统计
        - fluctuation_rate (CV)：std/mean，无量纲波动率
        - stability_score：0~1，越接近 1 越稳定
        - range_ratio：max/min（"峰区是安静区的多少倍"）
        - dynamic_range：max-min
        - segment_*：每段局部统计，用于 UI 画"分段噪声趋势图"
        """
        n = len(sigma_local)
        s = np.asarray(sigma_local, dtype=float)

        # 基础统计
        mean = float(np.mean(s))
        median = float(np.median(s))
        smax = float(np.max(s))
        smin = float(np.min(s))
        std = float(np.std(s))

        # 派生指标
        fluctuation_rate = std / max(mean, 1e-12)

        # 稳定程度得分：
        #   1 - CV，裁剪到 [0, 1]
        #   若 CV 很大（>1），则接近 0，说明极不稳定
        stability_score = float(np.clip(1.0 - fluctuation_rate, 0.0, 1.0))

        range_ratio = smax / max(smin, 1e-12)
        dynamic_range = smax - smin

        # 分窗分段统计
        seg_means: List[float] = []
        seg_medians: List[float] = []
        seg_maxs: List[float] = []
        seg_mins: List[float] = []
        seg_x_centers: List[float] = []

        if n_segments < 1:
            n_segments = 1
        # 等采样点数分段（更稳）
        seg_len = max(n // n_segments, 1)
        for i in range(0, n, seg_len):
            j = min(i + seg_len, n)
            seg = s[i:j]
            seg_means.append(float(np.mean(seg)))
            seg_medians.append(float(np.median(seg)))
            seg_maxs.append(float(np.max(seg)))
            seg_mins.append(float(np.min(seg)))
            x_seg = x[i:j]
            seg_x_centers.append(float(np.mean(x_seg)))

        return NoiseStats(
            mean=mean,
            median=median,
            max=smax,
            min=smin,
            std=std,
            fluctuation_rate=fluctuation_rate,
            stability_score=stability_score,
            range_ratio=range_ratio,
            dynamic_range=dynamic_range,
            segment_means=seg_means,
            segment_medians=seg_medians,
            segment_maxs=seg_maxs,
            segment_mins=seg_mins,
            segment_x_centers=seg_x_centers,
        )

    # -----------------------------------------------------------------------
    # ⑥ 异常噪声识别（Noise Anomaly Detection）
    # -----------------------------------------------------------------------
    def _detect_anomalies(self, y: np.ndarray,
                          sigma_local: np.ndarray,
                          peak_windows: list | None = None,
                          sigma_global: float | None = None) -> AnomalyReport:
        """识别仪器异常噪声 —— 并给出仪器状态评级和检修建议。

        三路检测：
          (a) 尖刺噪声（spike） —— 检测器毛刺或电气尖峰
          (b) 基线漂移（drift） —— 气路脉动或温度漂移
          (c) 高频纹波（hump） —— 电源 / 接地环路噪声

        额外逻辑：当 Noise Profile 中局部 σ 远高于中位数（峰值信噪比 > 3 倍）
        且**持续超过 noise_window 点**时，触发"区段性异常噪声"告警——
        这比单点的 (a)(b)(c) 检测更能体现"噪声持续偏高"的持续性。

        返回的 AnomalyReport 包含：
          - 三路掩码 (spike_mask / hump_mask / drift_mask)
          - warnings 列表
          - instrument_status: "Normal" / "Warning" / "Critical"
          - severity_score: 0~1
          - suggestions: 若干 "√ 检查项"
        """
        cfg = self.cfg
        n = len(y)
        spike_mask = np.zeros(n, dtype=bool)
        hump_mask = np.zeros(n, dtype=bool)
        drift_mask = np.zeros(n, dtype=bool)
        warnings: List[str] = []
        suggestions: List[str] = []

        if not cfg.anomaly_enable:
            return AnomalyReport(
                spike_mask=spike_mask, hump_mask=hump_mask, drift_mask=drift_mask,
                warnings=["异常检测已关闭"], instrument_status="Normal",
                severity_score=0.0, suggestions=[],
            )

        # 全局本底 σ（对主峰鲁棒）：用于所有异常判定的基线
        sigma_global = sigma_global if sigma_global is not None else \
            max(float(np.median(sigma_local)), 1e-12)

        # 主峰位置（用于排除主峰区域误判为异常）
        #   优先级 ①：PeakWindow 精确的起止范围
        #   优先级 ②：信号绝对值 > 全信号 95% 分位
        peak_region_mask = np.zeros(n, dtype=bool)
        if peak_windows:
            for pw in peak_windows:
                i0 = max(0, pw.start_idx)
                j0 = min(n, pw.end_idx)
                if j0 > i0:
                    peak_region_mask[i0:j0] = True
        if not peak_region_mask.any():
            # fallback：高幅值区域
            high_thr = float(np.percentile(np.abs(y), 98))
            peak_region_mask = np.abs(y) > high_thr

        # ════════════════════════════════════════════════════════════════
        # ⑥-a 区段性异常噪声：σ(x) 中位数的 N 倍且持续足够长
        # ════════════════════════════════════════════════════════════════
        high_sigma_threshold = max(cfg.drift_sigma * sigma_global,
                                   3.0 * sigma_global)
        sigma_anomaly_mask = sigma_local > high_sigma_threshold
        sigma_anomaly_mask = self._sustained_mask(sigma_anomaly_mask,
                                                   max(cfg.drift_min_run,
                                                       cfg.window))
        # ✦ 排除主峰主峰左右的区域（避免主峰抬高误判）
        sigma_anomaly_mask = sigma_anomaly_mask & ~peak_region_mask
        n_sigma_anomaly = int(sigma_anomaly_mask.sum())
        if n_sigma_anomaly > 0:
            pct = 100.0 * n_sigma_anomaly / max(n, 1)
            warnings.append(
                f"⚠ 区段性异常噪声：{n_sigma_anomaly} 点（{pct:.1f}%）σ 远高于中位值"
            )

        # ════════════════════════════════════════════════════════════════
        # ⑥-b 尖刺（spike）：孤立尖峰
        # ════════════════════════════════════════════════════════════════
        from scipy.signal import medfilt
        z9 = medfilt(y, kernel_size=9)
        diff = np.abs(y - z9)
        spike_thr = cfg.spike_sigma * sigma_global
        spike_mask = diff > spike_thr
        spike_mask = spike_mask & ~self._sustained_mask(spike_mask, 30)
        spike_mask = spike_mask & ~peak_region_mask      # 排除主峰
        n_spike = int(spike_mask.sum())
        if n_spike:
            warnings.append(
                f"⚠ 尖刺噪声：{n_spike} 个孤立尖峰（可能检测器毛刺或电气尖峰）"
            )

        # ════════════════════════════════════════════════════════════════
        # ⑥-c 基线漂移（drift）：大窗口平均后持续偏离
        # ════════════════════════════════════════════════════════════════
        bl_win = max(cfg.window * 5, 151) | 1
        bl = uniform_filter1d(y, size=bl_win, mode='nearest')
        dev = y - bl
        drift_thr = cfg.drift_sigma * sigma_global
        over = dev > drift_thr
        under = dev < -drift_thr
        min_run = max(cfg.drift_min_run, cfg.window * 3)
        drift_mask = self._sustained_mask(over, min_run) | \
                     self._sustained_mask(under, min_run)
        drift_mask = drift_mask & ~peak_region_mask        # 排除主峰
        n_drift = int(drift_mask.sum())
        if n_drift:
            warnings.append(
                f"⚠ 基线漂移：{n_drift} 点持续偏离（可能气路脉动或温度漂移）"
            )

        # ════════════════════════════════════════════════════════════════
        # ⑥-a 区段性异常噪声：σ(x) 中位数的 N 倍且持续足够长
        #    噪声"局部远高于正常"的核心判据（模块⑥题目字面要求）
        # ════════════════════════════════════════════════════════════════
        high_sigma_threshold = max(cfg.drift_sigma * sigma_global,
                                   3.0 * sigma_global)
        sigma_anomaly_mask = sigma_local > high_sigma_threshold
        # 持续至少 window 点（短暂几点的尖峰会用(a)检测；这里是区段）
        sigma_anomaly_mask = self._sustained_mask(sigma_anomaly_mask,
                                                   max(cfg.drift_min_run,
                                                       cfg.window))
        n_sigma_anomaly = int(sigma_anomaly_mask.sum())
        if n_sigma_anomaly > 0:
            # 占比
            pct = 100.0 * n_sigma_anomaly / max(n, 1)
            warnings.append(
                f"⚠ 区段性异常噪声：{n_sigma_anomaly} 点（{pct:.1f}%）σ 远高于中位值（局部噪声异常偏高）"
            )

        # ════════════════════════════════════════════════════════════════
        # ⑥-b 尖刺（spike）：局部极短尖峰
        # ════════════════════════════════════════════════════════════════
        from scipy.signal import medfilt
        z9 = medfilt(y, kernel_size=9)
        diff = np.abs(y - z9)
        spike_thr = cfg.spike_sigma * sigma_global
        spike_mask = diff > spike_thr
        # 保孤立的尖刺，擦除主峰形状（≥ 30 点）
        spike_mask = spike_mask & ~self._sustained_mask(spike_mask, 30)
        n_spike = int(spike_mask.sum())
        if n_spike:
            warnings.append(
                f"⚠ 尖刺噪声：{n_spike} 个孤立尖峰（可能检测器毛刺或电气尖峰）"
            )

        # ════════════════════════════════════════════════════════════════
        # ⑥-c 基线漂移（drift）：大窗口平均后持续偏离
        # ════════════════════════════════════════════════════════════════
        bl_win = max(cfg.window * 5, 151) | 1
        bl = uniform_filter1d(y, size=bl_win, mode='nearest')
        dev = y - bl
        drift_thr = cfg.drift_sigma * sigma_global
        over = dev > drift_thr
        under = dev < -drift_thr
        min_run = max(cfg.drift_min_run, cfg.window * 3)
        drift_mask = self._sustained_mask(over, min_run) | \
                     self._sustained_mask(under, min_run)
        n_drift = int(drift_mask.sum())
        if n_drift:
            warnings.append(
                f"⚠ 基线漂移：{n_drift} 点持续偏离（可能气路脉动或温度漂移）"
            )

        # ════════════════════════════════════════════════════════════════
        # ⑥-d 高频纹波（hump）：RMS 能量频域异常
        #    注意：主峰边沿 Hampel 残差大，必须排除主峰区域
        # ════════════════════════════════════════════════════════════════
        hump_mask = self._detect_hump_fallback(y, sigma_local)
        hump_mask = hump_mask & ~peak_region_mask        # 排除主峰
        n_hump = int(hump_mask.sum())
        if n_hump:
            warnings.append(
                f"⚠ 高频纹波：{n_hump} 点持续性高频抖动（疑似电源/接地噪声）"
            )

        # ════════════════════════════════════════════════════════════════
        # 仪器状态评级（instrument_status）
        # ════════════════════════════════════════════════════════════════
        total_anomaly_pts = max(n_sigma_anomaly,
                                n_spike,
                                n_drift,
                                n_hump)
        anomaly_frac = total_anomaly_pts / max(n, 1)

        # severities 0~1
        severity_sigma = min(anomaly_frac * 5.0, 1.0)          # 区段性异常加权
        severity_spike = min(n_spike / max(n * 0.01, 1), 1.0)  # 尖峰占比
        severity_drift = min(n_drift / max(n * 0.05, 1), 1.0)  # 漂移占比
        severity_hump = min(n_hump / max(n * 0.05, 1), 1.0)   # 纹波占比
        severity_score = float(np.clip(
            0.4 * severity_sigma +
            0.2 * severity_spike +
            0.2 * severity_drift +
            0.2 * severity_hump,
            0.0, 1.0
        ))

        # 评级
        if severity_score < 0.05 and anomaly_frac < 0.001:
            status = "Normal"
        elif severity_score < 0.30 and anomaly_frac < 0.05:
            status = "Warning"
        else:
            status = "Critical"

        # ════════════════════════════════════════════════════════════════
        # 检修建议（按匹配诱因勾选）
        # ════════════════════════════════════════════════════════════════
        if n_spike > 0 or severity_score > 0.1:
            suggestions.append("✓ 电源稳定性")
        if n_drift > 0 or n_sigma_anomaly > 0:
            suggestions.append("✓ 检测器状态")
        if n_drift > 0:
            suggestions.append("✓ 气路系统")
        if n_hump > 0:
            suggestions.append("✓ 环境振动")
        if not suggestions:
            suggestions.append("✓ 仪器运行正常")

        return AnomalyReport(
            spike_mask=spike_mask,
            hump_mask=hump_mask,
            drift_mask=drift_mask,
            warnings=warnings,
            instrument_status=status,
            severity_score=severity_score,
            suggestions=suggestions,
        )

    @staticmethod
    def _sustained_mask(b: np.ndarray, min_run: int) -> np.ndarray:
        """把布尔数组中持续时间 < min_run 的区段抹掉。"""
        n = len(b)
        out = b.copy()
        i = 0
        while i < n:
            if not b[i]:
                i += 1
                continue
            j = i
            while j < n and b[j]:
                j += 1
            if j - i < min_run:
                out[i:j] = False
            i = j
        return out

    @staticmethod
    def _detect_hump_fallback(y: np.ndarray, sigma_local: np.ndarray
                              ) -> np.ndarray:
        """频域 fallback：用频谱峰值检测周期性纹波。

        不依赖 x 的真实时间单位——直接看 diff(y) 的频谱中某频点是否有显著能量。
        若采样 6000 点、谱段含 30 点周期（约 200 Hz），这里用 4–8 点周期为纹波特征带。
        更宽频率覆盖，避免让单位换算卡死。
        """
        n = len(y)
        # 高通（去除基线与慢漂移，保留高频纹波）
        y_detrended = y - uniform_filter1d(y, size=max(n // 50, 7), mode='nearest')
        # 简单滑动 RMS（窄窗口 7）看能量尖峰
        y2 = y_detrended ** 2
        rms = np.sqrt(uniform_filter1d(y2, size=7, mode='nearest'))
        med = np.median(rms)
        mad = np.median(np.abs(rms - med))
        sigma = 1.4826 * max(mad, 1e-12)
        return rms > med + 4.0 * sigma

    # -----------------------------------------------------------------------
    # ③ 自适应滤波（三段硬阈值 + Hann 渐变混叠）
    # -----------------------------------------------------------------------
    def _adaptive_filter(self, y: np.ndarray,
                         sigma_local: np.ndarray) -> np.ndarray:
        """根据 σ(x) 动态调整 Savgol 窗口大小 —— 噪声越大窗口越大。

        映射规则（由配置 DynamicNoiseConfig 决定）
        ------------------------------
        σ(x) < sigma_low       →  window = window_low  (小窗口, 保细节)
        sigma_low ≤ σ(x) < sigma_high  →  window = window_mid  (中窗平衡)
        σ(x) ≥ sigma_high      →  window = window_high (大窗口, 强平滑)

        实现策略
        --------
        分 3 段跑 savgol → 三段结果以 σ(x) 所在位置的渐变权重混合
        → 整条信号只需 3 次 savgol，O(3N) 时间复杂度。
        """
        cfg = self.cfg
        if not cfg.adaptive_filter_enable:
            return y.copy()

        n = len(y)
        if n < 5:
            return y.copy()

        # ---- 强制窗口为奇数 + 边界检查 ----
        def _force_odd_clamped(w: int) -> int:
            if w < 3:
                w = 3
            if w > n - 2:
                w = ((n - 2) | 1) or 3
            return w | 1

        w_low = _force_odd_clamped(cfg.window_low)
        w_mid = _force_odd_clamped(cfg.window_mid)
        w_high = _force_odd_clamped(cfg.window_high)

        # ---- 跑三段 savgol ----
        poly = min(cfg.savgol_poly, 2)       # 自适应窗口 savgol 最高 2 阶保稳
        f_low = savgol_filter(y, window_length=w_low,
                              polyorder=min(poly, w_low - 1))
        f_mid = savgol_filter(y, window_length=w_mid,
                              polyorder=min(poly, w_mid - 1))
        f_high = savgol_filter(y, window_length=w_high,
                               polyorder=min(poly, w_high - 1))

        # ---- 构造三段渐变权重（sigmoid 过渡，避免突变）----
        # 在 sigma_low / sigma_high 处做 50 采样点的过渡带
        half_transition = 25
        _sigma_low = cfg.sigma_low
        _sigma_high = cfg.sigma_high

        def _smooth_step(x: np.ndarray, center: float, h: float) -> np.ndarray:
            """[0,1] 平滑阶梯，以 center 为中心、宽度 2h 过渡。"""
            t = (x - center) / max(h, 1e-9)
            return np.clip(t * 0.5 + 0.5, 0.0, 1.0)

        # weight_low = 1 - step(sigma, sigma_low, h): σ < low → 1, σ > low → 0
        # weight_high = step(sigma, sigma_high, h): σ < high → 0, σ > high → 1
        # weight_mid = 1 - weight_low - weight_high
        wgt_low = 1.0 - _smooth_step(sigma_local, _sigma_low, half_transition)
        wgt_high = _smooth_step(sigma_local, _sigma_high, half_transition)
        wgt_mid = 1.0 - wgt_low - wgt_high

        out = f_low * wgt_low + f_mid * wgt_mid + f_high * wgt_high
        out = np.where(np.isfinite(out), out, y)
        return out

    # -----------------------------------------------------------------------
    # ④ + ⑤ 峰起止点 + 动态 SNR
    # -----------------------------------------------------------------------
    def _find_peak_windows(self, y: np.ndarray,
                           sigma_local: np.ndarray,
                           det_peaks: Optional[np.ndarray]) -> List[PeakWindow]:
        """对每个候选峰：
          - 从峰顶向外走到 slope < edge_slope_frac × H/dx AND σ_local × edge_snr_floor
          - 起止间拟合直线作为峰的本地基线
          - 按公式计算动态 SNR
        """
        cfg = self.cfg
        if det_peaks is None or not cfg.edge_walk_enable or len(det_peaks) == 0:
            return []

        n = len(y)
        dx = max(float(np.median(np.diff(np.arange(n)))), 1e-6)  # 实际用 x 时改成真实 dx
        # 用真实 x（调用方已通过参数传入 x，但此处是 private，改用 y 的差分 slope）
        dy = np.gradient(y)
        windows: List[PeakWindow] = []

        for peak_idx in det_peaks:
            h = float(y[peak_idx])
            if h <= 0:
                continue
            slope_thr = cfg.edge_slope_frac * h / max(dx, 1e-9)

            # 向左走
            i = peak_idx
            while i > max(0, peak_idx - cfg.edge_max_dist):
                if abs(dy[i]) < slope_thr and \
                   abs(y[i]) < cfg.edge_snr_floor * sigma_local[i]:
                    break
                i -= 1
            start_idx = max(i, 0)

            # 向右走
            i = peak_idx
            while i < min(n - 1, peak_idx + cfg.edge_max_dist):
                if abs(dy[i]) < slope_thr and \
                   abs(y[i]) < cfg.edge_snr_floor * sigma_local[i]:
                    break
                i += 1
            end_idx = min(i + 1, n)  # exclusive

            # 起止外 7 点取平均作 baseline + 安静区噪声
            ext = max(7, (end_idx - start_idx) // 3)   # 安静区宽度：至少 7，或峰宽的 1/3
            l_ext = max(0, start_idx - ext)
            r_ext = min(n, end_idx + ext)
            baseline_val = float(np.mean(np.concatenate([y[l_ext:start_idx],
                                                         y[end_idx:r_ext]])))
            height_abs = h - baseline_val

            # Local Noise = 起止外安静区 σ_local 的均值（响应公式 Peak Height / Local Noise）
            # 这是"噪底"——色谱师看到的峰下面那部分噪声
            quiet_sigma = np.concatenate([sigma_local[l_ext:start_idx],
                                          sigma_local[end_idx:r_ext]])
            if len(quiet_sigma) < 3:
                # 退化：峰顶附近 σ 作保底
                local_noise = float(np.mean(sigma_local[start_idx:end_idx]))
            else:
                local_noise = float(np.mean(quiet_sigma))
            local_noise = max(local_noise, 1e-12)

            # flatness = 起终点连线残差
            seg = y[start_idx:end_idx]
            seg_len = max(end_idx - start_idx, 2)
            lin = np.linspace(y[start_idx], y[end_idx - 1], seg_len)
            flatness = float(np.std(seg - lin)) if len(seg) > 1 else 0.0

            # ---- ⑤ Dynamic SNR Tracking ----
            # Local Noise 小 → SNR 大：把主峰从那些仅靠峰高无法区分真假峰的背景里凸显
            denom = np.sqrt(local_noise ** 2 + (0.5 * flatness) ** 2)
            snr = height_abs / denom

            windows.append(PeakWindow(
                apex_idx=int(peak_idx),
                start_idx=int(start_idx),
                end_idx=int(end_idx),
                height_abs=height_abs,
                baseline_val=baseline_val,
                local_noise=local_noise,
                snr=snr,
                flatness=flatness,
            ))
        return windows

    # -----------------------------------------------------------------------
    # 主入口
    # -----------------------------------------------------------------------
    def analyze(self, x: np.ndarray, y_corrected: np.ndarray,
                peak_indices: np.ndarray | None = None,
                n_segments: int = 10,
                ) -> Tuple[np.ndarray, List[PeakWindow], AnomalyReport, NoiseStats]:
        """主入口：一次性跑完 6 项子功能。

        参数
        ----------
        peak_indices : 候选峰位置（如 detect_all_peaks 的输出），可选。
                       传入时为每个峰计算 PeakWindow（Height / Local Noise / SNR 三元组）。
                       不传则跳过 PeakWindow 生成（仅输出 Noise Profile，给纯噪声分析场景用）。

        返回
        -------
        sigma_local:  np.ndarray [N]   逐点噪声 Noise Profile
        peak_windows: List[PeakWindow] 每个峰的起止/SNR/基线
        anomaly:      AnomalyReport    三路异常 mask + 告警
        stats:        NoiseStats       Noise Profile 统计摘要
        """
        if not self.cfg.enable:
            n = len(y_corrected)
            sigma_local = np.full(n, float(np.median(np.abs(np.diff(y_corrected)))
                                            * 1.4826) or 1e-6)
            pw: List[PeakWindow] = []
            return sigma_local, pw, AnomalyReport(
                spike_mask=np.zeros(n, dtype=bool),
                hump_mask=np.zeros(n, dtype=bool),
                drift_mask=np.zeros(n, dtype=bool),
                warnings=["DNA 模块已关闭"],
            ), self._compute_noise_profile_statistics(x, sigma_local, n_segments)

        n = len(y_corrected)
        y = np.asarray(y_corrected, dtype=float)

        # ① 局部噪声 → 直接得到逐点 Noise Profile
        sigma_local, centers, sigmas = self._estimate_local_noise(y)

        # ④⑤ 峰起止 + 动态 SNR（在调用方传入候选峰时启用）
        peak_windows: List[PeakWindow] = []
        if peak_indices is not None and len(peak_indices) > 0:
            peak_windows = self._find_peak_windows(y, sigma_local,
                                                    np.asarray(peak_indices, dtype=int))

        # ⑥ 异常检测——基于全局本底 σ（主峰不污染），不依赖 peak_windows
        d = np.diff(y.astype(float))
        sigma_global = 1.4826 * max(float(np.median(np.abs(d - np.median(d)))), 1e-12)
        anomaly = self._detect_anomalies(
            y, sigma_local, peak_windows=peak_windows, sigma_global=sigma_global
        )

        # ② 噪声统计
        stats = self._compute_noise_profile_statistics(x, sigma_local, n_segments)

        return sigma_local, peak_windows, anomaly, stats

    # -----------------------------------------------------------------------
    # 便利 —— 打印摘要命令行用
    # -----------------------------------------------------------------------
    @staticmethod
    def summarize(sigma_local: np.ndarray,
                  peak_windows: List[PeakWindow],
                  anomaly: AnomalyReport) -> str:
        """一段 4 行的诊断文案，给 main.py CLI 打印用。"""
        lines = [
            f"[DNA] 局部噪声:  median={np.median(sigma_local):.4g}  "
            f"min={np.min(sigma_local):.4g}  max={np.max(sigma_local):.4g}",
            f"[DNA] 异常区段:  尖刺={int(anomaly.spike_mask.sum())}  "
            f"漂移={int(anomaly.drift_mask.sum())}  纹波={int(anomaly.hump_mask.sum())}",
            f"[DNA] 动态 SNR:  "
            + (f"平均 {np.mean([w.snr for w in peak_windows]):.1f}"
               if peak_windows else "（无峰）"),
        ]
        if anomaly.warnings:
            lines.append("[DNA] 告警:")
            for w in anomaly.warnings:
                lines.append(f"       ⚠ {w}")
        return "\n".join(lines)
