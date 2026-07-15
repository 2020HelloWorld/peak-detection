"""noise_analyzer.py —— Peak-aware Dynamic Noise Analysis（峰感知动态噪声分析）"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy.signal import savgol_filter, medfilt, find_peaks
from scipy.ndimage import binary_dilation, median_filter, uniform_filter1d
from scipy.interpolate import interp1d
from config import DynamicNoiseConfig, PeakDetectConfig


@dataclass
class PeakWindow:
    apex_idx: int
    start_idx: int
    end_idx: int
    height_abs: float
    baseline_val: float
    local_noise: float
    snr: float
    flatness: float
    width_pts: float
    symmetry: float = 1.0
    score: float = 0.0

    @property
    def is_real_peak(self) -> bool:
        return self.snr >= 3.0 and self.width_pts >= 3 and self.score >= 0.3


@dataclass
class AnomalyReport:
    spike_mask: np.ndarray
    hump_mask: np.ndarray
    drift_mask: np.ndarray
    random_noise_score: float = 0.0
    warnings: List[str] = None
    instrument_status: str = "Normal"
    severity_score: float = 0.0
    suggestions: List[str] = None

    def __post_init__(self):
        if self.warnings is None: self.warnings = []
        if self.suggestions is None: self.suggestions = []


@dataclass
class NoiseStats:
    mean: float = 0.0
    median: float = 0.0
    max: float = 0.0
    min: float = 0.0
    std: float = 0.0
    fluctuation_rate: float = 0.0
    stability_score: float = 0.0
    range_ratio: float = 0.0
    dynamic_range: float = 0.0
    segment_means: List[float] = None
    segment_medians: List[float] = None
    segment_maxs: List[float] = None
    segment_mins: List[float] = None
    segment_x_centers: List[float] = None


@dataclass
class ArtifactEvent:
    """峰前门控已排除的波动；它不是仪器异常告警。索引区间为 [start, end)。"""

    start_idx: int
    end_idx: int
    apex_idx: int
    x_start: float
    x_end: float
    x_apex: float
    artifact_type: str
    polarity: str
    amplitude: float
    local_noise: float
    snr: float
    snr_threshold: float
    width_pts: float
    confidence: float
    reason: str

    def to_dict(self) -> dict:
        return {
            "start_idx": self.start_idx,
            "end_idx": self.end_idx,
            "apex_idx": self.apex_idx,
            "x_start": self.x_start,
            "x_end": self.x_end,
            "x_apex": self.x_apex,
            "artifact_type": self.artifact_type,
            "polarity": self.polarity,
            "amplitude": self.amplitude,
            "local_noise": self.local_noise,
            "snr": self.snr,
            "snr_threshold": self.snr_threshold,
            "width_pts": self.width_pts,
            "confidence": self.confidence,
            "reason": self.reason,
        }


@dataclass
class NoiseGateResult:
    """正式峰识别之前的噪声门控结果。"""

    y_clean: np.ndarray
    artifact_mask: np.ndarray
    protected_peak_mask: np.ndarray
    sigma_local: np.ndarray
    artifacts: List[ArtifactEvent]


@dataclass
class DynamicNoiseModel:
    """DNA 的主要输出：逐点噪声、检测阈值、边界阈值和滤波强度。"""

    sigma_local: np.ndarray
    snr_threshold: np.ndarray
    detection_threshold: np.ndarray
    boundary_threshold: np.ndarray
    filter_window: np.ndarray

    def snr(self, signal: np.ndarray) -> np.ndarray:
        return np.abs(np.asarray(signal, dtype=float)) / np.maximum(
            self.sigma_local, 1e-12)


class DynamicNoiseAnalyzer:
    def __init__(self, cfg: DynamicNoiseConfig):
        self.cfg = cfg

    def build_noise_model(self, sigma_local: np.ndarray,
                          detection_snr: float | None = None,
                          reference_mask: np.ndarray | None = None,
                          ) -> DynamicNoiseModel:
        """由局部 σ(x) 生成供峰检测和边界判定使用的逐点模型。"""
        sigma = np.maximum(np.asarray(sigma_local, dtype=float), 1e-12)
        k0 = (self.cfg.predetection_snr if detection_snr is None
              else float(detection_snr))
        valid = np.isfinite(sigma) & (sigma > 0)
        if reference_mask is not None:
            ref_mask = np.asarray(reference_mask, dtype=bool)
            if len(ref_mask) != len(sigma):
                raise ValueError("reference_mask 长度必须与 sigma_local 一致")
            valid &= ref_mask
        sigma_ref = float(np.median(sigma[valid])) if valid.any() else float(np.median(sigma))
        sigma_ref = max(sigma_ref, 1e-12)
        if self.cfg.adaptive_snr_enable:
            ratio = np.maximum(sigma / sigma_ref, 1e-12)
            snr_threshold = k0 + float(self.cfg.adaptive_snr_log_gain) * np.log2(ratio)
            snr_threshold = np.clip(
                snr_threshold,
                float(self.cfg.adaptive_snr_min),
                float(self.cfg.adaptive_snr_max),
            )
        else:
            snr_threshold = np.full(len(sigma), k0, dtype=float)
        windows = np.full(len(sigma), int(self.cfg.window_mid), dtype=int)
        windows[sigma < self.cfg.sigma_low] = int(self.cfg.window_low)
        windows[sigma >= self.cfg.sigma_high] = int(self.cfg.window_high)
        return DynamicNoiseModel(
            sigma_local=sigma,
            snr_threshold=snr_threshold,
            detection_threshold=snr_threshold * sigma,
            boundary_threshold=float(self.cfg.edge_snr_floor) * sigma,
            filter_window=windows,
        )

    def assist_peak_boundaries(self, x: np.ndarray, y: np.ndarray,
                               features: list[dict],
                               model: DynamicNoiseModel) -> list[dict]:
        """用动态 SNR + 局部斜率辅助最终峰的起止点判定。

        这里只提供辅助边界，不改变峰顶和最终组分判定。找不到稳定安静点时，
        回退到配置的最大搜索距离。
        """
        if not self.cfg.edge_walk_enable:
            return [dict(feature) for feature in features]
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        sigma = model.sigma_local
        n = len(y)
        out: list[dict] = []
        for feature in features:
            item = dict(feature)
            apex = int(item.get("peak_index", -1))
            if not 0 <= apex < n:
                out.append(item)
                continue
            sign = -1.0 if item.get("polarity") == "negative" else 1.0
            signal = sign * y
            peak_height = max(float(signal[apex]), 0.0)
            slope_limit = max(
                float(self.cfg.edge_slope_frac) * peak_height,
                float(sigma[apex]), 1e-12)
            start = self._walk_boundary(
                signal, sigma, apex, -1, slope_limit)
            end_inclusive = self._walk_boundary(
                signal, sigma, apex, 1, slope_limit)
            end = min(n, end_inclusive + 1)
            item.update({
                "peak_start_idx": int(start),
                "peak_end_idx": int(end),
                "peak_start_x": float(x[start]),
                "peak_end_x": float(x[max(start, end - 1)]),
                "boundary_method": "dynamic_snr_slope",
                "boundary_snr_floor": float(self.cfg.edge_snr_floor),
            })
            out.append(item)
        return out

    def prefilter(self, x: np.ndarray, y: np.ndarray) -> NoiseGateResult:
        """在正式峰检测前识别、标记并修复高置信度脉冲伪峰。

        该步骤采用保守策略：只有同时满足“极窄、高残差、高瞬时斜率”，
        且不落在正常宽峰保护区内的事件才会被清理。不确定事件原样保留，
        交由后续正式峰检测和峰质量过滤处理。
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("x/y 必须是一维且长度一致")

        n = len(y)
        empty_mask = np.zeros(n, dtype=bool)
        if n == 0:
            return NoiseGateResult(y.copy(), empty_mask, empty_mask.copy(),
                                   np.asarray([], dtype=float), [])

        sigma_local, _, _ = self._estimate_local_noise(y, empty_mask)
        protected = self._build_protected_peak_mask(y, sigma_local)
        if not self.cfg.prefilter_enable or n < 5:
            return NoiseGateResult(y.copy(), empty_mask, protected,
                                   sigma_local, [])

        win = self._safe_odd_window(self.cfg.artifact_median_window, n)
        trend = median_filter(y, size=win, mode="nearest")
        residual = y - trend
        abs_residual = np.abs(residual)

        sigma_ref = max(float(np.percentile(sigma_local, 10)), 1e-12)
        base_height = max(self.cfg.artifact_sigma * sigma_ref, 1e-12)
        peaks, props = find_peaks(
            abs_residual,
            height=base_height,
            prominence=max(base_height * 0.5, 1e-12),
            width=(0, None),
            distance=1,
        )

        widths = props.get("widths", np.zeros(len(peaks), dtype=float))
        left_ips = props.get("left_ips", peaks.astype(float))
        right_ips = props.get("right_ips", peaks.astype(float))
        artifact_mask = np.zeros(n, dtype=bool)
        artifacts: List[ArtifactEvent] = []
        pad = max(int(self.cfg.artifact_padding), 0)

        left_step = np.abs(y - np.r_[y[0], y[:-1]])
        right_step = np.abs(np.r_[y[1:], y[-1]] - y)
        step_strength = np.maximum(left_step, right_step)

        for i, peak in enumerate(peaks):
            p = int(peak)
            local_noise = max(float(sigma_local[p]), 1e-12)
            snr = float(abs_residual[p] / local_noise)
            slope_snr = float(step_strength[p] / local_noise)
            width = float(widths[i])
            if snr < self.cfg.artifact_sigma:
                continue
            if slope_snr < self.cfg.artifact_slope_sigma:
                continue
            if width > self.cfg.artifact_max_width:
                continue

            start = max(0, int(np.floor(left_ips[i])) - pad)
            end = min(n, int(np.ceil(right_ips[i])) + pad + 1)
            if protected[start:end].any() or artifact_mask[start:end].any():
                continue

            artifact_mask[start:end] = True
            confidence = float(np.clip(
                0.5
                + 0.25 * (snr / max(self.cfg.artifact_sigma, 1e-12) - 1.0)
                + 0.25 * (slope_snr / max(self.cfg.artifact_slope_sigma, 1e-12) - 1.0),
                0.5, 1.0,
            ))
            polarity = "positive" if residual[p] >= 0 else "negative"
            artifacts.append(ArtifactEvent(
                start_idx=start,
                end_idx=end,
                apex_idx=p,
                x_start=float(x[start]),
                x_end=float(x[end - 1]),
                x_apex=float(x[p]),
                artifact_type="impulse",
                polarity=polarity,
                amplitude=float(residual[p]),
                local_noise=local_noise,
                snr=snr,
                snr_threshold=float(self.cfg.artifact_sigma),
                width_pts=width,
                confidence=confidence,
                reason=(f"narrow impulse: width={width:.3g} pts, "
                        f"residual/local_noise={snr:.3g}, slope/local_noise={slope_snr:.3g}"),
            ))

        y_clean = self._repair_mask(y, artifact_mask)
        return NoiseGateResult(y_clean, artifact_mask, protected,
                               sigma_local, artifacts)

    def screen_noise_fluctuations(self, x: np.ndarray, y: np.ndarray,
                                  sigma_local: np.ndarray,
                                  gate: NoiseGateResult,
                                  peak_cfg: PeakDetectConfig,
                                  snr_threshold: np.ndarray | None = None,
                                  ) -> NoiseGateResult:
        """在正式峰检测前标记会进入候选集的低 SNR 窄波动。

        宽度达到正常峰保护阈值的事件不会在这里被标成噪声，避免仅凭
        SNR 把正常宽峰误删；这些不确定峰仍由正式检测和峰后质量规则复核。
        """
        if not self.cfg.prefilter_enable or len(y) < 3:
            return gate
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        sigma = np.maximum(np.asarray(sigma_local, dtype=float), 1e-12)
        if snr_threshold is None:
            threshold_profile = np.full(
                len(sigma), float(self.cfg.predetection_snr), dtype=float)
        else:
            threshold_profile = np.asarray(snr_threshold, dtype=float)
            if len(threshold_profile) != len(sigma):
                raise ValueError("snr_threshold 长度必须与 sigma_local 一致")
        sigma_ref = max(float(np.percentile(sigma, 10)), 1e-12)
        search_prom = max(self.cfg.noise_candidate_floor_snr * sigma_ref, 1e-12)
        mask = gate.artifact_mask.copy()
        artifacts = list(gate.artifacts)

        settings = [
            (y, "positive", peak_cfg.positive_width, peak_cfg.positive_distance),
        ]
        if peak_cfg.enable_negative:
            settings.append(
                (-y, "negative", peak_cfg.negative_width,
                 peak_cfg.negative_distance))

        for signal, polarity, min_width, distance in settings:
            peaks, props = find_peaks(
                signal,
                prominence=search_prom,
                distance=max(1, int(distance)),
                width=(max(float(min_width), 0.0), None),
            )
            prominences = props.get("prominences", np.zeros(len(peaks)))
            widths = props.get("widths", np.zeros(len(peaks)))
            left_ips = props.get("left_ips", peaks.astype(float))
            right_ips = props.get("right_ips", peaks.astype(float))
            for i, peak in enumerate(peaks):
                p = int(peak)
                if gate.protected_peak_mask[p]:
                    continue
                local_noise = max(float(sigma[p]), 1e-12)
                snr = float(prominences[i] / local_noise)
                local_threshold = max(float(threshold_profile[p]), 0.0)
                if snr >= local_threshold:
                    continue
                start = max(0, int(np.floor(left_ips[i])))
                end = min(len(y), int(np.ceil(right_ips[i])) + 1)
                if gate.protected_peak_mask[start:end].any() or mask[start:end].any():
                    continue
                mask[start:end] = True
                confidence = float(np.clip(
                    0.5 + 0.5 * (1.0 - snr / max(local_threshold, 1e-12)),
                    0.5, 1.0))
                signed_amplitude = (float(prominences[i])
                                    if polarity == "positive"
                                    else -float(prominences[i]))
                artifacts.append(ArtifactEvent(
                    start_idx=start,
                    end_idx=end,
                    apex_idx=p,
                    x_start=float(x[start]),
                    x_end=float(x[end - 1]),
                    x_apex=float(x[p]),
                    artifact_type="noise_fluctuation",
                    polarity=polarity,
                    amplitude=signed_amplitude,
                    local_noise=local_noise,
                    snr=snr,
                    snr_threshold=local_threshold,
                    width_pts=float(widths[i]),
                    confidence=confidence,
                    reason=(f"pre-detection noise gate: prominence/local_noise="
                            f"{snr:.3g} < adaptive_k={local_threshold:.3g}, "
                            f"width={float(widths[i]):.3g} pts"),
                ))

        artifacts.sort(key=lambda event: event.apex_idx)
        return NoiseGateResult(gate.y_clean, mask, gate.protected_peak_mask,
                               sigma, artifacts)

    def analyze(self, x: np.ndarray, y: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray, List[PeakWindow],
                           AnomalyReport, NoiseStats, np.ndarray]:
        """主入口。

        返回 (sigma_local, peak_mask, peak_windows, anomaly, stats, y_denoised)
        """
        cfg = self.cfg
        n = len(y)

        diff = np.diff(y)
        sigma_global = (1.4826 / np.sqrt(2.0)) * max(
            float(np.median(np.abs(diff - np.median(diff)))), 1e-12)

        # ② Peak Mask（粗峰检测）
        peak_mask, peak_windows = self._build_peak_mask(y, sigma_global)

        # ① Residual Noise（仅 mask=0 区）
        residual = y - uniform_filter1d(y, size=max(n // 50, 7), mode='nearest')
        sigma_local, _, _ = self._estimate_local_noise(y, peak_mask)

        # ⑥ Anomaly Detection（排除峰区）
        anomaly = self._detect_anomalies(y, peak_mask, sigma_global, residual)

        # ② NoiseStats（仅 mask=0 区）
        stats = self._compute_stats(x, sigma_local, peak_mask)

        # ③ Adaptive Filter
        y_denoised = (self._adaptive_filter(y, sigma_local, peak_mask)
                      if cfg.adaptive_filter_enable else y.copy())

        # ⑤ Peak Quality Score
        for pw in peak_windows:
            self._score_peak(pw, y, sigma_local)

        return sigma_local, peak_mask, peak_windows, anomaly, stats, y_denoised

    def _build_peak_mask(self, y: np.ndarray, sigma_global: float
                         ) -> Tuple[np.ndarray, List[PeakWindow]]:
        n = len(y)
        mask = np.zeros(n, dtype=bool)
        windows: List[PeakWindow] = []
        prominence = max(self.cfg.protect_snr * sigma_global, 1e-12)
        distance = max(1, int(self.cfg.protect_min_width // 2))
        wlen = self._safe_odd_window(
            max(int(self.cfg.edge_max_dist) * 2 + 1,
                int(self.cfg.protect_min_width) * 4 + 1), n)
        for signal, polarity in ((y, "positive"), (-y, "negative")):
            peaks, props = find_peaks(
                signal,
                prominence=prominence,
                distance=distance,
                width=(self.cfg.protect_min_width, None),
                wlen=wlen,
            )
            left_ips = props.get("left_ips", peaks.astype(float))
            right_ips = props.get("right_ips", peaks.astype(float))
            widths = props.get("widths", np.ones(len(peaks), dtype=float))
            for i, p in enumerate(peaks):
                margin = min(int(self.cfg.edge_max_dist),
                             max(2, int(np.ceil(widths[i]))))
                l = max(0, int(np.floor(left_ips[i])) - margin)
                r = min(n, int(np.ceil(right_ips[i])) + margin + 1)
                mask[l:r] = True
                edge = np.r_[y[l:max(l + 1, int(p))],
                             y[min(r - 1, int(p) + 1):r]]
                baseline = float(np.median(edge)) if len(edge) else 0.0
                height = float(y[p] - baseline)
                windows.append(PeakWindow(
                    apex_idx=int(p), start_idx=l, end_idx=r,
                    height_abs=height, baseline_val=baseline,
                    local_noise=0.0, snr=0.0, flatness=0.0,
                    width_pts=float(widths[i]), symmetry=1.0, score=0.0))
        windows.sort(key=lambda pw: pw.apex_idx)
        return mask, windows

    def _build_protected_peak_mask(self, y: np.ndarray,
                                   sigma_local: np.ndarray) -> np.ndarray:
        """为达到正常色谱峰最小宽度的正/负峰建立保护区。"""
        n = len(y)
        mask = np.zeros(n, dtype=bool)
        if n < 3:
            return mask
        sigma_ref = max(float(np.median(sigma_local)), 1e-12)
        prominence = max(self.cfg.protect_snr * sigma_ref, 1e-12)
        distance = max(1, int(self.cfg.protect_min_width // 2))
        wlen = self._safe_odd_window(
            max(int(self.cfg.edge_max_dist) * 2 + 1,
                int(self.cfg.protect_min_width) * 4 + 1), n)
        for signal in (y, -y):
            peaks, props = find_peaks(
                signal,
                prominence=prominence,
                distance=distance,
                width=(self.cfg.protect_min_width, None),
                wlen=wlen,
            )
            widths = props.get("widths", np.ones(len(peaks), dtype=float))
            for left, right, width in zip(props.get("left_ips", peaks),
                                          props.get("right_ips", peaks), widths):
                margin = min(int(self.cfg.edge_max_dist),
                             max(2, int(np.ceil(width))))
                start = max(0, int(np.floor(left)) - margin)
                end = min(n, int(np.ceil(right)) + margin + 1)
                mask[start:end] = True
        return mask

    def _estimate_local_noise(self, y: np.ndarray, peak_mask: np.ndarray):
        cfg = self.cfg
        n = len(y)
        w = cfg.window | 1
        k = w // 2
        step = max(cfg.step, 1)
        centers: list[int] = []
        sigmas: list[float] = []
        for c in range(k, n - k, step):
            sl = slice(c - k, c + k + 1)
            segment = y[sl]
            valid = ~peak_mask[sl]
            d_all = np.diff(segment).astype(float)
            d = d_all[valid[:-1] & valid[1:]]
            if len(d) < 2:
                d = d_all
            mad = float(np.median(np.abs(d - np.median(d))))
            centers.append(c)
            sigmas.append((1.4826 / np.sqrt(2.0)) * max(mad, 1e-12))
        ca = np.array(centers, int)
        sa = np.array(sigmas, float)
        sf = self._interp(ca, sa, n)
        return sf, ca, sa

    @staticmethod
    def _interp(centers, sigmas, n):
        if len(centers) < 2:
            v = float(np.median(sigmas)) if len(sigmas) else 1e-6
            return np.full(n, v)
        f = interp1d(centers, sigmas, kind='linear',
                     fill_value=(sigmas[0], sigmas[-1]), bounds_error=False)
        out = f(np.arange(n))
        hw = max(len(centers) // 4, 3)
        return np.clip(uniform_filter1d(out, size=hw, mode='nearest'), 1e-12, None)

    def _detect_anomalies(self, y, peak_mask, sigma_global, residual):
        cfg = self.cfg
        n = len(y)
        rep = AnomalyReport(
            spike_mask=np.zeros(n, dtype=bool),
            hump_mask=np.zeros(n, dtype=bool),
            drift_mask=np.zeros(n, dtype=bool))
        if not cfg.anomaly_enable:
            return rep

        # 滤波和基线估计在端点处存在不可避免的边界效应；端点诊断不参与
        # 仪器异常判断，但局部噪声模型仍覆盖完整信号。
        diagnostic_valid = np.ones(n, dtype=bool)
        edge_guard = min(max(int(cfg.window) * 2, 7), n // 4)
        if edge_guard > 0:
            diagnostic_valid[:edge_guard] = False
            diagnostic_valid[-edge_guard:] = False

        # 诊断不是峰分类。把已保护峰区向两侧再扩展一个局部噪声窗口，
        # 避免正常主峰的前后肩部被 RMS/漂移诊断重复解释为仪器异常。
        diagnostic_peak_mask = self._expand_mask(peak_mask, int(cfg.window))

        # 随机噪声得分
        quiet = residual[~diagnostic_peak_mask & diagnostic_valid]
        if len(quiet) > 0:
            rep.random_noise_score = float(
                np.clip(float(np.std(quiet)) / max(sigma_global, 1e-12) / 5.0, 0, 1))

        # Spike（排除峰区 + 排除持续 >=30 点主峰形状）
        z9 = medfilt(y, kernel_size=9)
        d = np.abs(y - z9)
        thr = max(cfg.spike_sigma * sigma_global,
                  float(np.median(d)) + 3 * float(np.std(d)))
        sp = (d > thr) & ~diagnostic_peak_mask & diagnostic_valid
        sp = sp & ~self._sustained(sp, 30)
        rep.spike_mask = sp

        # Drift（排除峰区）
        bl = uniform_filter1d(y, size=max(cfg.window * 5, 151), mode='nearest')
        dev = y - bl
        dt_thr = cfg.drift_sigma * sigma_global
        dt = ((dev > dt_thr) | (dev < -dt_thr)) \
            & ~diagnostic_peak_mask & diagnostic_valid
        min_run = max(cfg.drift_min_run, cfg.window * 3)
        dt = self._sustained(dt, min_run)
        rep.drift_mask = dt

        # Ripple（RMS 能量 + 排除峰区）
        resid2 = (y - bl) ** 2
        rms = np.sqrt(uniform_filter1d(resid2, size=7, mode='nearest'))
        med_rms = float(np.median(rms))
        mad_rms = float(np.median(np.abs(rms - med_rms)))
        hp = ((rms - med_rms) > cfg.hump_z * 1.4826 * max(mad_rms, 1e-12)) \
            & ~diagnostic_peak_mask & diagnostic_valid
        rep.hump_mask = hp

        #告警 / severity
        n_sp = int(sp.sum())
        n_dt = int(dt.sum())
        n_hp = int(hp.sum())
        if n_sp: rep.warnings.append(f"[warning] Spike noise: {n_sp} points")
        if n_dt: rep.warnings.append(f"[warning] Baseline drift: {n_dt} points")
        if n_hp: rep.warnings.append(f"[warning] High-freq ripple: {n_hp} points")

        anomaly_frac = max(n_sp, n_dt, n_hp) / max(n, 1)
        sev = min(anomaly_frac * 5, 1.0)
        rep.severity_score = sev

        if not rep.warnings: rep.instrument_status = "Normal"
        elif sev < 0.30: rep.instrument_status = "Warning"
        else: rep.instrument_status = "Critical"

        if n_sp or sev > 0.1: rep.suggestions.append("[check] Check power stability")
        if n_dt: rep.suggestions.append("[check] Check detector / gas")
        if n_hp: rep.suggestions.append("[check] Check grounding / vibration")
        if not rep.suggestions: rep.suggestions.append("[check] System normal")

        return rep

    @staticmethod
    def _sustained(b: np.ndarray, min_run: int) -> np.ndarray:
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
            if (j - i) < min_run:
                out[i:j] = False
            i = j
        return out

    def _adaptive_filter(self, y, sigma_local, protected_mask=None):
        cfg = self.cfg
        n = len(y)
        if n < 5:
            return y.copy()
        w_low = self._safe_odd_window(cfg.window_low, n)
        w_mid = self._safe_odd_window(cfg.window_mid, n)
        w_high = self._safe_odd_window(cfg.window_high, n)
        fl = savgol_filter(y, w_low, min(cfg.savgol_poly, w_low - 1))
        fm = savgol_filter(y, w_mid, min(cfg.savgol_poly, w_mid - 1))
        fh = savgol_filter(y, w_high, min(cfg.savgol_poly, w_high - 1))

        lo, hi = sorted((cfg.sigma_low, cfg.sigma_high))
        t = np.clip((sigma_local - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
        low_half = t <= 0.5
        out = np.empty_like(y, dtype=float)
        a = np.clip(t * 2.0, 0.0, 1.0)
        b = np.clip((t - 0.5) * 2.0, 0.0, 1.0)
        out[low_half] = (fl * (1.0 - a) + fm * a)[low_half]
        out[~low_half] = (fm * (1.0 - b) + fh * b)[~low_half]
        if protected_mask is not None:
            out = np.where(protected_mask, fl, out)
        return np.where(np.isfinite(out), out, y)

    def _compute_stats(self, x, sigma_local, peak_mask):
        s = sigma_local[~peak_mask]
        if len(s) < 3:
            s = sigma_local
        m, med, smax, smin = float(s.mean()), float(np.median(s)), float(np.max(s)), float(np.min(s))
        std = float(np.std(s))
        cv = std / max(m, 1e-12)
        stab = float(np.clip(1.0 - cv, 0, 1))
        return NoiseStats(
            mean=m, median=med, max=smax, min=smin, std=std,
            fluctuation_rate=cv, stability_score=stab,
            range_ratio=smax / max(smin, 1e-12), dynamic_range=smax - smin)

    def _walk_boundary(self, signal: np.ndarray, sigma: np.ndarray,
                       apex: int, direction: int,
                       slope_limit: float) -> int:
        """从峰顶向一侧寻找连续3点满足动态 SNR/斜率条件的安静点。"""
        n = len(signal)
        max_dist = max(int(self.cfg.edge_max_dist), 1)
        quiet_run = 0
        last = apex
        for distance in range(1, max_dist + 1):
            idx = apex + direction * distance
            if idx <= 0 or idx >= n - 1:
                return max(0, min(idx, n - 1))
            last = idx
            value = max(float(signal[idx]), 0.0)
            snr = value / max(float(sigma[idx]), 1e-12)
            neighbor = idx - direction
            slope = abs(float(signal[idx] - signal[neighbor]))
            if snr <= self.cfg.edge_snr_floor and slope <= slope_limit:
                quiet_run += 1
                if quiet_run >= 3:
                    return idx
            else:
                quiet_run = 0
        return last

    @staticmethod
    def _score_peak(pw: PeakWindow, y: np.ndarray, sigma_local: np.ndarray):
        lw = pw.apex_idx - pw.start_idx
        rw = pw.end_idx - pw.apex_idx
        pw.symmetry = float(min(lw, rw) / max(lw, rw, 1))
        local = sigma_local[max(0, pw.start_idx):min(len(sigma_local), pw.end_idx)]
        pw.local_noise = max(float(np.median(local)) if len(local) else 0.0, 1e-12)
        snr = abs(pw.height_abs) / pw.local_noise
        pw.snr = float(snr)
        # score = 对称性 * min(snr/10, 1) * min(width/5, 1)
        score = pw.symmetry * min(snr / 10, 1.0) * min(pw.width_pts / 5, 1.0)
        pw.score = float(np.clip(score, 0, 1))

    @staticmethod
    def _safe_odd_window(window: int, n: int) -> int:
        if n <= 1:
            return 1
        upper = n if n % 2 == 1 else n - 1
        return max(3, min(int(window) | 1, upper))

    @staticmethod
    def _repair_mask(y: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """用相邻未标记点线性插值修复伪峰，同时保留原始 y 不变。"""
        out = np.asarray(y, dtype=float).copy()
        n = len(out)
        i = 0
        while i < n:
            if not mask[i]:
                i += 1
                continue
            j = i + 1
            while j < n and mask[j]:
                j += 1
            left = i - 1
            right = j
            if left >= 0 and right < n:
                out[i:j] = np.linspace(out[left], out[right], j - i + 2)[1:-1]
            elif left >= 0:
                out[i:j] = out[left]
            elif right < n:
                out[i:j] = out[right]
            i = j
        return out

    @staticmethod
    def _expand_mask(mask: np.ndarray, radius: int) -> np.ndarray:
        """把布尔区间向左右扩展 radius 点，供保守的辅助诊断排峰使用。"""
        source = np.asarray(mask, dtype=bool)
        if radius <= 0 or not source.any():
            return source.copy()
        structure = np.ones(2 * int(radius) + 1, dtype=bool)
        return binary_dilation(source, structure=structure)
