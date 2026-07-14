"""noise_analyzer.py —— Peak-aware Dynamic Noise Analysis（峰感知动态噪声分析）"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy.signal import savgol_filter, medfilt, find_peaks
from scipy.ndimage import uniform_filter1d
from scipy.interpolate import interp1d
from config import DynamicNoiseConfig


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


class DynamicNoiseAnalyzer:
    def __init__(self, cfg: DynamicNoiseConfig):
        self.cfg = cfg

    def analyze(self, x: np.ndarray, y: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray, List[PeakWindow],
                           AnomalyReport, NoiseStats, np.ndarray]:
        """主入口。

        返回 (sigma_local, peak_mask, peak_windows, anomaly, stats, y_denoised)
        """
        cfg = self.cfg
        n = len(y)

        diff = np.diff(y)
        sigma_global = 1.4826 * max(float(np.median(np.abs(diff - np.median(diff)))), 1e-12)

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
        y_denoised = self._adaptive_filter(y, sigma_local) if cfg.adaptive_filter_enable else y.copy()

        # ⑤ Peak Quality Score
        for pw in peak_windows:
            self._score_peak(pw, y, sigma_local)

        return sigma_local, peak_mask, peak_windows, anomaly, stats, y_denoised

    def _build_peak_mask(self, y: np.ndarray, sigma_global: float
                         ) -> Tuple[np.ndarray, List[PeakWindow]]:
        n = len(y)
        height_thr = max(3.0 * sigma_global, 0.3)
        peaks, props = find_peaks(y, height=height_thr, distance=20,
                                   prominence=0.5 * sigma_global)
        mask = np.zeros(n, dtype=bool)
        windows: List[PeakWindow] = []
        lb = props.get("left_bases", peaks)
        rb = props.get("right_bases", peaks)
        for i, p in enumerate(peaks):
            l, r = int(lb[i]), int(rb[i])
            mask[l:r+1] = True
            ext = max(3, (r - l) // 3)
            baseline = float(np.mean(np.concatenate([
                y[max(0, l-ext):l], y[r+1:min(n, r+1+ext)]])))
            windows.append(PeakWindow(
                apex_idx=int(p), start_idx=l, end_idx=r+1,
                height_abs=float(y[p]) - baseline, baseline_val=baseline,
                local_noise=0.0, snr=0.0, flatness=0.0,
                width_pts=float(r - l + 1), symmetry=1.0, score=0.0))
        return mask, windows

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
            quiet = y[sl][~peak_mask[sl]]
            if len(quiet) < 3:
                quiet = y[sl]
            d = np.diff(quiet).astype(float)
            mad = float(np.median(np.abs(d - np.median(d))))
            centers.append(c)
            sigmas.append(1.4826 * max(mad, 1e-12))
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

        # 随机噪声得分
        quiet = residual[~peak_mask]
        if len(quiet) > 0:
            rep.random_noise_score = float(
                np.clip(float(np.std(quiet)) / max(sigma_global, 1e-12) / 5.0, 0, 1))

        # Spike（排除峰区 + 排除持续 >=30 点主峰形状）
        z9 = medfilt(y, kernel_size=9)
        d = np.abs(y - z9)
        thr = max(cfg.spike_sigma * sigma_global,
                  float(np.median(d)) + 3 * float(np.std(d)))
        sp = (d > thr) & ~peak_mask
        sp = sp & ~self._sustained(sp, 30)
        rep.spike_mask = sp

        # Drift（排除峰区）
        bl = uniform_filter1d(y, size=max(cfg.window * 5, 151), mode='nearest')
        dev = y - bl
        dt_thr = cfg.drift_sigma * sigma_global
        dt = ((dev > dt_thr) | (dev < -dt_thr)) & ~peak_mask
        min_run = max(cfg.drift_min_run, cfg.window * 3)
        dt = self._sustained(dt, min_run)
        rep.drift_mask = dt

        # Ripple（RMS 能量 + 排除峰区）
        resid2 = (y - bl) ** 2
        rms = np.sqrt(uniform_filter1d(resid2, size=7, mode='nearest'))
        med_rms = float(np.median(rms))
        mad_rms = float(np.median(np.abs(rms - med_rms)))
        hp = ((rms - med_rms) > cfg.hump_z * 1.4826 * max(mad_rms, 1e-12)) & ~peak_mask
        rep.hump_mask = hp

        #告警 / severity
        n_sp = int(sp.sum())
        n_dt = int(dt.sum())
        n_hp = int(hp.sum())
        if n_sp: rep.warnings.append(f"⚠ Spike noise: {n_sp} points")
        if n_dt: rep.warnings.append(f"⚠ Baseline drift: {n_dt} points")
        if n_hp: rep.warnings.append(f"⚠ High-freq ripple: {n_hp} points")

        anomaly_frac = max(n_sp, n_dt, n_hp) / max(n, 1)
        sev = min(anomaly_frac * 5, 1.0)
        rep.severity_score = sev

        if sev < 0.05: rep.instrument_status = "Normal"
        elif sev < 0.30: rep.instrument_status = "Warning"
        else: rep.instrument_status = "Critical"

        if n_sp or sev > 0.1: rep.suggestions.append("✓ Check power stability")
        if n_dt: rep.suggestions.append("✓ Check detector / gas")
        if n_hp: rep.suggestions.append("✓ Check grounding / vibration")
        if not rep.suggestions: rep.suggestions.append("✓ System normal")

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

    def _adaptive_filter(self, y, sigma_local):
        cfg = self.cfg
        n = len(y)
        base = max(cfg.window_low, 5) | 1
        w_low, w_mid, w_high = base, base * 2 - 1, base * 3 - 2
        w_high = min(w_high, n - 2) | 1
        w_mid = min(w_mid, w_high)
        fl = savgol_filter(y, w_low, min(2, w_low - 1))
        fm = savgol_filter(y, w_mid, min(2, w_mid - 1))
        fh = savgol_filter(y, w_high, min(2, w_high - 1))

        lo, hi = cfg.sigma_low, cfg.sigma_high
        def _step(cx, cy, c, h):
            t = (cx - c) / max(h, 1e-9)
            return np.clip(t * 0.5 + 0.5, 0, 1)
        wl = 1.0 - _step(sigma_local, None, lo, 25)
        wh = _step(sigma_local, None, hi, 25)
        wm = 1.0 - wl - wh
        out = fl * wl + fm * wm + fh * wh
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

    @staticmethod
    def _score_peak(pw: PeakWindow, y: np.ndarray, sigma_local: np.ndarray):
        lw = pw.apex_idx - pw.start_idx
        rw = pw.end_idx - pw.apex_idx
        pw.symmetry = float(min(lw, rw) / max(lw, rw, 1))
        snr = pw.height_abs / max(pw.local_noise, 1e-12)
        pw.snr = float(snr)
        # score = 对称性 * min(snr/10, 1) * min(width/5, 1)
        score = pw.symmetry * min(snr / 10, 1.0) * min(pw.width_pts / 5, 1.0)
        pw.score = float(np.clip(score, 0, 1))
