"""peak_filter.py —— 色谱峰质量过滤模块（三级架构的第三级）

设计原则：
  1. 本模块只负责"标记"（keep=True/False），不删除数据——
     所有候选峰一直保留在 features 列表中，便于用户回溯查看被过滤掉的峰。
  2. 每个过滤器单独可开关、可配置阈值，便于精细调参。
  3. 过滤顺序：通常先 height/prominence（强度类），再 shape（面积/宽度类）。

典型调用顺序（由 main.py / ui.py 完成）：
    1. PeakDetector.detect_all_peaks(...)                          # 第一级：候选峰
    2. PeakFeatureExtractor.compute_peak_features(...)             # 第二级：特征计算
    3. PeakQualityFilter(...) .filter(features) -> List[dict]      # 第三级：质量过滤

每个过滤后的峰会得到：
    - "keep": bool
    - "rejection_reasons": list[str]   # 不通过的原因（仅 keep=False 时有内容）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from config import FilterConfig


class PeakQualityFilter:
    """峰质量过滤器。

    用法：
        filt = PeakQualityFilter(cfg, noise_sigma=0.0016)
        tagged = filt.filter(features)   # features 是 peak_features.py 的输出
        kept   = [f for f in tagged if f["keep"]]
    """

    def __init__(self, cfg: FilterConfig, noise_sigma: float = 0.0,
                 peak_windows: list | None = None):
        self.cfg = cfg
        self.sigma = max(float(noise_sigma), 1e-12)
        # DNA ⑤ 的 PeakWindow 列表（可选）；用来给 feature 补 local_noise / snr
        self._peak_windows = peak_windows or []
        # 按 apex_idx 索引的 PeakWindow 字典，方便后续查 snr
        self._pw_by_apex = {pw.apex_idx: pw for pw in self._peak_windows}

    # -------- 用 DNA PeakWindow 信息增强 features 列表 --------
    @staticmethod
    def enrich_with_peak_windows(features: list[dict],
                                 peak_windows: list) -> list[dict]:
        """为每个 feature 补上 DNA ⑤ 计算的 local_noise / snr / start_idx / end_idx。

        返回新列表（不修改原 features）。这样后续 PeakQualityFilter 的
        _check_one 可以读到 snr 字段进行过滤。
        """
        pw_by_apex = {pw.apex_idx: pw for pw in peak_windows}
        out: list[dict] = []
        for f in features:
            d = dict(f)
            pw = pw_by_apex.get(int(d.get("peak_index", -1)))
            if pw is not None:
                d["local_noise"] = float(pw.local_noise)
                d["snr"] = float(pw.snr)
                d["peak_start_idx"] = int(pw.start_idx)
                d["peak_end_idx"] = int(pw.end_idx)
                d["flatness"] = float(pw.flatness)
            else:
                d["local_noise"] = None
                d["snr"] = None
                d["peak_start_idx"] = None
                d["peak_end_idx"] = None
                d["flatness"] = None
            out.append(d)
        return out

    @staticmethod
    def enrich_with_noise_profile(features: list[dict],
                                  sigma_local: np.ndarray,
                                  artifact_mask: np.ndarray | None = None
                                  ) -> list[dict]:
        """按正式检测峰顶位置写入局部噪声、动态 SNR 和门控标记。

        与粗检测 PeakWindow 按顶点精确匹配不同，此方法直接使用最终峰的
        peak_index，因此不会因为两次检测顶点相差几个采样点而丢失 SNR。
        """
        sigma = np.asarray(sigma_local, dtype=float)
        mask = (np.asarray(artifact_mask, dtype=bool)
                if artifact_mask is not None else None)
        out: list[dict] = []
        for feature in features:
            item = dict(feature)
            idx = int(item.get("peak_index", -1))
            if 0 <= idx < len(sigma):
                local_noise = max(float(sigma[idx]), 1e-12)
                item["local_noise"] = local_noise
                item["snr"] = abs(float(item.get("height", 0.0))) / local_noise
                item["artifact_masked"] = bool(mask[idx]) if mask is not None else False
            else:
                item["local_noise"] = None
                item["snr"] = None
                item["artifact_masked"] = None
            out.append(item)
        return out

    # -------- 单峰过滤规则（返回未通过的规则名列表） --------
    def _check_one(self, f: dict) -> List[str]:
        reasons: List[str] = []

        # 峰前噪声门控的排除标记（正常情况下该类顶点不会进入正式候选集）。
        if f.get("artifact_masked") is True:
            reasons.append("峰顶位于峰前已排除波动区")

        # 1) 绝对峰高阈值（或相对噪声倍数）
        h = float(f.get("height", 0.0))
        if self.cfg.height_is_relative:
            h_abs = h                     # 已经是绝对高度
            thr = self.cfg.min_peak_height * self.sigma
        else:
            h_abs = h
            thr = self.cfg.min_peak_height
        if self.cfg.use_min_height and abs(h_abs) < thr:
            reasons.append(f"|height|={abs(h_abs):.4g} < thr={thr:.4g}")

        # 2) 最小 prominence
        prom = float(f.get("prominence") or 0.0)
        if self.cfg.use_min_prominence and prom < self.cfg.min_prominence:
            reasons.append(f"prominence={prom:.4g} < thr={self.cfg.min_prominence:.4g}")

        # 3) 最小面积（绝对值）
        area = float(f.get("area") or 0.0)
        if self.cfg.use_min_area and abs(area) < self.cfg.min_area:
            reasons.append(f"|area|={abs(area):.4g} < thr={self.cfg.min_area:.4g}")

        # 4) 最小半高宽
        w = float(f.get("width") or 0.0)
        if self.cfg.use_min_width and w < self.cfg.min_width:
            reasons.append(f"width={w:.4g} < thr={self.cfg.min_width:.4g}")

        # 5) 最大半高宽（防误把宽鼓包当峰）
        if self.cfg.use_max_width and w > self.cfg.max_width:
            reasons.append(f"width={w:.4g} > max={self.cfg.max_width:.4g}")

        # 6) 动态 SNR 最小阈值（DNA ⑤ 计算的 Height / Local Noise）
        snr_val = f.get("snr")
        if self.cfg.use_min_snr and snr_val is not None:
            if float(snr_val) < self.cfg.min_snr:
                reasons.append(f"SNR={snr_val:.4g} < thr={self.cfg.min_snr:.4g}")

        return reasons

    # -------- 主入口 --------
    def filter(self, features: List[dict]) -> List[dict]:
        """对 features 列表里每一条打标 keep / rejection_reasons。

        返回的是 **新列表**（每个元素是原 dict 的浅拷贝打标后的新 dict），
        不修改原列表（避免污染上游）。
        """
        out: List[dict] = []
        for f in features:
            reasons = self._check_one(f)
            d = dict(f)
            d["keep"] = len(reasons) == 0
            d["rejection_reasons"] = reasons
            out.append(d)
        return out

    def summary(self, features: List[dict]) -> dict:
        """运行一次 filter 并返回统计信息（无需保存结果）。"""
        tagged = self.filter(features)
        kept = sum(1 for f in tagged if f["keep"])
        reasons: dict[str, int] = {}
        for f in tagged:
            if not f["keep"]:
                for r in f["rejection_reasons"]:
                    reasons[r] = reasons.get(r, 0) + 1
        return {
            "total": len(tagged),
            "keep": kept,
            "reject": len(tagged) - kept,
            "reject_reasons": reasons,
        }
