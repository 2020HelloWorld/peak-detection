"""visualization.py —— 色谱峰检测可视化

提供：
  * 基线校正对比图（原始/平滑/基线/校正后）
  * 峰标注图（正峰朝上、负峰朝下用不同颜色）
  * 峰参数表热图（可选）

【中文字体】：每次都通过 FontProperties 显式传入，不依赖 rcParams，以避免
在其他模块加载顺序不同时中文显示方块的问题。
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager

from config import AppConfig


# --------- 准备一个真正的 CJK FontProperties（基于字体文件路径）---------
_CJK_FP_CACHE: dict[str, FontProperties | None] = {}


def _cjk_fp(size: float = 10) -> FontProperties | None:
    key = f"{size:.1f}"
    if key in _CJK_FP_CACHE:
        return _CJK_FP_CACHE[key]
    fp = None
    if sys.platform.startswith("win"):
        # 首选微软雅黑
        candidates = [
            ("Microsoft YaHei", None),
            ("SimHei", None),
            ("Microsoft YaHei UI", None),
        ]
        # 再扫描实际字体文件
        for root in [r"C:\Windows\Fonts"]:
            if os.path.isdir(root):
                for fn in os.listdir(root):
                    low = fn.lower()
                    if "msyh" in low or "simhei" in low or "yahei" in low:
                        candidates.append((None, os.path.join(root, fn)))
        for name, fname in candidates:
            try:
                if fname:
                    fp = FontProperties(fname=fname, size=size)
                    break
                if name:
                    fp = FontProperties(family=name, size=size)
                    # 验证字体真实存在
                    if fp.get_file():
                        break
            except Exception:
                continue
    _CJK_FP_CACHE[key] = fp
    return fp


# --------- 绘图函数（所有中文文本显式传 fontproperties）---------


def _style(cfg: AppConfig):
    try:
        plt.style.use(cfg.matplotlib_style)
    except Exception:
        pass


def plot_baseline(x: np.ndarray, y_raw: np.ndarray, y_smooth: np.ndarray,
                  baseline: np.ndarray, y_corrected: np.ndarray,
                  out_path: str, cfg: AppConfig):
    _style(cfg)
    FP, FP_TITLE = _cjk_fp(10), _cjk_fp(13)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)  # 高度 7→8，给 suptitle 留空间

    axes[0].plot(x, y_raw, color="lightgray", lw=1, label="原始信号")
    axes[0].plot(x, y_smooth, color="navy", lw=1.2, label="平滑后")
    axes[0].plot(x, baseline, color="red", lw=1.2, ls="--", label="ALS 基线")
    axes[0].set_ylabel("强度 (mAU)", fontproperties=FP)
    axes[0].set_title("基线校正", fontproperties=FP_TITLE)
    axes[0].legend(loc="best", prop=FP)

    axes[1].plot(x, y_corrected, color="k", lw=1.0, label="基线扣除后")
    axes[1].axhline(0, color="gray", lw=0.8, ls=":")
    axes[1].set_xlabel("时间 / 采样点", fontproperties=FP)
    axes[1].set_ylabel("净强度", fontproperties=FP)
    axes[1].set_title("校正后信号", fontproperties=FP_TITLE)
    axes[1].legend(loc="best", prop=FP)

    # 先 tight_layout，再放 suptitle，最后微调顶部边距
    fig.tight_layout()
    fig.suptitle("基线校正效果", fontproperties=FP_TITLE, y=1.02)
    fig.subplots_adjust(top=0.93)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_peaks(x: np.ndarray, y_corrected: np.ndarray,
               features: list[dict],
               out_path: str,
               cfg: AppConfig,
               title: str = "色谱峰检测结果",
               artifact_events: list | None = None):
    _style(cfg)
    FP, FP_TITLE, FP_ANNO = _cjk_fp(10), _cjk_fp(13), _cjk_fp(7)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(x, y_corrected, color="k", lw=0.9, label="信号")
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    for i, event in enumerate(artifact_events or []):
        ax.axvspan(event.x_start, event.x_end, color="#ff6b6b", alpha=0.18,
                   label="峰前已排除波动" if i == 0 else None)

    if not features:
        ax.set_title(f"{title}  •  未识别到峰", fontproperties=FP_TITLE)
    else:
        pos_feats = [f for f in features if f["polarity"] == "positive"]
        neg_feats = [f for f in features if f["polarity"] == "negative"]
        has_both = bool(pos_feats) and bool(neg_feats)

        for i, f in enumerate(pos_feats):
            lbl = "正峰" if i == 0 and has_both else ("positive" if i == 0 else None)
            ax.plot(f["x_position"], f["height"], "v", color="tab:red", ms=9, label=lbl)
            ax.hlines(
                f["height"] * 0.5,
                f["width_left_x"], f["width_right_x"],
                colors="tab:red", ls="--", lw=0.8,
            )
            ax.annotate(
                f"#{f['peak_index']}\nA={f['area']:.1f}",
                (f["x_position"], f["height"]),
                xytext=(0, 12), textcoords="offset points",
                fontsize=7, ha="center", fontproperties=FP_ANNO,
            )

        for i, f in enumerate(neg_feats):
            h = f["height"]
            lbl = "负峰" if i == 0 and has_both else ("negative" if i == 0 else None)
            ax.plot(f["x_position"], h, "^", color="tab:blue", ms=9, label=lbl)
            ax.hlines(
                h * 0.5,
                f["width_left_x"], f["width_right_x"],
                colors="tab:blue", ls="--", lw=0.8,
            )
            ax.annotate(
                f"#{f['peak_index']}\nA={f['area']:.1f}",
                (f["x_position"], h),
                xytext=(0, -18), textcoords="offset points",
                fontsize=7, ha="center", fontproperties=FP_ANNO,
            )

        pos_n = len(pos_feats)
        neg_n = len(neg_feats)
        ax.set_title(f"{title}  •  共 {len(features)} 峰 (正 {pos_n}, 负 {neg_n})",
                     fontproperties=FP_TITLE)

    ax.set_xlabel("时间 / 采样点", fontproperties=FP)
    ax.set_ylabel("净强度", fontproperties=FP)
    ax.legend(loc="best", prop=FP)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
