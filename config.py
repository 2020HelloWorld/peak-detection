"""config.py —— 色谱峰检测的全局可调参数

所有参数集中在这里，便于：
  * 命令行统一覆盖
  * PyQt5 界面做滑块/数值框
  * 复用同一套参数跑不同谱图
"""

from dataclasses import dataclass, field
from typing import Literal, Tuple


@dataclass
class PreprocessConfig:
    """预处理参数（平滑 + 基线校正）。"""
    # --- 平滑 ---
    # 可选: "savgol" (Savitzky–Golay), "gaussian" (高斯), "moving_avg" (移动平均)
    smooth_method: str = "savgol"
    # 窗口大小（必须为奇数，越大越平滑但也越容易变形）
    smooth_window: int = 15
    # SG 滤波阶数
    sg_polyorder: int = 3
    # 高斯平滑 sigma
    gaussian_sigma: float = 3.0

    # --- 基线校正 (ALS) ---
    # 是否启用基线校正。对"鼓包谱图"（基线漂移）尤其重要
    baseline_enabled: bool = True
    # 平滑度 lambda（越大基线越"硬"，越贴近信号底部）
    als_lambda: float = 1e6
    # 非对称权重 p（越小越贴近信号底部；典型 0.001~0.1）
    als_p: float = 0.01
    # 迭代次数
    als_niter: int = 10


@dataclass
class PeakDetectConfig:
    """峰识别参数。

    对正峰与负峰分别使用独立参数，便于差异化的灵敏度与抗噪。
    """
    # 参考噪声水平，用于自动计算相对峰高阈值
    noise_estimate: float = 0.0

    # --- 负峰检测总开关 ---
    enable_negative: bool = True

    # --- 正峰 ---
    positive_height: float = 0.5          # 最小峰高 (绝对值或相对值)
    positive_height_is_relative: bool = True  # True 表示以 noise_estimate 的倍数
    positive_prominence: float = 0.3      # 最小相对 prominence
    positive_distance: int = 20           # 相邻峰最小间距 (采样点)
    positive_width: int = 3               # 峰最小宽度 (采样点)
    positive_rel_height: float = 0.5      # 计算峰宽时相对峰高比例 (0~1)

    # --- 负峰 ---
    negative_height: float = 0.5
    negative_height_is_relative: bool = True
    negative_prominence: float = 0.3
    negative_distance: int = 20
    negative_width: int = 3
    negative_rel_height: float = 0.5


@dataclass
class FilterConfig:
    """峰质量过滤参数（三级架构第三级）。

    每个规则都有独立开关，阈值可调。通过 PeakQualityFilter 打标 keep。

    【重要】默认阈值是按色谱软件常见信噪比调校的「稳健默认值」，
    直接双击运行（不传命令行）也能得到 5~8 个真实峰（已验证于老师标气数据）。
    """
    # 最小峰高阈值：
    #   - 若 height_is_relative=False → 绝对强度阈值（推荐，和噪声水平解耦）
    #   - 若 height_is_relative=True  → min_peak_height × noise_estimate
    use_min_height: bool = True
    min_peak_height: float = 1.0        # 默认绝对阈值 1.0 mAU（对老师标气得到 8 个真实峰）
    height_is_relative: bool = False    # 默认绝对值模式，避免与噪声估计耦合

    # 最小 prominence（绝对），过滤掉基线慢抖动误检的矮胖峰
    use_min_prominence: bool = True
    min_prominence: float = 0.05        # 相对宽松，保留真小峰

    # 最小面积（梯形面积，单位 (信号)×(x)），过滤尖峰噪声
    use_min_area: bool = True
    min_area: float = 0.05

    # 半高宽上下限（采样点数）
    use_min_width: bool = True
    min_width: float = 0.015            # 极小，几乎只过滤零宽尖刺

    use_max_width: bool = False
    max_width: float = 500.0            # 默认关闭（太宽的峰可能是残余基线）

    # 动态 SNR 最小阈值（由 DNA ⑤ 计算的 PeakWindow.snr —— Height/Local Noise）
    use_min_snr: bool = True            # 默认开启，用 DNA ⑤ 的 SNR 过滤弱峰
    min_snr: float = 3.0                # 常用 3~10（老师标气：3 保留 6 主峰；5 保留 2 极强峰）


@dataclass
class DynamicNoiseConfig:
    """DNA（动态噪声分析）参数。

    为保持和 FilterConfig 一致的"绝对阈值"哲学，默认阈值是基于
    常见色谱信号尺度（mAU 级）调校的「稳健默认值」，
    直接开启即可获得可用的告警与最佳滤波。
    """
    enable: bool = True                 # 总开关

    # ⓪ 峰前噪声门控
    # 只清理高置信度的极窄脉冲；正常宽峰和不确定事件进入后续正式峰检测。
    prefilter_enable: bool = True
    artifact_sigma: float = 8.0         # 相对局部噪声的最小残差倍数
    artifact_slope_sigma: float = 6.0   # 相对局部噪声的最小瞬时斜率倍数
    artifact_max_width: float = 2.5     # 可自动清理的最大半高宽（采样点）
    artifact_median_window: int = 9     # 计算脉冲残差的中值窗口（奇数）
    artifact_padding: int = 1           # 标记/修复区域向左右扩展的采样点数
    protect_min_width: float = 5.0      # 达到该宽度的疑似峰进入保护区
    protect_snr: float = 3.0            # 构建正常峰保护区的最小 prominence/σ
    noise_candidate_floor_snr: float = 0.5  # 搜索可能进入峰检测器的弱波动
    predetection_snr: float = 3.0       # 自适应 SNR 系数的基准值 k0
    adaptive_snr_enable: bool = True    # 使 k 随局部噪声相对水平动态变化
    adaptive_snr_min: float = 2.0       # 低噪声区降低阈值，保留痕量信号
    adaptive_snr_max: float = 6.0       # 高噪声区提高阈值，抑制假峰
    adaptive_snr_log_gain: float = 0.75 # k(x)=k0+gain*log2(σ(x)/σ_ref)

    # ① 局部噪声估计
    window: int = 60                    # 滑动窗口（采样点，推荐 40~80）
    step: int = 30                      # 滑动步长
    hampel_k: int = 5                   # Hampel 中位数半宽
    hampel_tau: float = 3.0             # Hampel 阈值（σ）
    mad_iter: int = 2                   # robust MAD 排除迭代次数

    # ③ 自适应滤波（三段硬阈值窗口映射 —— 按模块③需求）
    #   σ < sigma_low        →  window = window_low  (小窗口, 保细节)
    #   sigma_low ≤ σ < sigma_high  →  window = window_mid  (中窗平衡)
    #   σ ≥ sigma_high       →  window = window_high (大窗口, 强平滑)
    adaptive_filter_enable: bool = True
    savgol_poly: int = 3
    sigma_low: float = 0.05
    sigma_high: float = 0.2
    window_low: int = 11
    window_mid: int = 21
    window_high: int = 31

    # ④ 峰起止点
    edge_walk_enable: bool = True
    edge_slope_frac: float = 0.05       # 相对峰高的 slope 阈值
    edge_snr_floor: float = 2.0         # 边界 SNR 下限
    edge_max_dist: int = 120            # 单向最大扩展距离（采样点）

    # ⑥ 异常检测（严阈值：仅真正尖峰触发，主峰两侧斜坡误判须排除）
    anomaly_enable: bool = True
    spike_sigma: float = 50.0           # Hampel 残差阈值（主峰 Hampel 残差 0.4=250σ，正常尖峰 0.05=30σ）
    drift_sigma: float = 100.0          # CUSUM 漂移阈值（慢速大幅基线漂移）
    drift_min_run: int = 120            # 需连续至少 120 点
    hump_z: float = 25.0                # 高频纹波 RMS 阈值


@dataclass
class AppConfig:
    """应用整体配置。"""
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    peak: PeakDetectConfig = field(default_factory=PeakDetectConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    dna: DynamicNoiseConfig = field(default_factory=DynamicNoiseConfig)

    # --- I/O ---
    # CSV 列名：老师数据里是 "x" 与 "Curvel"
    x_col: str = "x"
    y_col: str = "Curvel"
    # 输出目录
    output_dir: str = "output"
    # 绘图风格
    matplotlib_style: str = "seaborn-v0_8-whitegrid"

    def estimate_noise(self, y) -> float:
        """用 MAD 估计噪声水平，供相对峰高使用。"""
        import numpy as np
        diff = np.diff(y)
        mad = np.median(np.abs(diff - np.median(diff)))
        return 1.4826 * mad  # 正态一致性
