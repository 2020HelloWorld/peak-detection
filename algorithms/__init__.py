"""algorithms/__init__.py

把常用对象集中暴露，main.py / ui.py 直接 ``from algorithms import ...`` 用。
"""

from .preprocess import preprocess
from .peak_detector import detect_all_peaks
from .peak_features import compute_peak_features, assign_polarity
from .peak_filter import PeakQualityFilter
from .noise_analyzer import DynamicNoiseAnalyzer, PeakWindow, AnomalyReport, NoiseStats
from .visualization import plot_baseline, plot_peaks

__all__ = [
    "preprocess",
    "detect_all_peaks",
    "compute_peak_features",
    "assign_polarity",
    "PeakQualityFilter",
    "DynamicNoiseAnalyzer",
    "PeakWindow",
    "AnomalyReport",
    "NoiseStats",
    "plot_baseline",
    "plot_peaks",
]
