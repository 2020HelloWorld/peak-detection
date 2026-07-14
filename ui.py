"""ui.py —— PyQt5 图形界面

功能：
  * 选择 CSV 文件
  * 调整预处理 / 正峰 / 负峰参数（滑块 + 数值框）
  * 一键运行，显示基线图与峰标注图
  * 峰参数表显示在表格中，可导出 Excel

依赖：PyQt5, matplotlib（Qt5Agg 后端）
"""

from __future__ import annotations

import os
import sys

# 让 matplotlib 使用 Qt5 后端
import matplotlib
matplotlib.use("Qt5Agg")

# ---- 全局中文字体：所有 pyplot 绘图中都生效 ----
# 注意：必须把中文字体放最前面，否则 matplotlib 按列表顺序匹配到西文字体（DejaVu Sans）就停了
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "Microsoft YaHei UI",
    "SimHei", "PingFang SC", "Heiti TC", "Arial Unicode MS",
    "DejaVu Sans",   # fallback
]
matplotlib.rcParams["axes.unicode_minus"] = False
# 字体缓存可能让上面设置不立即刷新
try:
    import matplotlib.font_manager as fm
    fm._load_fontmanager(try_read_cache=False)
except Exception:
    pass

# 准备一个 FontProperties 对象，在每次绘制中文文本时显式传入——100% 避免方块
from matplotlib.font_manager import FontProperties
try:
    _CJK_FONT_PATH = next(
        f.fname for f in fm.fontManager.ttflist
        if "Microsoft YaHei" in f.name and "UI" not in f.name and "Light" not in f.name
    )
except (StopIteration, Exception):
    _CJK_FONT_PATH = None


def _fp(size: float = 10) -> FontProperties | None:
    if _CJK_FONT_PATH:
        return FontProperties(fname=_CJK_FONT_PATH, size=size)
    return None

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavToolbar

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QLabel, QSlider, QSpinBox, QDoubleSpinBox,
    QGroupBox, QFormLayout, QTabWidget, QTableWidget, QTableWidgetItem,
    QMessageBox, QSplitter, QCheckBox, QComboBox, QStatusBar,
    QListWidget, QListWidgetItem, QHeaderView, QAbstractItemView,
)

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import AppConfig
from algorithms import (
    preprocess,
    detect_all_peaks,
    compute_peak_features,
    assign_polarity,
)


class PeakTable(QTableWidget):
    """峰参数表（含 keep 列，显示过滤结果）。"""

    HEADERS = [
        "峰序号(索引)", "峰位(x)", "峰高", "prominence",
        "半高宽", "峰左(x)", "峰右(x)", "面积", "极性",
        "保留", "过滤原因",
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(len(self.HEADERS))
        self.setHorizontalHeaderLabels(self.HEADERS)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setFont(QFont("Consolas", 9))

    def load_features(self, features):
        self.setRowCount(len(features))
        for r, f in enumerate(features):
            keep = f.get("keep", True)
            reasons = ", ".join(f.get("rejection_reasons", []))
            vals = [
                f["peak_index"], f["x_position"], f["height"], f.get("prominence"),
                f["width"], f["width_left_x"], f["width_right_x"], f["area"],
                f["polarity"],
                "✓" if keep else "✗",
                reasons,
            ]
            for c, v in enumerate(vals):
                if v is None:
                    s = ""
                elif isinstance(v, float):
                    s = f"{v:.6g}"
                else:
                    s = str(v)
                item = QTableWidgetItem(s)
                # 被过滤掉的行用浅红底色
                if not keep:
                    item.setBackground(QColor(255, 220, 220))
                self.setItem(r, c, item)
        self.resizeColumnsToContents()


# ========== 对照组控件 ==========

class ComparisonSummaryTable(QTableWidget):
    """对照统计汇总表（含过滤后的保留数）。双击行打开输出目录。"""
    HEADERS = [
        "实验名", "候选数", "保留数", "过滤数",
        "正峰数", "负峰数", "中位峰高", "总面积", "输出",
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(len(self.HEADERS))
        self.setHorizontalHeaderLabels(self.HEADERS)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setFont(QFont("Consolas", 9))
        self.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        self._rows = []

    def load_rows(self, rows):
        self._rows = rows
        self.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, h in enumerate(self.HEADERS):
                self.setItem(r, c, QTableWidgetItem(str(row.get(h, ""))))

    def mouseDoubleClickEvent(self, event):
        idx = self.indexAt(event.pos())
        if idx.isValid() and idx.row() < len(self._rows):
            path = self._rows[idx.row()].get("输出")
            if path and os.path.isdir(path):
                os.startfile(path)
        super().mouseDoubleClickEvent(event)


class ExperimentEditor(QWidget):
    """单组实验参数的控件。勾选启用。"""

    def __init__(self, parent=None, name: str = "基线"):
        super().__init__(parent)
        self._build(name)

    def _build(self, name: str):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(8)

        self.cb_enable = QCheckBox()
        self.cb_enable.setChecked(True)
        layout.addWidget(self.cb_enable)

        self.txt_name = QComboBox()
        self.txt_name.setEditable(True)
        self.txt_name.setFixedWidth(110)
        self.txt_name.addItems(["基线", "宽松", "适中", "严格", "高阈"])
        self.txt_name.setCurrentText(name)
        layout.addWidget(QLabel("名"))
        layout.addWidget(self.txt_name)

        self.spin_h = QDoubleSpinBox()
        self.spin_h.setRange(0, 1e6); self.spin_h.setDecimals(2)
        self.spin_h.setValue(3); self.spin_h.setFixedWidth(70)
        layout.addWidget(QLabel("h×"))
        layout.addWidget(self.spin_h)

        self.spin_prom = QDoubleSpinBox()
        self.spin_prom.setRange(0, 1e6); self.spin_prom.setDecimals(2)
        self.spin_prom.setValue(2); self.spin_prom.setFixedWidth(70)
        layout.addWidget(QLabel("prom"))
        layout.addWidget(self.spin_prom)

        self.spin_dist = QSpinBox()
        self.spin_dist.setRange(1, 5000); self.spin_dist.setValue(20)
        self.spin_dist.setFixedWidth(60)
        layout.addWidget(QLabel("dist"))
        layout.addWidget(self.spin_dist)

        self.spin_w = QSpinBox()
        self.spin_w.setRange(1, 5000); self.spin_w.setValue(3)
        self.spin_w.setFixedWidth(60)
        layout.addWidget(QLabel("wd"))
        layout.addWidget(self.spin_w)

        self.cb_neg = QCheckBox("含负峰")
        self.cb_neg.setChecked(True)
        layout.addWidget(self.cb_neg)

    def get_setting(self) -> dict:
        return {
            "enable": self.cb_enable.isChecked(),
            "name": self.txt_name.currentText().strip() or "未命名",
            "enable_negative": self.cb_neg.isChecked(),
            "pos_height": self.spin_h.value(),
            "pos_prom": self.spin_prom.value(),
            "pos_dist": self.spin_dist.value(),
            "pos_width": self.spin_w.value(),
            "neg_height": self.spin_h.value(),
            "neg_prom": self.spin_prom.value(),
            "neg_dist": self.spin_dist.value(),
            "neg_width": self.spin_w.value(),
        }


def _safe_name(s: str) -> str:
    """把实验名转为安全文件名。"""
    import re
    return re.sub(r'[\\/:*?"<>|\s]+', '_', s) or "exp"


def _summarize_row(name, features, out_subdir, enable_negative) -> dict:
    """一行对照表统计：全部候选数 / keep 数 / 正/负 / 中位峰高 / 总面积。"""
    n_all = len(features)
    n_keep = sum(1 for f in features if f.get("keep", True))
    kept = [f for f in features if f.get("keep", True)]
    n_pos = sum(1 for f in kept if f["polarity"] == "positive")
    n_neg = sum(1 for f in kept if f["polarity"] == "negative")
    heights = [abs(f["height"]) for f in kept]
    med_h = float(np.median(heights)) if heights else 0.0
    total_area = float(sum(f["area"] for f in kept))
    return {
        "实验名": name,
        "候选数": n_all,
        "保留数": n_keep,
        "过滤数": n_all - n_keep,
        "正峰数": n_pos,
        "负峰数": n_neg,
        "中位峰高": f"{med_h:.4g}" if heights else "-",
        "总面积": f"{total_area:.4g}",
        "输出": out_subdir,
    }


def _run_one_in_memory(x, y, cfg: AppConfig):
    """跑一次检测，仅返回结果，不写文件。"""
    y_smooth, baseline, y_corrected = preprocess(x, y, cfg.preprocess)
    noise = cfg.estimate_noise(y_corrected)
    det = detect_all_peaks(x, y_corrected, cfg.peak, noise=noise)

    features = []
    if len(det["positive"]["peaks"]):
        fp = compute_peak_features(
            x, y_corrected, det["positive"]["peaks"],
            det["positive"]["properties"],
            rel_height=cfg.peak.positive_rel_height,
        )
        assign_polarity(fp, [False] * len(fp))
        features.extend(fp)
    if cfg.peak.enable_negative and len(det["negative"]["peaks"]):
        y_inv = -y_corrected
        fn = compute_peak_features(
            x, y_inv, det["negative"]["peaks"],
            det["negative"]["properties"],
            rel_height=cfg.peak.negative_rel_height,
        )
        for f in fn:
            f["height"] = -f["height"]
            f["area"] = -f["area"]
        assign_polarity(fn, [True] * len(fn))
        features.extend(fn)
    features = sorted(features, key=lambda f: f["x_position"])
    return y_smooth, baseline, y_corrected, features, det, noise


def _save_one(x, y, y_smooth, baseline, y_corrected, features,
              cfg: AppConfig, out_subdir: str):
    """保存一份 PNG + Excel 到 out_subdir。

    PNG 只画 keep=True 的峰；Excel 包含全部候选峰 + keep/过滤原因列。
    """
    from algorithms import plot_baseline, plot_peaks
    tag = os.path.basename(out_subdir)
    os.makedirs(out_subdir, exist_ok=True)
    kept = [f for f in features if f.get("keep", True)]
    plot_baseline(x, y, y_smooth, baseline, y_corrected,
                  os.path.join(out_subdir, f"baseline_{tag}.png"), cfg)
    plot_peaks(x, y_corrected, kept,
               os.path.join(out_subdir, f"result_{tag}.png"),
               cfg, title=f"峰检测 · {tag} （保留 {len(kept)}/{len(features)}）")
    df = pd.DataFrame(features)
    if len(df):
        df = df.rename(columns={
            "peak_index": "峰序号(索引)", "x_position": "峰位(x)",
            "height": "峰高", "prominence": "相对 prominence",
            "width": "半高宽", "width_left_x": "峰左(x)",
            "width_right_x": "峰右(x)", "area": "面积(梯形)",
            "polarity": "极性", "keep": "保留",
            "rejection_reasons": "过滤原因",
        })
    df.to_excel(os.path.join(out_subdir, f"peaks_{tag}.xlsx"), index=False)


class ComparisonPanel(QWidget):
    """对照组输入面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._editors: list[ExperimentEditor] = []
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("<b>多组参数对照组</b>"))
        hdr.addStretch()
        btn_add = QPushButton("+")
        btn_add.setFixedSize(24, 24)
        btn_add.clicked.connect(self.add_experiment)
        btn_del = QPushButton("-")
        btn_del.setFixedSize(24, 24)
        btn_del.clicked.connect(self.pop_experiment)
        hdr.addWidget(btn_add)
        hdr.addWidget(btn_del)
        root.addLayout(hdr)

        self.list_widget = QListWidget()
        self.list_widget.setMaximumHeight(280)
        self.list_widget.setSpacing(2)
        root.addWidget(self.list_widget)

        for n in ["基线", "宽松", "适中", "严格", "高阈"]:
            self.add_experiment(n)

        tip = QLabel(
            "每个实验独立跑一次峰检测，输出到 output/<run_tag>/<实验名>/，"
            "在「对照统计」汇总。双击表行「输出」打开目录。")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#777; font-size:11px;")
        root.addWidget(tip)
        root.addStretch()

    def add_experiment(self, name: str = "新建"):
        ed = ExperimentEditor(name=name)
        self._editors.append(ed)
        item = QListWidgetItem()
        self.list_widget.addItem(item)
        item.setSizeHint(ed.sizeHint())
        self.list_widget.setItemWidget(item, ed)

    def pop_experiment(self):
        if not self._editors:
            return
        row = self.list_widget.currentRow()
        if row < 0:
            row = self.list_widget.count() - 1
        self.list_widget.takeItem(row)
        self._editors.pop(row)

    def experiments(self) -> list[dict]:
        return [e.get_setting() for e in self._editors if e.get_setting()["enable"]]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("色谱峰检测工具")
        self.resize(1300, 800)

        self.cfg = AppConfig()
        self.x = None
        self.y = None
        self.features = []
        self.y_smooth = None
        self.baseline = None
        self.y_corrected = None

        self._build_ui()

    # ---------- UI ----------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # 左侧：参数面板
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left.setFixedWidth(380)

        # 文件选择
        file_box = QGroupBox("数据")
        fl = QHBoxLayout(file_box)
        self.btn_open = QPushButton("打开 CSV…")
        self.btn_open.clicked.connect(self.on_open)
        self.lbl_file = QLabel("(未选择)")
        self.lbl_file.setWordWrap(True)
        fl.addWidget(self.btn_open)
        fl.addWidget(self.lbl_file, 1)
        left_layout.addWidget(file_box)

        # 预处理参数
        pre_box = QGroupBox("预处理")
        pre_form = QFormLayout(pre_box)
        self.cb_baseline = QCheckBox("启用 ALS 基线校正")
        self.cb_baseline.setChecked(True)
        pre_form.addRow(self.cb_baseline)

        self.cmb_smooth = QComboBox()
        self.cmb_smooth.addItems(["savgol", "gaussian", "moving_avg"])
        pre_form.addRow("平滑方法", self.cmb_smooth)

        self.spin_win = QSpinBox(); self.spin_win.setRange(3, 201); self.spin_win.setSingleStep(2)
        self.spin_win.setValue(15)
        pre_form.addRow("平滑窗口(奇)", self.spin_win)

        self.spin_lam = QDoubleSpinBox(); self.spin_lam.setRange(1, 1e9)
        self.spin_lam.setDecimals(0); self.spin_lam.setValue(1e6)
        pre_form.addRow("ALS λ", self.spin_lam)

        self.spin_als_p = QDoubleSpinBox(); self.spin_als_p.setRange(0.001, 0.5)
        self.spin_als_p.setDecimals(3); self.spin_als_p.setSingleStep(0.01)
        self.spin_als_p.setValue(0.01)
        pre_form.addRow("ALS p", self.spin_als_p)
        left_layout.addWidget(pre_box)

        # 正峰参数
        pos_box = QGroupBox("正峰")
        pos_form = QFormLayout(pos_box)
        self.spin_pos_h = QDoubleSpinBox(); self.spin_pos_h.setRange(0, 1e6)
        self.spin_pos_h.setDecimals(4); self.spin_pos_h.setValue(0.5)
        pos_form.addRow("最小峰高(×噪声)", self.spin_pos_h)
        self.spin_pos_prom = QDoubleSpinBox(); self.spin_pos_prom.setRange(0, 1e6)
        self.spin_pos_prom.setDecimals(4); self.spin_pos_prom.setValue(0.3)
        pos_form.addRow("最小 prominence", self.spin_pos_prom)
        self.spin_pos_dist = QSpinBox(); self.spin_pos_dist.setRange(1, 10000)
        self.spin_pos_dist.setValue(20)
        pos_form.addRow("最小间距(点)", self.spin_pos_dist)
        self.spin_pos_w = QSpinBox(); self.spin_pos_w.setRange(1, 10000)
        self.spin_pos_w.setValue(3)
        pos_form.addRow("最小宽度(点)", self.spin_pos_w)
        left_layout.addWidget(pos_box)

        # 负峰参数
        neg_box = QGroupBox("第二级：候选峰检测 · 负峰")
        neg_form = QFormLayout(neg_box)
        self.cb_enable_negative = QCheckBox("启用负峰检测")
        self.cb_enable_negative.setChecked(True)
        self.cb_enable_negative.toggled.connect(self._refresh_neg_enabled)
        neg_form.addRow(self.cb_enable_negative)
        self.spin_neg_h = QDoubleSpinBox(); self.spin_neg_h.setRange(0, 1e6)
        self.spin_neg_h.setDecimals(4); self.spin_neg_h.setValue(0.5)
        neg_form.addRow("最小峰高(×噪声)", self.spin_neg_h)
        self.spin_neg_prom = QDoubleSpinBox(); self.spin_neg_prom.setRange(0, 1e6)
        self.spin_neg_prom.setDecimals(4); self.spin_neg_prom.setValue(0.3)
        neg_form.addRow("最小 prominence", self.spin_neg_prom)
        self.spin_neg_dist = QSpinBox(); self.spin_neg_dist.setRange(1, 10000)
        self.spin_neg_dist.setValue(20)
        neg_form.addRow("最小间距(点)", self.spin_neg_dist)
        self.spin_neg_w = QSpinBox(); self.spin_neg_w.setRange(1, 10000)
        self.spin_neg_w.setValue(3)
        neg_form.addRow("最小宽度(点)", self.spin_neg_w)
        left_layout.addWidget(neg_box)

        # ---- 第三级：峰质量过滤 ----
        filt_box = QGroupBox("第三级：峰质量过滤（过滤假峰，只打标 keep）")
        filt_form = QFormLayout(filt_box)
        self.cb_f_h = QCheckBox("启用 峰高过滤")
        self.cb_f_h.setChecked(True)
        self.spin_f_h = QDoubleSpinBox(); self.spin_f_h.setRange(0, 1e6)
        self.spin_f_h.setDecimals(2); self.spin_f_h.setValue(1.0)
        filt_form.addRow(self.cb_f_h, self.spin_f_h)
        filt_form.addRow(QLabel("(最小峰高，绝对强度，默认 1.0 mAU)"))

        self.cb_f_prom = QCheckBox("启用 prominence 过滤")
        self.cb_f_prom.setChecked(True)
        self.spin_f_prom = QDoubleSpinBox(); self.spin_f_prom.setRange(0, 1e6)
        self.spin_f_prom.setDecimals(2); self.spin_f_prom.setValue(0.05)
        filt_form.addRow(self.cb_f_prom, self.spin_f_prom)
        filt_form.addRow(QLabel("(绝对 prominence 阈值，默认 0.05)"))

        self.cb_f_area = QCheckBox("启用面积过滤")
        self.cb_f_area.setChecked(True)
        self.spin_f_area = QDoubleSpinBox(); self.spin_f_area.setRange(0, 1e9)
        self.spin_f_area.setDecimals(2); self.spin_f_area.setValue(0.05)
        filt_form.addRow(self.cb_f_area, self.spin_f_area)
        filt_form.addRow(QLabel("(最小梯形面积，默认 0.05，信号×x)"))

        # SNR 过滤（DNA ⑤ 联动：Height / Local Noise）
        self.cb_f_snr = QCheckBox("启用 SNR 过滤 (DNA ⑤)")
        self.cb_f_snr.setChecked(False)         # 默认关：老师先查 SNR 分布再决定
        self.spin_f_snr = QDoubleSpinBox()
        self.spin_f_snr.setRange(0.0, 1000.0)
        self.spin_f_snr.setDecimals(1)
        self.spin_f_snr.setValue(3.0)
        filt_form.addRow(self.cb_f_snr, self.spin_f_snr)
        filt_form.addRow(QLabel("(DNA ⑤ Height/Local Noise 阈值，默认 3.0)"))

        self.cb_f_w = QCheckBox("启用半高宽过滤")
        self.cb_f_w.setChecked(True)
        self.spin_f_w = QDoubleSpinBox(); self.spin_f_w.setRange(0, 1e6)
        self.spin_f_w.setDecimals(3); self.spin_f_w.setValue(0.015)
        filt_form.addRow(self.cb_f_w, self.spin_f_w)
        filt_form.addRow(QLabel("(最小半高宽，默认 0.015 采样点)"))

        left_layout.addWidget(filt_box)

        # ---- DNA：动态噪声分析 ----
        dna_box = QGroupBox("DNA：动态噪声分析（局部噪声 + 异常告警）")
        dna_form = QFormLayout(dna_box)
        self.cb_dna_enable = QCheckBox("启用 DNA")
        self.cb_dna_enable.setChecked(True)
        dna_form.addRow(self.cb_dna_enable)

        self.spin_dna_window = QSpinBox(); self.spin_dna_window.setRange(20, 600)
        self.spin_dna_window.setValue(60)
        self.spin_dna_window.setSuffix(" 采样点")
        dna_form.addRow(QLabel("局部噪声窗宽"), self.spin_dna_window)

        self.spin_dna_step = QSpinBox(); self.spin_dna_step.setRange(10, 300)
        self.spin_dna_step.setValue(30)
        self.spin_dna_step.setSuffix(" 采样点")
        dna_form.addRow(QLabel("滑动步长"), self.spin_dna_step)

        self.cb_dna_adapt = QCheckBox()
        self.cb_dna_adapt.setChecked(True)
        dna_form.addRow(QLabel("自适应滤波"), self.cb_dna_adapt)

        self.cb_dna_anomaly = QCheckBox()
        self.cb_dna_anomaly.setChecked(True)
        dna_form.addRow(QLabel("异常检测"), self.cb_dna_anomaly)

        left_layout.addWidget(dna_box)

        # 运行按钮
        self.btn_run = QPushButton("运行检测")
        self.btn_run.setStyleSheet("QPushButton{background:#2d7; color:white; padding:8px; font-weight:bold;}")
        self.btn_run.clicked.connect(self.on_run)
        left_layout.addWidget(self.btn_run)

        self.btn_export = QPushButton("导出 Excel")
        self.btn_export.clicked.connect(self.on_export)
        self.btn_export.setEnabled(False)
        left_layout.addWidget(self.btn_export)

        left_layout.addStretch()

        # 右侧：图像 + 表格
        right = QTabWidget()
        self.fig_baseline, self.ax_baseline = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
        self.canvas_baseline = FigureCanvas(self.fig_baseline)
        self.tab_baseline = QWidget()
        bl = QVBoxLayout(self.tab_baseline)
        bl.addWidget(NavToolbar(self.canvas_baseline, self))
        bl.addWidget(self.canvas_baseline)
        right.addTab(self.tab_baseline, "基线校正")

        self.fig_peaks, self.ax_peaks = plt.subplots(figsize=(8, 5))
        self.canvas_peaks = FigureCanvas(self.fig_peaks)
        self.tab_peaks = QWidget()
        pl = QVBoxLayout(self.tab_peaks)
        pl.addWidget(NavToolbar(self.canvas_peaks, self))
        pl.addWidget(self.canvas_peaks)
        right.addTab(self.tab_peaks, "峰标注")

        self.tab_table = PeakTable()
        right.addTab(self.tab_table, "主参数峰表")

        # DNA 噪声分析 tab
        self.fig_noise, self.ax_noise = plt.subplots(figsize=(8, 5))
        self.canvas_noise = FigureCanvas(self.fig_noise)
        self.tab_noise = QWidget()
        nl = QVBoxLayout(self.tab_noise)
        nl.addWidget(NavToolbar(self.canvas_noise, self))
        nl.addWidget(self.canvas_noise)
        right.addTab(self.tab_noise, "噪声分析")

        # 多组参数对照（输入）
        tab_comp = QWidget()
        comp_layout = QHBoxLayout(tab_comp)
        comp_layout.setContentsMargins(0, 0, 0, 0)
        self.comparison = ComparisonPanel()
        comp_layout.addWidget(self.comparison, 3)

        side_actions = QVBoxLayout()
        self.btn_run_comp = QPushButton("一键跑所有实验")
        self.btn_run_comp.setStyleSheet(
            "QPushButton{background:#46c; color:white; padding:10px; font-weight:bold;}")
        self.btn_run_comp.clicked.connect(self.on_run_comparison)
        side_actions.addWidget(self.btn_run_comp)
        side_actions.addWidget(QLabel("双击对照表行「输出」打开目录。"))
        side_actions.addWidget(QLabel(""))
        side_actions.addWidget(QLabel("小窍门：先把主参数调满意。"))
        side_actions.addWidget(QLabel("再添加 3~5 组不同的 (h×、prom)"))
        side_actions.addWidget(QLabel("对照看稳定被检出的真峰与随"))
        side_actions.addWidget(QLabel("参数漂移的假峰。"))
        side_actions.addStretch()
        comp_layout.addLayout(side_actions, 1)
        right.addTab(tab_comp, "多组参数对照（输入）")

        # 对照统计汇总
        self.tab_comp_summary = ComparisonSummaryTable()
        right.addTab(self.tab_comp_summary, "对照统计")

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([380, 1050])
        root.addWidget(splitter)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("就绪。请先打开 CSV 文件。")

    # ---------- 槽 ----------
    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 CSV 文件", "", "CSV 文件 (*.csv);;所有文件 (*)")
        if not path:
            return
        try:
            df = pd.read_csv(path, sep=None, engine="python")
            df.columns = [c.strip().lstrip("﻿") for c in df.columns]
            if self.cfg.x_col not in df.columns or self.cfg.y_col not in df.columns:
                QMessageBox.warning(self, "列名错误",
                                    f"未找到列 {self.cfg.x_col!r} / {self.cfg.y_col!r}\n"
                                    f"实际列名: {list(df.columns)}")
                return
            self.x = df[self.cfg.x_col].to_numpy(dtype=float)
            self.y = df[self.cfg.y_col].to_numpy(dtype=float)
            self.lbl_file.setText(os.path.basename(path))
            self.statusBar().showMessage(f"已加载 {len(self.x):,} 个采样点")
        except Exception as e:
            QMessageBox.critical(self, "读取失败", str(e))

    def _sync_cfg(self):
        """把界面上的控件值同步到 self.cfg。"""
        c = self.cfg
        c.preprocess.baseline_enabled = self.cb_baseline.isChecked()
        c.preprocess.smooth_method = self.cmb_smooth.currentText()
        c.preprocess.smooth_window = self.spin_win.value()
        c.preprocess.als_lambda = self.spin_lam.value()
        c.preprocess.als_p = self.spin_als_p.value()

        # 关键！负峰总开关——必须同步
        c.peak.enable_negative = self.cb_enable_negative.isChecked()

        c.peak.positive_height = self.spin_pos_h.value()
        c.peak.positive_prominence = self.spin_pos_prom.value()
        c.peak.positive_distance = self.spin_pos_dist.value()
        c.peak.positive_width = self.spin_pos_w.value()

        c.peak.negative_height = self.spin_neg_h.value()
        c.peak.negative_prominence = self.spin_neg_prom.value()
        c.peak.negative_distance = self.spin_neg_dist.value()
        c.peak.negative_width = self.spin_neg_w.value()

        c.peak.enable_negative = self.cb_enable_negative.isChecked()

        # 第三级：过滤配置
        c.filter.use_min_height = self.cb_f_h.isChecked()
        c.filter.min_peak_height = self.spin_f_h.value()
        c.filter.height_is_relative = False    # UI 默认用绝对阈值
        c.filter.use_min_prominence = self.cb_f_prom.isChecked()
        c.filter.min_prominence = self.spin_f_prom.value()
        c.filter.use_min_area = self.cb_f_area.isChecked()
        c.filter.min_area = self.spin_f_area.value()
        c.filter.use_min_width = self.cb_f_w.isChecked()
        c.filter.min_width = self.spin_f_w.value()
        c.filter.use_max_width = False

        # DNA ⑤ SNR 过滤
        c.filter.use_min_snr = self.cb_f_snr.isChecked()
        c.filter.min_snr = self.spin_f_snr.value()

        # DNA 配置
        c.dna.enable = self.cb_dna_enable.isChecked()
        c.dna.window = self.spin_dna_window.value()
        c.dna.step = self.spin_dna_step.value()
        c.dna.adaptive_filter_enable = self.cb_dna_adapt.isChecked()
        c.dna.anomaly_enable = self.cb_dna_anomaly.isChecked()

    def on_run(self):
        if self.x is None or self.y is None:
            QMessageBox.information(self, "提示", "请先打开 CSV 文件")
            return
        self._sync_cfg()
        try:
            self.statusBar().showMessage("主参数检测中…")
            QApplication.processEvents()

            y_smooth, baseline, y_corrected, features, det, noise = \
                _run_one_in_memory(self.x, self.y, self.cfg)

            # ---- DNA：动态噪声分析 ----
            self.dna_sigma_local = None
            self.dna_peak_windows = []
            self.dna_anomaly = None
            if self.cfg.dna.enable:
                from algorithms import DynamicNoiseAnalyzer
                dna = DynamicNoiseAnalyzer(self.cfg.dna)
                result = dna.analyze(self.x, y_corrected)
                sigma_local = result[0]
                pwindows = result[2]
                anomaly = result[3]
                noise_stats = result[4]
                y_dn = result[5]
                self.dna_sigma_local = sigma_local
                self.dna_peak_windows = pwindows
                self.dna_anomaly = anomaly
                self.dna_noise_stats = noise_stats

                # DNA ③ 自适应滤波
                if self.cfg.dna.adaptive_filter_enable:
                    y_corrected = y_dn
                noise = float(np.median(sigma_local))   # 用局部噪声中位替代全局
                noise = float(np.median(sigma_local))   # 用局部噪声中位替代全局
                if anomaly.warnings:
                    self.statusBar().showMessage(
                        f"DNA 告警：{anomaly.warnings[0]}"
                    )

            # ---- 第三级：峰质量过滤（打标 keep，不删数据）----
            from algorithms import PeakQualityFilter
            qf = PeakQualityFilter(self.cfg.filter, noise_sigma=noise)
            features = qf.filter(features)
            n_keep = sum(1 for f in features if f["keep"])
            n_reject = len(features) - n_keep

            self.y_smooth, self.baseline, self.y_corrected = y_smooth, baseline, y_corrected
            self.features = features

            # 可视化（仅 keep=True 的峰）
            kept = [f for f in features if f["keep"]]
            self._draw_baseline(self.x, self.y, y_smooth, baseline, y_corrected)
            self._draw_peaks(x=self.x, y=y_corrected, features=kept,
                             title_suffix="主参数")
            self._draw_noise_analysis()   # DNA tab
            self.tab_table.load_features(features)   # 表格显示全部候选（含 keep 列）

            # 保存到 output/main/
            _save_one(self.x, self.y, y_smooth, baseline, y_corrected,
                      features, self.cfg, os.path.join(self.cfg.output_dir, "main"))

            self.btn_export.setEnabled(True)
            pos_n = sum(1 for f in kept if f["polarity"] == "positive")
            neg_n = sum(1 for f in kept if f["polarity"] == "negative")
            status_msg = f"主参数完成：保留 {n_keep}/{len(features)} 峰（正 {pos_n}，负 {neg_n}，过滤 {n_reject}）"
            if self.dna_anomaly is not None and self.dna_anomaly.warnings:
                status_msg += f"  ⚠ DNA {len(self.dna_anomaly.warnings)} 条告警"
            self.statusBar().showMessage(status_msg)
        except Exception as e:
            import traceback
            QMessageBox.critical(self, "运行失败", f"{e}\n\n{traceback.format_exc()}")

    def _draw_baseline(self, x, y_raw, y_smooth, baseline, y_corrected):
        axs = self.ax_baseline
        for a in axs:
            a.clear()
        FP = _fp(10)
        FP_TITLE = _fp(11)
        axs[0].plot(x, y_raw, color="lightgray", lw=1, label="原始信号")
        axs[0].plot(x, y_smooth, color="navy", lw=1.2, label="平滑后")
        axs[0].plot(x, baseline, color="red", lw=1.2, ls="--", label="ALS 基线")
        axs[0].set_ylabel("强度", fontproperties=FP)
        axs[0].set_title("基线校正", fontproperties=FP_TITLE)
        self._legend_with_fp(axs[0], FP)

        axs[1].plot(x, y_corrected, color="k", lw=0.9, label="基线扣除后")
        axs[1].axhline(0, color="gray", lw=0.8, ls=":")
        axs[1].set_xlabel("时间 / 采样点", fontproperties=FP)
        axs[1].set_ylabel("净强度", fontproperties=FP)
        axs[1].set_title("校正后信号", fontproperties=FP_TITLE)
        self._legend_with_fp(axs[1], FP)

        # 顶图总标题（放在 tight_layout 之后，避免被 tighter 掉）
        self.fig_baseline.tight_layout()
        self.fig_baseline.suptitle(
            "基线校正效果",
            fontproperties=FP_TITLE,
            y=1.02,
        )
        # 给 suptitle 顶部再留一点边距，避免超出 axes
        self.fig_baseline.subplots_adjust(top=0.93)

        self.canvas_baseline.draw_idle()

    @staticmethod
    def _legend_with_fp(ax, fp):
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc="best", prop=fp if fp else None)

    def _draw_peaks(self, x, y, features, title_suffix=""):
        ax = self.ax_peaks
        ax.clear()
        FP = _fp(10)
        FP_TITLE = _fp(11)
        FP_ANNO = _fp(7)
        ax.plot(x, y, color="k", lw=0.9, label="信号")
        ax.axhline(0, color="gray", lw=0.8, ls=":")

        pos_feats = [f for f in features if f["polarity"] == "positive"]
        neg_feats = [f for f in features if f["polarity"] == "negative"]

        for i, f in enumerate(pos_feats):
            ax.plot(f["x_position"], f["height"], "v", color="tab:red", ms=9,
                    label="正峰" if i == 0 else None)
            ax.hlines(f["height"] * 0.5, f["width_left_x"], f["width_right_x"],
                      colors="tab:red", ls="--", lw=0.8)
            ax.annotate(f"#{f['peak_index']}\nA={f['area']:.1f}",
                        (f["x_position"], f["height"]),
                        xytext=(0, 12), textcoords="offset points",
                        fontsize=7, ha="center", fontproperties=FP_ANNO)
        for i, f in enumerate(neg_feats):
            ax.plot(f["x_position"], f["height"], "^", color="tab:blue", ms=9,
                    label="负峰" if i == 0 else None)
            ax.hlines(f["height"] * 0.5, f["width_left_x"], f["width_right_x"],
                      colors="tab:blue", ls="--", lw=0.8)
            ax.annotate(f"#{f['peak_index']}\nA={f['area']:.1f}",
                        (f["x_position"], f["height"]),
                        xytext=(0, -18), textcoords="offset points",
                        fontsize=7, ha="center", fontproperties=FP_ANNO)

        title = f"峰检测 · 共 {len(features)} 峰（正 {len(pos_feats)}，负 {len(neg_feats)})"
        if title_suffix:
            title = f"{title_suffix} · {title}"
        ax.set_title(title, fontproperties=FP_TITLE)
        ax.set_xlabel("时间 / 采样点", fontproperties=FP)
        ax.set_ylabel("净强度", fontproperties=FP)
        self._legend_with_fp(ax, FP)
        self.fig_peaks.tight_layout()
        self.canvas_peaks.draw_idle()

    def on_export(self):
        if not self.features:
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存 Excel", "peaks.xlsx",
                                              "Excel (*.xlsx)")
        if not path:
            return
        try:
            df = pd.DataFrame(self.features)
            df = df.rename(columns={
                "peak_index": "峰序号(索引)",
                "x_position": "峰位(x)",
                "height": "峰高",
                "prominence": "相对 prominence",
                "width": "半高宽",
                "width_left_x": "峰左(x)",
                "width_right_x": "峰右(x)",
                "area": "面积(梯形)",
                "polarity": "极性",
                "keep": "保留",
                "rejection_reasons": "过滤原因",
            })
            df.to_excel(path, index=False)
            self.statusBar().showMessage(f"已导出: {path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))

    def _draw_noise_analysis(self):
        """DNA 噪声分析图（σ(x) 折线 + 异常区段背景着色）。"""
        if self.dna_sigma_local is None:
            return
        ax = self.ax_noise
        ax.clear()
        FP = _fp(10)
        FP_TITLE = _fp(11)

        x = self.x
        sigma = self.dna_sigma_local

        # σ(x) 主折线
        ax.plot(x, sigma, color="navy", lw=1.0, label="局部 σ")

        # 用不同色带标注异常区段（来自 AnomalyReport）
        if self.dna_anomaly is not None:
            rep = self.dna_anomaly
            for mask, color, tag in [
                (rep.spike_mask, "#ff6b6b", "尖刺"),
                (rep.hump_mask, "#ffa94d", "纹波"),
                (rep.drift_mask, "#cc5de8", "基线漂移"),
            ]:
                if not mask.any():
                    continue
                ax.fill_between(x, 0, np.where(mask, np.max(sigma) * 1.1, 0),
                                color=color, alpha=0.18, label=tag)

        ax.set_xlabel("时间 / 采样点", fontproperties=FP)
        ax.set_ylabel("局部噪声 σ (mAU)", fontproperties=FP_TITLE)
        ax.set_title(f"DNA 动态噪声分析"
                     + (f"  ·  {len(self.dna_anomaly.warnings)} 条告警"
                        if self.dna_anomaly and self.dna_anomaly.warnings else ""),
                     fontproperties=FP_TITLE)
        ax.legend(loc="best", prop=FP)
        ax.set_ylim(0, max(np.max(sigma) * 1.2, 1e-6))

        self.fig_noise.tight_layout()
        self.canvas_noise.draw_idle()

    # ================= 负峰开关 =================
    def _refresh_neg_enabled(self):
        """根据主开关启用/禁用负峰参数控件。"""
        on = self.cb_enable_negative.isChecked()
        for w in (self.spin_neg_h, self.spin_neg_prom,
                  self.spin_neg_dist, self.spin_neg_w):
            w.setEnabled(on)

    # ================= 多组参数对照组 =================
    def on_run_comparison(self):
        if self.x is None:
            QMessageBox.information(self, "提示", "请先打开 CSV 文件")
            return
        exps = self.comparison.experiments()
        if not exps:
            QMessageBox.information(self, "提示", "请至少启用一个实验")
            return

        from datetime import datetime
        run_tag = datetime.now().strftime("compare_%Y%m%d_%H%M%S")
        run_dir = os.path.join(self.cfg.output_dir, run_tag)

        self.statusBar().showMessage(
            f"开始跑 {len(exps) + 1} 组实验 (输出到 {run_dir})…")
        QApplication.processEvents()

        # 主参数先跑一次（也走过滤），写入 00_MAIN
        self._sync_cfg()
        y_sm, bl, y_corr, master_features, master_det, _ = \
            _run_one_in_memory(self.x, self.y, self.cfg)

        # DNA：主参数路径也走 DNA
        master_noise = self.cfg.estimate_noise(y_corr)
        if self.cfg.dna.enable:
            from algorithms import DynamicNoiseAnalyzer
            dna = DynamicNoiseAnalyzer(self.cfg.dna)
            sigma_local, _, _, _ = dna.analyze(self.x, self.y)
            master_noise = float(np.median(sigma_local))

        from algorithms import PeakQualityFilter
        qf_master = PeakQualityFilter(self.cfg.filter, noise_sigma=master_noise)
        master_features = qf_master.filter(master_features)
        self.y_smooth, self.baseline, self.y_corrected = y_sm, bl, y_corr
        self.features = master_features

        _save_one(self.x, self.y, y_sm, bl, y_corr, master_features,
                  self.cfg, os.path.join(run_dir, "00_MAIN"))
        summary = [_summarize_row("主参数", master_features,
                                  os.path.join(run_dir, "00_MAIN"),
                                  self.cfg.peak.enable_negative)]

        # 依次跑每个实验
        for i, exp in enumerate(exps, 1):
            self.statusBar().showMessage(
                f"实验 {i}/{len(exps)}：{exp['name']}…")
            QApplication.processEvents()

            exp_cfg = AppConfig()
            exp_cfg.preprocess = self.cfg.preprocess  # 共用预处理
            _apply_experiment(exp_cfg, exp)

            y_sm2, bl2, y_corr2, feats2, det2, n2 = \
                _run_one_in_memory(self.x, self.y, exp_cfg)
            # 对照组也打标 keep
            qf2 = PeakQualityFilter(exp_cfg.filter,
                                    noise_sigma=exp_cfg.estimate_noise(y_corr2))
            feats2 = qf2.filter(feats2)
            out_dir = os.path.join(
                run_dir, f"{i:02d}_{_safe_name(exp['name'])}")
            _save_one(self.x, self.y, y_sm2, bl2, y_corr2, feats2,
                      exp_cfg, out_dir)
            summary.append(
                _summarize_row(exp['name'], feats2, out_dir,
                               exp["enable_negative"]))

        self.tab_comp_summary.load_rows(summary)
        self.statusBar().showMessage(
            f"对照完成：{len(exps)  + 1} 组实验已输出到 {run_dir}")

    def _last_preprocess(self):
        """返回最近一次预处理的 (y_smooth, baseline, y_corrected)。"""
        if self.y_smooth is None:
            self.y_smooth, self.baseline, self.y_corrected = \
                preprocess(self.x, self.y, self.cfg.preprocess)
        return self.y_smooth, self.baseline, self.y_corrected


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
