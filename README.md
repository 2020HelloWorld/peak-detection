# 色谱峰检测工具（三级架构 + DNA 动态噪声分析）

对色谱数据集（标准谱图、鼓包谱图、负峰谱图）进行**峰识别 + DNA 噪声分析**，输出真实峰的数学特征、Noise Profile 和仪器状态评级。

---

## 三级架构 + DNA 流程

```
CSV → [峰前噪声门控] → [预处理/动态滤波] → [正式峰检测] → [特征计算] → [质量复核] → Excel + PNG
       保护正常宽峰       平滑+ALS+σ(x)    artifact_mask   峰高/面积/      keep=True/False
       标记/修复脉冲                       动态局部阈值      半高宽/SNR

                   ┌───────────────────── DNA ─────────────────────┐
                   │                                              │
                   │ ① 局部噪声估计（Noise Profile σ(x)）           │
                   │ ⓪ 峰前伪峰门控（impulse / low-SNR fluctuation）│
                   │ ② 噪声轮廓分析（Noise Stats）                  │
                   │ ③ 自适应滤波（按 σ(x) 动态 Savgol 窗口）       │
                   │ ④ 峰起止点判定（slope + SNR hysteresis）       │
                   │ ⑤ 动态 SNR 跟踪（Height / Local Noise）      │
                   │ ⑥ 异常噪声识别（仪器状态 Normal/Warning/Critical）│
                   │                                              │
                   └──────────────────────────────────────────────┘
```

---

## 项目结构

```
chromatography_peak_detection/
├── README.md
├── main.py                           # 命令行入口
├── ui.py                             # PyQt5 图形界面
├── config.py                         # 全局配置
├── requirements.txt
├── algorithms/
│   ├── __init__.py
│   ├── preprocess.py                 # 平滑 + Hampel 去尖峰 + ALS 基线校正
│   ├── peak_detector.py              # find_peaks 封装
│   ├── peak_features.py              # 峰高、半高宽、面积、prominence
│   ├── peak_filter.py                # 峰质量过滤（含 SNR 过滤）
│   ├── noise_analyzer.py             # ★ Dynamic Noise Analyzer（6 项子功能）
│   └── visualization.py              # 绘图（中文 FontProperties）
├── data/                             # 老师的 CSV 数据集
├── output/                           # 结果自动生成
└── validation/                       # ★ 数据集噪声校验框架
    ├── validator.py                  # 逐个文件校验
    ├── statistics.py                 # 多文件汇总统计
    ├── report_generator.py           # Markdown 报告
    ├── datasets/                     # 测试数据集
    │   ├── benchmark/                # 标气基准
    │   ├── noise/                    # 异常噪声
    │   ├── bubble/                   # 鼓包
    │   ├── negative/                 # 负峰
    │   └── interference/             # 干扰
    └── results/                      # 校验输出
        ├── pass/
        ├── fail/
        ├── statistics_report.csv
        └── report.md
```

---

## 安装

```powershell
python -m venv .venv                       # Windows PowerShell / cmd
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 使用方式

### 方式 A：单文件命令行

```powershell
python main.py --input "data/2-819机型-基准2#标气.CSV"

# 关闭 DNA 模块
python main.py --input "data/xxx.csv" --dna-disable

# 调 SNR 过滤阈值
python main.py --input "data/xxx.csv" --f-min-snr 5.0

# 调整自适应 SNR 的基准 k0（默认 3；实际阈值为 k(x)×σ(x)）
python main.py --input "data/xxx.csv" --dna-predetect-snr 3.0
```

### 方式 B：图形界面（推荐）

```powershell
python ui.py
```

### 方式 C：数据集噪声校验

```powershell
python validation/validator.py --datasets validation/datasets --out validation/results
python validation/statistics.py --results validation/results
python validation/report_generator.py --results validation/results --out validation/results/report.md
```

---

## 输入输出

### CSV 输入
```csv
x,Curvel
0.000000,0.000000
0.001667,0.000000
...
```

### 输出文件
- `output/baseline_<tag>.png`：基线校正前后对比图
- `output/result_<tag>.png`：峰标注图（仅 keep=True）
- `output/peaks_<tag>.xlsx`：保留峰参数
- `output/peaks_<tag>_all.xlsx`：全部候选峰 + keep 过滤原因
- `output/noise_model_<tag>.xlsx`：逐点局部噪声、正/负动态检测阈值、边界阈值和自适应滤波窗口（DNA 主输出）
- `output/noise_artifacts_<tag>.xlsx`：峰前已排除波动、区间、类型、实际 SNR、动态 k(x)、置信度和原因；不计入仪器异常告警
- `output/noise_diagnostics_<tag>.xlsx`：独立的仪器状态、异常点数、告警和检查建议（辅助输出）

---

## DNA 动态噪声模型 + 辅助诊断

DNA 不是噪声分类器。它首先为正式峰检测提供逐点动态噪声模型；峰前已排除波动是检测决策，仪器状态诊断是独立的辅助信息，两者不会相互计数。

| # | 功能 | 输出 |
|---|---|---|
| ⓪ | 峰前门控；正常宽峰保护；脉冲修复；低 SNR 波动排除 | artifact_mask / protected_peak_mask / exclusions / y_clean |
| ① | 局部噪声估计（Noise Profile σ(x)） | 每采样点噪声 |
| ② | 噪声轮廓分析（Noise Stats） | mean / median / max / min / fluctuation / stability / range_ratio |
| ③ | 自适应滤波（σ → Savgol 窗口 11/21/31） | 滤波后信号 |
| ④ | 动态阈值（基线校正后为 ±k(x)×σ(x)，k 随相对噪声水平变化） | dynamic SNR k(x) / positive/negative threshold |
| ⑤ | 峰起止点辅助（局部 slope + 动态 SNR） | peak_start/end_idx/x |
| ⑥ | 动态 SNR 跟踪（Height / Local Noise） | feature.snr |
| ⑦ | 仪器辅助诊断（尖刺 / 漂移 / 纹波） | instrument_status + warnings + suggestions |

### 仪器状态评级
- **Normal** — 无明显异常
- **Warning** — 检测到可恢复异常
- **Critical** — 严重异常，建议检查电源/检测器/气路/环境

---

## 常见问题

**Q: 中文字体显示方块怎么办？**
A: `visualization.py` 已通过 FontProperties 显式调用微软雅黑/黑体。

**Q: 怎么查看被过滤掉的假峰？**
A: 打开 `peaks_*_all.xlsx`，看"保留"= False 的行和"过滤原因"列。

**Q: UI 里勾选了"启用 SNR 过滤"但看起来没效果？**
A: 检查 DNA 是否启用（DNA ⑤ 计算 SNR 后才可用）。

---

## 依赖

```
numpy>=1.21
pandas>=1.3
scipy>=1.7
scikit-learn>=1.0
openpyxl>=3.0
matplotlib>=3.4
PyQt5>=5.15
```
