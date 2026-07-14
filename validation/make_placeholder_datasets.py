"""validation/make_placeholder_datasets.py

为每类数据集生成真实感的 placeholder CSV (x,Curvel)。
老师后续用真实数据覆盖即可。
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 600
x = np.linspace(0, 10, n)
base_noise = rng.normal(0, 0.05, n)

def add_peaks(y, positions, heights, widths=0.2):
    for pos, h in zip(positions, heights):
        y = y + h * np.exp(-0.5 * ((x - pos) / widths) ** 2)
    return y

def save(name, y):
    path = f"validation/datasets/{name}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame({"x": x, "Curvel": y}).to_csv(path, index=False)
    print(f"→ {path}")

# 1. benchmark: Normal — 几个对称正峰 + 低噪声
y = base_noise.copy()
y = add_peaks(y, [2, 5, 8], [1.0, 2.0, 1.5], 0.2)
save("benchmark/base1.csv", y)
y = base_noise.copy()
y = add_peaks(y, [3, 6, 9], [3.0, 1.5, 2.5], 0.2)
save("benchmark/base2.csv", y)

# 2. noise: Noise — 主峰 + 高频/高斯异常噪声
y = base_noise.copy()
y = add_peaks(y, [5], [2.5], 0.2)
y += rng.normal(0, 0.8, n)   # 高背景噪声
y += 0.5 * np.sin(2 * np.pi * 50 * x)  # 高频 50Hz 干扰
y[n//3:n//3+10] += 5.0       # 局部尖峰
save("noise/noise1.csv", y)
y = base_noise.copy()
y = add_peaks(y, [3, 7], [1.5, 2.0], 0.2)
y += rng.normal(0, 1.0, n)   # 极高噪声
save("noise/noise2.csv", y)

# 3. bubble: Bubble（鼓包）— 基线整体抬升
y = base_noise.copy()
y = add_peaks(y, [5], [2.0], 0.2)
y += 3.0 * np.exp(-0.5 * ((x - 8) / 3) ** 2)  # 右侧大鼓包
save("bubble/bubble1.csv", y)

# 4. negative: 负峰
y = base_noise.copy()
y = add_peaks(y, [5], [2.0], 0.2)   # 正峰
y -= 1.5 * np.exp(-0.5 * ((x - 3) / 0.2) ** 2)  # 负峰
save("negative/neg1.csv", y)

# 5. interference: 电气干扰 — 多个工频干扰 + 尖峰
y = base_noise.copy()
y = add_peaks(y, [5], [2.0], 0.2)
y += 0.3 * np.sin(2 * np.pi * 50 * x)   # 50 Hz 工频
y += 0.2 * np.sin(2 * np.pi * 150 * x)  # 150 Hz 谐波
# 随机尖峰
for _ in range(10):
    idx = rng.integers(0, n)
    sign = rng.choice([-1, 1])
    y[idx:idx+3] += sign * rng.uniform(1.0, 3.0)
save("interference/int1.csv", y)
