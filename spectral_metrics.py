"""频谱保真度指标：输出相对 GT 的高频能量比。

ratio ≈ 1.0  与真实画作的能量分布一致（目标）
ratio >> 1   模型在编造纹理（AI 重涂感）
ratio << 1   过平滑（糊）
"""
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def radial_energy(img: np.ndarray, n_bins: int = 32):
    """把 FFT 幅度按到中心的半径分箱，返回归一化能量曲线。"""
    g = img.mean(2) if img.ndim == 3 else img
    g = g.astype(np.float32)
    g = g - g.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    h, w = F.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    rmax = r.max()
    bins = np.clip((r / rmax * n_bins).astype(int), 0, n_bins - 1)
    curve = np.array([F[bins == i].mean() if (bins == i).any() else 0 for i in range(n_bins)])
    curve = curve / (curve.sum() + 1e-9)
    return curve


def high_freq_ratio(img: np.ndarray, ref: np.ndarray, cutoff: float = 0.25) -> float:
    """高频段（半径 > cutoff）能量占比的比值。>1 表示编造纹理，<1 表示过平滑。"""
    def hf(a):
        c = radial_energy(a)
        k = int(len(c) * cutoff)
        return c[k:].sum()
    return float(hf(img) / max(hf(ref), 1e-9))


def spectral_distance(img: np.ndarray, ref: np.ndarray) -> float:
    """两条径向能量曲线的 L1 距离，越小越接近真实画作的频谱分布。"""
    return float(np.abs(radial_energy(img) - radial_energy(ref)).sum())
