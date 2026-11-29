"""统一的图像质量指标：平坦区噪声、边缘锐度、色带程度。

三个指标直接对应"该纯色的地方纯色 / 该锐利的地方不糊 / 不出色带"。
LR 与 HR 比较时必须先把 LR 上采样到 HR 尺寸，否则尺度不可比。
"""
import numpy as np
from PIL import Image


def _conv3(g: np.ndarray):
    """3x3 均值（边界复制，不用 roll 以免环绕）。"""
    p = np.pad(g.astype(np.float32), 1, mode="edge")
    return sum(p[1 + dy:1 + dy + g.shape[0], 1 + dx:1 + dx + g.shape[1]]
               for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0


def local_stats(g: np.ndarray):
    p = np.pad(g.astype(np.float32), 1, mode="edge")
    m = _conv3(g)
    sq = sum(p[1 + dy:1 + dy + g.shape[0], 1 + dx:1 + dx + g.shape[1]] ** 2
             for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
    return m, np.maximum(sq - m ** 2, 0)


def flat_noise(img: np.ndarray, thr: float = 2.0, min_ratio: float = 0.02):
    """平坦区内 像素与局部均值之差 的标准差。这才是真正的噪声幅度。"""
    g = img.mean(2) if img.ndim == 3 else img
    m, var = local_stats(g)
    flat = var < thr
    if flat.mean() < min_ratio:
        return None, float(flat.mean())
    resid = (g - m)[flat]
    return float(resid.std()), float(flat.mean())


def edge_p95(img: np.ndarray):
    g = img.mean(2) if img.ndim == 3 else img
    gy, gx = np.gradient(g.astype(np.float32))
    return float(np.percentile(np.sqrt(gx ** 2 + gy ** 2), 95))


def banding_score(img: np.ndarray, min_run: int = 3):
    """相邻像素色阶跳变次数（用差分后的量化台阶近似）。"""
    g = img.mean(2).astype(np.float32)
    d = np.abs(np.diff(g, axis=1))
    steps = (d > 3.0).mean()
    return float(steps)


def lr_flat_noise(lr_path: str, hr_path: str):
    """在 LR 原尺度测噪声。参考平坦区由 HR 下采样到同尺度后确定。"""
    hr = Image.open(hr_path).convert("RGB")
    lr = Image.open(lr_path).convert("RGB")
    hr_ref = np.asarray(hr.resize(lr.size, Image.BILINEAR), dtype=np.float32)
    lr_a = np.asarray(lr, dtype=np.float32)
    _, var_ref = local_stats(hr_ref.mean(2))
    flat = var_ref < 2.0
    if flat.sum() < 20:
        return None
    m, _ = local_stats(lr_a.mean(2))
    return float((lr_a.mean(2) - m)[flat].std())


def compare(lr_path: str, hr_path: str, scale: int = 4) -> dict:
    """LR 的质量必须在 HR 的平坦区位置上测量，否则噪声会污染掩码判定。"""
    hr = np.asarray(Image.open(hr_path).convert("RGB"), dtype=np.float32)
    lr_im = Image.open(lr_path).convert("RGB")
    lr_up = np.asarray(lr_im.resize((hr.shape[1], hr.shape[0]), Image.BICUBIC), dtype=np.float32)

    g_hr = hr.mean(2)
    m_hr, var_hr = local_stats(g_hr)
    flat = var_hr < 2.0

    hr_sigma = float((g_hr - m_hr)[flat].std()) if flat.sum() > 50 else None
    lr_sigma = lr_flat_noise(lr_path, hr_path)

    e_hr, e_lr = edge_p95(hr), edge_p95(lr_up)
    ratio = round(e_lr / e_hr, 3) if e_hr > 5.0 else None   # 近纯色图不参与边缘比
    return {
        "hr_flat_sigma": round(hr_sigma, 2) if hr_sigma else None,
        "lr_flat_sigma": round(lr_sigma, 2) if lr_sigma else None,
        "hr_edge_p95": round(e_hr, 2),
        "lr_edge_p95": round(e_lr, 2),
        "edge_ratio": ratio,
        "hr_banding": round(banding_score(hr), 4),
        "lr_banding": round(banding_score(lr_up), 4),
        "flat_ratio_hr": round(float(flat.mean()), 3),
    }
