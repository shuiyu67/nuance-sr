"""生成离线 (LR, HR) 训练对，退化管线针对 AI 生成二次元图的真实病因设计。

退化链（顺序模拟真实传播过程）：
  GT 192x192
  -> 随机下采样核 4x          细节丢失、线条软化（AI 图"糊"的主因）
  -> 平坦区注入低幅高频噪声    模拟 VAE 解码伪影（"全是噪点"的主因）
  -> 色度子采样 4:2:0         色块边界发闷
  -> JPEG 压缩 q55-95         块状伪影、色带
  -> 轻微高斯模糊 sigma .2-.9  二次上传的软
"""
import io
import json
import os
import random

import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.abspath(__file__))
PATCH = os.path.join(ROOT, "data", "patches")
OUT = os.path.join(ROOT, "data", "pairs")
HR_SIZE = 192
SCALE = 4


def local_flat_mask(g: np.ndarray, thr: float = 6.0) -> np.ndarray:
    """返回平坦区 mask（局部方差低的位置），float32 0/1。"""
    k = np.ones((3, 3), np.float32) / 9.0
    f = g.astype(np.float32)
    mean = np.zeros_like(f)
    sq = np.zeros_like(f)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            rolled = np.roll(np.roll(f, dy, 0), dx, 1)
            mean += rolled / 9.0
            sq += rolled ** 2 / 9.0
    var = np.maximum(sq - mean ** 2, 0)
    return (var < thr).astype(np.float32)


def degrade(hr: Image.Image, rng: random.Random) -> tuple[Image.Image, dict]:
    lr_size = HR_SIZE // SCALE
    down = rng.choice(["lanczos", "bicubic", "bilinear", "area"])
    method = {"lanczos": Image.LANCZOS, "bicubic": Image.BICUBIC,
              "bilinear": Image.BILINEAR, "area": Image.BOX}[down]
    lr = hr.resize((lr_size, lr_size), method)

    # 色度子采样 4:2:0（仅少量，覆盖真实传输场景；过强会毁掉颜色信息）
    if rng.random() < 0.15:
        ycbcr = lr.convert("YCbCr")
        y, cb, cr = ycbcr.split()
        cb = cb.resize((lr_size // 2, lr_size // 2), Image.BILINEAR).resize((lr_size, lr_size), Image.NEAREST)
        cr = cr.resize((lr_size // 2, lr_size // 2), Image.BILINEAR).resize((lr_size, lr_size), Image.NEAREST)
        lr = Image.merge("YCbCr", (y, cb, cr)).convert("RGB")

    # JPEG 压缩（必须在噪声之前，否则 DCT 量化会把噪声抹掉）
    q = rng.randint(70, 95)
    buf = io.BytesIO()
    lr.save(buf, format="JPEG", quality=q, subsampling=0)
    buf.seek(0)
    lr = Image.open(buf).convert("RGB")

    # 轻微模糊（模拟二次上传的软）
    if rng.random() < 0.7:
        lr = lr.filter(ImageFilter.GaussianBlur(rng.uniform(0.1, 0.4)))

    # === 最终注入噪声：模拟 VAE 解码伪影 / 采样噪声 ===
    # 放在压缩之后，保证噪声不被抹平
    a = np.asarray(lr, dtype=np.float32)
    gray = a.mean(2)
    mask = local_flat_mask(gray, thr=rng.uniform(4.0, 12.0))
    sigma_flat = rng.uniform(2.5, 7.0)      # 平坦区可见噪点
    sigma_all = rng.uniform(0.3, 2.2)       # 全图细噪
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    noise = nrng.normal(0, 1, a.shape).astype(np.float32)
    # 彩色噪声：三个通道各自独立，模拟色度噪点
    a = a + noise * sigma_all + noise * (sigma_flat - sigma_all) * mask[..., None]
    lr = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

    return lr, {"down": down, "sigma_flat": round(sigma_flat, 2), "sigma_all": round(sigma_all, 2),
                "jpeg": q, "chroma": True}


def main(n_pairs: int = 6000):
    os.makedirs(os.path.join(OUT, "hr"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "lr"), exist_ok=True)
    files = json.load(open(os.path.join(ROOT, "data", "patch_list.json"), encoding="utf-8"))
    rng = random.Random(20261129)
    meta = []
    cache = {}
    for i in range(n_pairs):
        fn = rng.choice(files)
        if fn not in cache:
            cache[fn] = Image.open(os.path.join(PATCH, fn)).convert("RGB")
            if len(cache) > 60:
                cache.pop(next(iter(cache)))
        src = cache[fn]
        x = rng.randint(0, src.width - HR_SIZE)
        y = rng.randint(0, src.height - HR_SIZE)
        hr = src.crop((x, y, x + HR_SIZE, y + HR_SIZE))
        if rng.random() < 0.5:
            hr = hr.transpose(Image.FLIP_LEFT_RIGHT)
        if rng.random() < 0.5:
            hr = hr.transpose(Image.FLIP_TOP_BOTTOM)
        lr, params = degrade(hr, rng)
        name = f"{i:06d}.png"
        hr.save(os.path.join(OUT, "hr", name))
        lr.save(os.path.join(OUT, "lr", name))
        meta.append({"name": name, **params})
        if (i + 1) % 1000 == 0:
            print(f"  已生成 {i+1}/{n_pairs}", flush=True)
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    sz = sum(os.path.getsize(os.path.join(OUT, d, x)) for d in ("hr", "lr")
             for x in os.listdir(os.path.join(OUT, d)))
    print(f"完成 {n_pairs} 对，体积 {sz/2**20:.0f} MB -> {OUT}")


if __name__ == "__main__":
    main()
