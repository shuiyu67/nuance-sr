"""多模型 4K 超分对比：同一张 960x540 输入，四个方法全部输出到 3840x2160。

方法：普通放大(bicubic) / RealESRGAN二次元 / APISR-6B / 绘素v1
输出：每方法完整 4K PNG + 缩略总览 + 1:1 局部放大对比（可直接看 4K 真实像素）

RRDB 分块推理避免内存爆炸（整图 3840x2160 中间特征需数 GB）。
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from compare import load_student
from verify_teacher import RRDBNet

ROOT = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(ROOT, "data", "gt_clean")
W = os.path.join(ROOT, "weights")
OUT = os.path.join(ROOT, "data", "4k")
LW, LH = 960, 540          # 4K/4 的输入尺寸
SW, SH = LW * 4, LH * 4    # 3840 x 2160


def font(sz=17):
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def load_rrdb(path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    sd = raw.get("model_state_dict") or raw.get("params_ema") or raw.get("params") or raw
    nb = len({k.split(".")[1] for k in sd if k.startswith("body.")})
    net = RRDBNet(num_block=nb)
    net.load_state_dict(sd)
    net.eval()
    return net


def tiled_sr(model, img: Image.Image, tile=192, overlap=16, batch=1) -> Image.Image:
    """分块推理，重叠区加权融合。img 为 LR，输出 4x 大图。"""
    a = np.asarray(img, dtype=np.float32) / 255
    h, w = a.shape[:2]
    out = np.zeros((h * 4, w * 4, 3), dtype=np.float32)
    weight = np.zeros((h * 4, w * 4, 1), dtype=np.float32)
    step = tile - overlap
    ys = list(range(0, h - tile + 1, step))
    xs = list(range(0, w - tile + 1, step))
    if ys[-1] != h - tile:
        ys.append(h - tile)
    if xs[-1] != w - tile:
        xs.append(w - tile)
    ys = sorted(set(ys))
    xs = sorted(set(xs))
    # 线性窗，两端不为 0，保证每个像素都有非零权重参与融合
    ramp = np.linspace(0.15, 1.0, tile * 2)
    wy = np.concatenate([ramp, ramp[::-1]])
    wx = np.concatenate([ramp, ramp[::-1]])
    for y in ys:
        for x in xs:
            y0, x0 = max(y, 0), max(x, 0)
            patch = a[y0:y0 + tile, x0:x0 + tile]
            ph, pw = patch.shape[:2]
            if ph < tile or pw < tile:
                continue
            t = torch.from_numpy(patch.transpose(2, 0, 1)[None])
            with torch.inference_mode():
                p = model(t).clamp(0, 1)[0].permute(1, 2, 0).numpy()
            oy, ox = y0 * 4, x0 * 4
            wm = (wy[:, None] * wx[None, :]).astype(np.float32)
            out[oy:oy + tile * 4, ox:ox + tile * 4] += p * wm[..., None]
            weight[oy:oy + tile * 4, ox:ox + tile * 4] += wm[..., None]
    out = out / np.maximum(weight, 1e-6)
    return Image.fromarray((np.clip(out, 0, 1) * 255).round().astype(np.uint8))


def center_crop_169(im):
    w, h = im.size
    if w / h > 16 / 9:
        nw = int(h * 16 / 9)
        im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w * 9 / 16)
        im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--tile", type=int, default=192)
    ap.add_argument("--offset", default="", help="指定图名做单张测试")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(OUT, exist_ok=True)

    models = []
    resr = os.path.join(W, "resrgan_anime6b.pth")
    if os.path.exists(resr):
        models.append(("RealESRGAN二次元", load_rrdb(resr)))
    apth = os.path.join(W, "apisr_rrdb6b_x4.pth")
    if os.path.exists(apth):
        models.append(("APISR-6B", load_rrdb(apth)))
    stu = load_student(os.path.join(ROOT, "models", "nuance-v1.pth"))
    models.append(("绘素v1", stu))

    names = sorted(os.listdir(GT))
    if args.offset:
        picks = [n for n in names if args.offset in n][: args.n]
    else:
        # 均匀取样，避免全挤在字母序开头
        picks = []
        for nm in names:
            with Image.open(os.path.join(GT, nm)) as im:
                w, h = im.size
            if w >= 1440 and h >= 810:
                picks.append(nm)
        step = max(1, len(picks) // args.n)
        picks = picks[::step][: args.n]
    print(f"选图 {picks}\n")

    records = []
    for nm in picks:
        with Image.open(os.path.join(GT, nm)) as im:
            gt = center_crop_169(im.convert("RGB")).resize((SW, SH), Image.LANCZOS)
        lr = gt.resize((LW, LH), Image.BICUBIC)
        base = os.path.splitext(nm)[0]
        lr.save(os.path.join(OUT, f"{base}_LR.png"))
        gt.resize((LW * 2, LH * 2), Image.LANCZOS).save(os.path.join(OUT, f"{base}_GTref.png"))

        outputs = {"普通放大": lr.resize((SW, SH), Image.BICUBIC)}
        for label, m in models:
            t0 = time.time()
            o = tiled_sr(m, lr, tile=args.tile)
            dt = time.time() - t0
            outputs[label] = o
            o.resize((LW * 2, LH * 2), Image.LANCZOS).save(os.path.join(OUT, f"{base}_{label}.png"))
            print(f"  {base} {label:18s} 4K 耗时 {dt:6.1f}s")
        records.append((base, gt, lr, outputs))

    # 缩略总览：每图一行，各方法缩到 640x360
    tw, th = 640, 360
    heads = ["① 原图", "② 输入糊图", "③ 普通放大", "④ RealESRGAN", "⑤ APISR", "⑥ 绘素v1"]
    order = ["原图", "输入糊图", "普通放大", "RealESRGAN二次元", "APISR-6B", "绘素v1"]
    pad = 6
    sheet = Image.new("RGB", (tw * len(order) + pad * (len(order) + 1),
                              (th + 30) * len(records) + pad), (16, 16, 16))
    d = ImageDraw.Draw(sheet)
    f = font(16)
    for j, hd in enumerate(heads):
        d.text((pad + j * (tw + pad), 6), hd, fill=(255, 220, 0), font=f)
    for i, (base, gt, lr, outputs) in enumerate(records):
        row = {"原图": gt, "输入糊图": lr, **outputs}
        for j, k in enumerate(order):
            im = row[k].resize((tw, th), Image.LANCZOS)
            sheet.paste(im, (pad + j * (tw + pad), 30 + i * (th + 30)))
    sheet.save(os.path.join(ROOT, "data", "4K多模型对比.png"))
    print(f"\n缩略总览 -> data/4K多模型对比.png {sheet.size}")

    # 1:1 局部裁切：取画面中心 768x432 的真实 4K 像素，无缩放并排
    cw, ch = 560, 360
    detail = Image.new("RGB", (cw * len(order) + pad * (len(order) + 1),
                               (ch + 30) * len(records) + pad), (16, 16, 16))
    d2 = ImageDraw.Draw(detail)
    for j, hd in enumerate(heads):
        d2.text((pad + j * (cw + pad), 6), hd, fill=(255, 220, 0), font=f)
    for i, (base, gt, lr, outputs) in enumerate(records):
        row = {"原图": gt, "输入糊图": lr.resize((SW, SH), Image.BICUBIC), **outputs}
        cx, cy = SW // 2, SH // 2
        box = (cx - cw // 2, cy - ch // 2, cx + cw // 2, cy + ch // 2)
        for j, k in enumerate(order):
            crop = row[k].crop(box)
            detail.paste(crop, (pad + j * (cw + pad), 30 + i * (ch + 30)))
    detail.save(os.path.join(ROOT, "data", "4K局部1比1.png"))
    print(f"1:1 局部 -> data/4K局部1比1.png {detail.size}")


if __name__ == "__main__":
    main()
