"""多模型横向对比：自动识别 RRDB 块数，逐模型推理后拼图。

列顺序：原图 / 模糊图 / 普通放大 / 各对照模型... / 绘素
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from compare import load_student
from verify_teacher import RRDBNet

ROOT = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(ROOT, "data", "gt_clean")
W = os.path.join(ROOT, "weights")


def get_font(size=16):
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load_rrdb(path):
    """从权重自动推断 RRDB 块数并构建网络。"""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    sd = raw.get("model_state_dict") or raw.get("params_ema") or raw.get("params") or raw
    if not any(k.startswith("body.") for k in sd):
        return None, None
    nb = len({k.split(".")[1] for k in sd if k.startswith("body.")})
    net = RRDBNet(num_block=nb)
    net.load_state_dict(sd)
    net.eval()
    return net, nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "全模型对比.png"))
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    font = get_font(15)

    # 对照模型清单（存在才用）
    cands = [
        ("RealESRGAN二次元", os.path.join(W, "resrgan_anime6b.pth")),
        ("RealESRGAN通用", os.path.join(W, "resrgan_x4plus.pth")),
        ("APISR-6B", os.path.join(W, "apisr_rrdb6b_x4.pth")),
    ]
    others = []
    for name, p in cands:
        if not os.path.exists(p):
            print(f"  跳过 {name}（文件不存在）")
            continue
        try:
            net, nb = load_rrdb(p)
            if net is None:
                print(f"  跳过 {name}（结构不匹配 RRDB）")
                continue
            n = sum(q.numel() for q in net.parameters())
            others.append((f"{name}\n{n/1e6:.1f}M", net))
            print(f"  载入 {name}: {nb} 块 RRDB, {n:,} 参数")
        except Exception as e:
            print(f"  跳过 {name}（加载失败 {str(e)[:50]}）")

    stu = load_student(os.path.join(ROOT, "models", "nuance-v1.pth"))
    C, pad = args.crop, 5
    heads = ["① 原图", "② 模糊图", "③ 普通放大"] + [h for h, _ in others] + ["绘素 v1\n0.62M"]
    ncol = len(heads)

    names = sorted(os.listdir(GT))
    step = max(1, len(names) // (args.n + 1))
    picks = names[8::step][: args.n]

    sheet = Image.new("RGB", (C * ncol + pad * (ncol + 1), (C + 40) * len(picks) + pad), (16, 16, 16))
    d = ImageDraw.Draw(sheet)
    for j, h in enumerate(heads):
        d.multiline_text((pad + j * (C + pad), 6), h, fill=(255, 220, 0), font=font, spacing=2)

    for i, nm in enumerate(picks):
        with Image.open(os.path.join(GT, nm)) as im:
            im = im.convert("RGB")
            w, h = im.size
            side = min(w, h)
            gt = im.crop(((w - side) // 2, (h - side) // 2,
                          (w - side) // 2 + side, (h - side) // 2 + side)).resize((C, C), Image.LANCZOS)
        blur = gt.resize((C // 4, C // 4), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(blur, dtype=np.float32).transpose(2, 0, 1)[None] / 255)
        cols = [gt, blur.resize((C, C), Image.NEAREST), blur.resize((C, C), Image.BICUBIC)]
        for label, net in others:
            with torch.inference_mode():
                y = net(x).clamp(0, 1)[0].permute(1, 2, 0).numpy()
            cols.append(Image.fromarray((y * 255).round().astype(np.uint8)))
        with torch.inference_mode():
            y = stu(x).clamp(0, 1)[0].permute(1, 2, 0).numpy()
        cols.append(Image.fromarray((y * 255).round().astype(np.uint8)))

        yy = 40 + i * (C + 40)
        for j, img in enumerate(cols):
            sheet.paste(img, (pad + j * (C + pad), yy))
        print(f"  第{i+1}行 {nm}")

    sheet.save(args.out)
    print(f"-> {args.out}  {sheet.size}  {ncol} 列")


if __name__ == "__main__":
    main()
