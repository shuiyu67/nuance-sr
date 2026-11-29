"""生成四联对比图: 原图(GT) / bicubic / APISR教师 / 本模型。

用途是视觉验收，不是跑分。每行一张图，列依次为 GT、bicubic、APISR、ours。
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

import eval_metrics as M
from sr_infer import infer_image
from train import SRVGGNetCompact
from verify_teacher import RRDBNet

ROOT = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(ROOT, "data", "gt_clean")


def load_student(path):
    net = SRVGGNetCompact()
    sd = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(sd.get("params", sd))
    net.eval()
    return net


def load_teacher():
    net = RRDBNet(num_block=6)
    net.load_state_dict(torch.load(os.path.join(ROOT, "weights", "apisr_rrdb6b_x4.pth"),
                                   map_location="cpu", weights_only=True)["model_state_dict"])
    net.eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--weight", default=os.path.join(ROOT, "nuance-v1.pth"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "compare.png"))
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    stu = load_student(args.weight)
    tea = load_teacher()
    names = sorted(os.listdir(GT))[: args.n]
    C = args.crop

    pad = 8
    sheet = Image.new("RGB", (C * 4 + pad * 5, (C + 24) * len(names) + pad), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    heads = ["GT (参考真值)", "bicubic 4x", "APISR 教师", "本模型 621k"]
    for j, h in enumerate(heads):
        draw.text((pad + j * (C + pad), 6), h, fill=(255, 220, 0))

    rows = []
    for i, nm in enumerate(names):
        with Image.open(os.path.join(GT, nm)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if w < C or h < C:
                continue
            x, y = (w - C) // 2, (h - C) // 2
            gt = im.crop((x, y, x + C, y + C))
        lr = gt.resize((C // 4, C // 4), Image.BICUBIC)
        bic = lr.resize((C, C), Image.BICUBIC)
        ours = infer_image(stu, lr)
        with torch.inference_mode():
            t = torch.from_numpy(np.asarray(lr, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0)
            api = Image.fromarray((tea(t).clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))

        yy = 24 + i * (C + 24) + pad
        for j, img in enumerate([gt, bic, api, ours]):
            sheet.paste(img.resize((C, C)), (pad + j * (C + pad), yy))

        def q(img, tag):
            a = np.asarray(img, dtype=np.float32)
            ns, _ = M.flat_noise(a)
            return f"{tag}: σ={ns:.2f} edge={M.edge_p95(a):.1f}"
        rows.append((nm, q(bic, "bicubic"), q(api, "APISR"), q(ours, "ours")))

    sheet.save(args.out)
    print(f"对比图 -> {args.out}")
    print(f"\n{'图':32s} {'方法':>8s} {'平坦σ':>8s} {'边缘p95':>9s}")
    for nm, *qs in rows:
        print(f"{nm:32s}")
        for s in qs:
            print(f"{'':32s} {s}")


if __name__ == "__main__":
    main()
