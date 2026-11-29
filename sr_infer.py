"""对图片做 4x 超分推理，大图分块处理避免内存爆掉。

用法:
  python sr_infer.py --input 图或目录 --output 输出目录 --weight nuance-v1.pth
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

from train import SRVGGNetCompact

TILE, OVERLAP = 256, 16


@torch.inference_mode()
def infer_image(net, img: Image.Image, device="cpu") -> Image.Image:
    net.eval()
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w = a.shape[:2]
    scale = net.upscale
    x = torch.from_numpy(a).permute(2, 0, 1)[None]

    if max(h, w) <= TILE:
        y = net(x).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    else:
        out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
        wsum = np.zeros((h * scale, w * scale, 1), dtype=np.float32)
        for y0 in range(0, h, TILE - OVERLAP):
            for x0 in range(0, w, TILE - OVERLAP):
                y1, x1 = min(y0 + TILE, h), min(x0 + TILE, w)
                patch = x[:, :, y0:y1, x0:x1]
                ph, pw = patch.shape[2], patch.shape[3]
                # 边缘补齐到固定尺寸，减少分块接缝
                pad_h, pad_w = max(0, TILE - ph), max(0, TILE - pw)
                if pad_h or pad_w:
                    patch = torch.nn.functional.pad(patch, (0, pad_w, 0, pad_h), mode="replicate")
                    ph2, pw2 = patch.shape[2], patch.shape[3]
                else:
                    ph2, pw2 = ph, pw
                y = net(patch).clamp(0, 1)[0].permute(1, 2, 0).numpy()[:ph * scale, :pw * scale]
                th, tw = y.shape[:2]
                if th == 0 or tw == 0:
                    continue
                out[y0 * scale:y0 * scale + th, x0 * scale:x0 * scale + tw] += y
                wsum[y0 * scale:y0 * scale + th, x0 * scale:x0 * scale + tw] += 1
        out = out / np.maximum(wsum, 1)
        y = out
    return Image.fromarray((np.clip(y, 0, 1) * 255).round().astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--weight", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "nuance-v1.pth"))
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    net = SRVGGNetCompact()
    sd = torch.load(args.weight, map_location="cpu", weights_only=True)
    net.load_state_dict(sd.get("params", sd))
    print(f"加载 {args.weight}  参数量 {sum(p.numel() for p in net.parameters()):,}")

    os.makedirs(args.output, exist_ok=True)
    src = args.input
    if os.path.isdir(src):
        files = [os.path.join(src, f) for f in sorted(os.listdir(src))
                 if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))]
    else:
        files = [src]
    print(f"待处理 {len(files)} 张")
    for i, p in enumerate(files, 1):
        with Image.open(p) as im:
            out = infer_image(net, im)
        dst = os.path.join(args.output, os.path.splitext(os.path.basename(p))[0] + "_4x.png")
        out.save(dst)
        if i % 10 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  {out.size[0]}x{out.size[1]}  {os.path.basename(dst)}", flush=True)
    print(f"完成 -> {args.output}")


if __name__ == "__main__":
    main()
