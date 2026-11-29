"""验证「直接对高清原图做超分」会发生什么。

三个实验：
A. 高清图直接喂模型（当成 LR）→ 输出 4x。对比 bicubic 放大基线：
   如果真能变清晰，高频应该在原图真实细节的位置上增加；
   如果高频位置一致度低，说明它只是又画了一层不存在的纹理。
B. 反复超分：SR → 下采样回原尺寸 → 再 SR，循环 3 次。
   如果超分真能恢复信息，锐度应持续上升；如果它只会猜，会迅速饱和甚至造假。
C. 真实糊图（带 AI 式退化）：超分后与原图对比，看能找回多少、哪些永远找不回。
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from compare import load_student
from detail_fidelity import high_pass, local_var, pearson, gray

ROOT = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(ROOT, "data", "gt_clean")


def font(sz=16):
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def sr(model, pil_img):
    t = torch.from_numpy(np.asarray(pil_img, dtype=np.float32).transpose(2, 0, 1)[None] / 255)
    with torch.inference_mode():
        a = model(t).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    return Image.fromarray((a * 255).round().astype(np.uint8))


def hf_stats(a, b):
    """a=待测, b=参考，均可为 0-1 或 0-255。返回能量比 / 位置一致 / 纯色脏度。"""
    def to255(x):
        return x * 255 if float(x.max()) <= 1.5 else x

    a, b = to255(a), to255(b)
    if a.shape[:2] != b.shape[:2]:
        a = np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize(
            (b.shape[1], b.shape[0]), Image.LANCZOS), dtype=np.float32)
    ha, hb = high_pass(a), high_pass(b)
    e = float((ha ** 2).mean() / max((hb ** 2).mean(), 1e-9))
    c = pearson(ha, hb)
    v = local_var(gray(b), 5)
    flat = v < 2.0
    junk = float(ha[flat].std()) if flat.sum() > 100 else float("nan")
    return e, c, junk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = load_student(os.path.join(ROOT, "models", "nuance-v1.pth"))

    names = sorted(os.listdir(GT))
    step = max(1, len(names) // args.n)
    picks = [names[i] for i in range(0, len(names), step)][: args.n]
    C = args.crop

    print("实验A｜高清原图直接喂模型（不降采样），输出与原图放大4x对比\n")
    print(f"{'图':<14}{'高频能量比':>10}{'高频位置一致':>13}{'纯色区脏度':>11}{'参考脏度':>10}")
    a_rows = []
    vis = []
    for nm in picks:
        with Image.open(os.path.join(GT, nm)) as im:
            im = im.convert("RGB")
            w, h = im.size
            side = min(w, h)
            if side < C:
                continue
            hr = im.crop(((w - side) // 2, (h - side) // 2,
                          (w - side) // 2 + C, (h - side) // 2 + C))
        base = hr.resize((C * 4, C * 4), Image.BICUBIC)
        out = sr(model, hr)
        a_ar = np.asarray(out, dtype=np.float32) / 255
        b_ar = np.asarray(base, dtype=np.float32) / 255
        b255 = np.asarray(base, dtype=np.float32)
        if float((high_pass(b255) ** 2).mean()) < 1e-4:
            print(f"{nm[:13]:<14} 跳过：近似纯色图，能量比无意义")
            continue
        e, c, junk = hf_stats(a_ar, b_ar)
        v = local_var(gray(b255), 5)
        ref = float(high_pass(b255)[v < 2.0].std())
        print(f"{nm[:13]:<14}{e:>10.3f}{c:>13.4f}{junk:>11.3f}{ref:>10.3f}")
        a_rows.append((e, c, junk, ref))
        if len(vis) < 3:
            vis.append((hr.resize((C, C)), base.resize((C, C), Image.LANCZOS),
                        out.resize((C, C), Image.LANCZOS)))
    if a_rows:
        a = np.array(a_rows)
        print(f"{'平均':<14}{a[:,0].mean():>10.3f}{a[:,1].mean():>13.4f}{a[:,2].mean():>11.3f}{a[:,3].mean():>10.3f}\n")

    print("实验B｜反复超分：输出缩回原尺寸再超分，共 4 轮\n")
    with Image.open(os.path.join(GT, picks[0])) as im:
        im = im.convert("RGB")
        w, h = im.size
        side = min(w, h)
        hr = im.crop(((w - side) // 2, (h - side) // 2,
                      (w - side) // 2 + C, (h - side) // 2 + C))
    ref_ar = np.asarray(hr, dtype=np.float32) / 255
    cur = hr
    print(f"{'轮次':<8}{'高频能量比(vs原图)':>18}{'位置一致':>11}{'纯色脏度':>10}")
    for i in range(5):
        out = sr(model, cur)
        ar = np.asarray(out, dtype=np.float32) / 255
        e, c, junk = hf_stats(ar, ref_ar)
        print(f"{i + 1:<8}{e:>18.3f}{c:>11.4f}{junk:>10.3f}")
        cur = out.resize((C, C), Image.BICUBIC)
    print()

    # 视觉三联：原图 / 原图直接超分 / 反复超分4轮
    out1 = sr(model, hr).resize((C, C), Image.LANCZOS)
    out4 = cur.resize((C, C), Image.LANCZOS)
    pad = 6
    sheet = Image.new("RGB", (C * 3 + pad * 4, C + 34), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    f = font(16)
    for j, (hd, img) in enumerate((("① 原图", hr), ("② 原图直接超分", out1), ("③ 反复超分4轮", out4))):
        d.text((pad + j * (C + pad), 8), hd, fill=(255, 220, 0), font=f)
        sheet.paste(img, (pad + j * (C + pad), 32))
    sheet.save(os.path.join(ROOT, "data", "原图直接超分.png"))
    print("已保存 data/原图直接超分.png")


if __name__ == "__main__":
    main()
