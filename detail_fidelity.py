"""细节保真度测量：区分「补细节」和「涂抹重画」。

核心思想：高频能量高不等于细节保真好。
- 若模型把细节补在 GT 真实细节的位置上 → 高频图与 GT 高度相关（补对了）
- 若模型自己重画一层纹理，能量再高也和 GT 对不上 → 相关性低（涂抹重画）

同时分区域统计：
- GT 平坦区（纯色块）：模型往里塞了多少脏东西
- GT 细节区（真实纹理）：模型把多少细节找回来了
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageFilter

from compare import load_student
from verify_teacher import RRDBNet

ROOT = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(ROOT, "data", "gt_clean")
W = os.path.join(ROOT, "weights")


def load_rrdb(path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    sd = raw.get("model_state_dict") or raw.get("params_ema") or raw.get("params") or raw
    nb = len({k.split(".")[1] for k in sd if k.startswith("body.")})
    net = RRDBNet(num_block=nb)
    net.load_state_dict(sd)
    net.eval()
    return net


def gray(a):
    return a.mean(2).astype(np.float32)


def high_pass(a):
    """灰度图减去低通分量，得到高频图。"""
    g = gray(a)
    im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8))
    low = np.asarray(im.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)
    return g - low


def local_var(g, k=5):
    """k×k 滑动窗口方差（用积分图加速）。"""
    pad = k // 2
    # 必须用 float64：平方和量级达 1e9，float32 积分图会灾难性相消
    p = np.pad(g.astype(np.float64), pad, mode="reflect")

    def box_mean(arr):
        c = np.cumsum(np.cumsum(arr, 0, dtype=np.float64), 1, dtype=np.float64)
        c = np.pad(c, ((1, 0), (1, 0)))
        return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)

    m1 = box_mean(p)
    m2 = box_mean(p * p)
    return np.maximum(m2 - m1 * m1, 0).astype(np.float32)


def pearson(x, y):
    x = x.ravel().astype(np.float64)
    y = y.ravel().astype(np.float64)
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 1e-12 else 0.0


def measure(out, gt):
    """out / gt: float32 [H,W,3] in 0..255"""
    hp_o, hp_g = high_pass(out), high_pass(gt)
    e_o = float((hp_o ** 2).mean())
    e_g = float((hp_g ** 2).mean())
    var_o, var_g = local_var(gray(out), 5), local_var(gray(gt), 5)

    flat = var_g < 2.0                       # GT 纯色区
    # GT 真实细节区：取方差前 15%
    thr = np.percentile(var_g, 85)
    detail = var_g >= thr

    # 纯色区脏度：输出在该处的高频标准差（GT 该处应接近 0）
    flat_junk = float(hp_o[flat].std()) if flat.sum() > 200 else float("nan")
    flat_ref = float(hp_g[flat].std()) if flat.sum() > 200 else float("nan")
    # 细节区找回率：输出的局部方差 / GT 的局部方差
    rec = float(var_o[detail].mean() / max(var_g[detail].mean(), 1e-6)) if detail.sum() > 200 else float("nan")

    return {
        "hf_ratio": e_o / max(e_g, 1e-9),          # 高频能量比
        "hf_corr": pearson(hp_o, hp_g),            # 高频位置一致性 ← 关键
        "detail_corr": pearson(np.sqrt(var_o), np.sqrt(var_g)),  # 细节分布一致性（开方稳健化）
        "flat_junk": flat_junk,                    # 纯色区脏度（越低越干净）
        "flat_ref": flat_ref,
        "recovery": rec,                           # 细节区找回率
        "flat_ratio": float(flat.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    stu = load_student(os.path.join(ROOT, "models", "nuance-v1.pth"))
    rrdb = []
    for name, fn in (("RealESRGAN二次元", "resrgan_anime6b.pth"), ("APISR-6B", "apisr_rrdb6b_x4.pth")):
        p = os.path.join(W, fn)
        if os.path.exists(p):
            rrdb.append((name, load_rrdb(p)))

    names = sorted(os.listdir(GT))
    # 均匀取样，避免全挤在开头
    step = max(1, len(names) // args.n)
    picks = [names[i] for i in range(0, len(names), step)][: args.n]
    C = args.crop

    acc = {}
    for nm in picks:
        with Image.open(os.path.join(GT, nm)) as im:
            im = im.convert("RGB")
            w, h = im.size
            side = min(w, h)
            if side < C:
                continue
            gt = im.crop(((w - side) // 2, (h - side) // 2,
                          (w - side) // 2 + C, (h - side) // 2 + C))
        a_gt = np.asarray(gt, dtype=np.float32)
        lr = gt.resize((C // 4, C // 4), Image.BICUBIC)
        tens = torch.from_numpy(np.asarray(lr, dtype=np.float32).transpose(2, 0, 1)[None] / 255)

        outs = {"普通放大": np.asarray(lr.resize((C, C), Image.BICUBIC), dtype=np.float32)}
        with torch.inference_mode():
            outs["绘素v1"] = stu(tens).clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255
            for name, net in rrdb:
                outs[name] = net(tens).clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255

        for k, v in outs.items():
            m = measure(v, a_gt)
            acc.setdefault(k, []).append(m)

    order = ["普通放大"] + [n for n, _ in rrdb] + ["绘素v1"]
    order = [o for o in order if o in acc]
    print(f"\n样本 {len(acc[order[0]])} 张，裁剪 {C}px\n")
    hdr = f"{'方法':<18}{'高频能量比':>10}{'高频位置一致':>13}{'细节分布一致':>13}{'纯色区脏度':>11}{'细节找回率':>11}"
    print(hdr)
    print("-" * 78)
    rows = {}
    for k in order:
        a = acc[k]

        def m(f):
            v = [x[f] for x in a if not np.isnan(x[f])]
            return float(np.mean(v)) if v else float("nan")

        rows[k] = {f: m(f) for f in ("hf_ratio", "hf_corr", "detail_corr", "flat_junk", "recovery")}
        print(f"{k:<18}{rows[k]['hf_ratio']:>10.3f}{rows[k]['hf_corr']:>13.4f}"
              f"{rows[k]['detail_corr']:>13.4f}{rows[k]['flat_junk']:>11.3f}{rows[k]['recovery']:>11.3f}")

    a = acc[order[0]]
    ref_flat = float(np.nanmean([x["flat_ref"] for x in a]))
    print(f"\n参考：GT 纯色区高频 σ = {ref_flat:.3f}（输出越接近它，纯色越干净）")
    print("注：高频位置一致 / 细节分布一致 —— 越接近 1 说明补的细节就是 GT 里的那些；")
    print("    明显低于 1 说明模型在编自己的纹理（涂抹重画）。")


if __name__ == "__main__":
    main()
