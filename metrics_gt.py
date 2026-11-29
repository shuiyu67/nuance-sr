"""GT 二级筛选：在 quality.json 基础上补算彩色度、平涂占比、边缘密度，并生成缩略图供人工核看。"""
import json
import os
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
PREV = os.path.join(ROOT, "data", "preview")
OUT = os.path.join(ROOT, "data", "metrics.json")


def metrics(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        small = im.resize((512, 512), Image.BILINEAR)
        a = np.asarray(small, dtype=np.float32)
        g = np.asarray(small.convert("L"), dtype=np.float32)

    # 彩色度: 每个像素 max-min 通道差
    colorfulness = float((a.max(2) - a.min(2)).mean())
    # 平涂占比: 5x5 局部方差的近似（用 3x3 拉普拉斯响应平方的低阈值判定）
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    flat_ratio = float((np.abs(lap) < 2.0).mean())
    # 边缘密度: 强梯度像素占比
    gy, gx = np.gradient(g)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    edge_ratio = float((grad > 20).mean())
    # 色相多样性: 主色相直方图非空 bin 数
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    hue_hist = np.histogram(hsv[..., 0], bins=18, range=(0, 255))[0]
    hue_nonzero = int((hue_hist > hue_hist.sum() * 0.01).sum())
    return {
        "w": w, "h": h, "color": round(colorfulness, 2), "flat": round(flat_ratio, 3),
        "edge": round(edge_ratio, 4), "hue": hue_nonzero,
    }


def main():
    os.makedirs(PREV, exist_ok=True)
    rows = []
    for fn in sorted(os.listdir(RAW)):
        p = os.path.join(RAW, fn)
        try:
            m = metrics(p)
        except Exception as e:
            print("skip", fn, e)
            continue
        m["file"] = fn
        rows.append(m)
        with Image.open(p) as im:
            thumb = im.convert("RGB")
            thumb.thumbnail((640, 640))
            thumb.save(os.path.join(PREV, fn.rsplit(".", 1)[0] + ".jpg"), quality=88)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)

    col = np.array([r["color"] for r in rows])
    flat = np.array([r["flat"] for r in rows])
    edge = np.array([r["edge"] for r in rows])
    hue = np.array([r["hue"] for r in rows])
    print(f"样本 {len(rows)}")
    for name, v in (("彩色度", col), ("平涂占比", flat), ("边缘密度", edge), ("色相多样性", hue)):
        print(f"{name}: min={v.min():.3f} p25={np.percentile(v,25):.3f} 中位={np.median(v):.3f} "
              f"p75={np.percentile(v,75):.3f} max={v.max():.3f}")

    mono = [r for r in rows if r["color"] < 8]
    print(f"\n疑似单色/线稿 (彩色度<8): {len(mono)} 张")
    for r in mono[:6]:
        print(f"   {r['file']:34s} color={r['color']:>6.2f} hue={r['hue']}")
    print(f"\n彩色度最高 5 张:")
    for r in sorted(rows, key=lambda x: -x["color"])[:5]:
        print(f"   {r['file']:34s} color={r['color']:>6.2f} flat={r['flat']:.3f} hue={r['hue']}")
    print(f"\n平涂占比最高 5 张:")
    for r in sorted(rows, key=lambda x: -x["flat"])[:5]:
        print(f"   {r['file']:34s} flat={r['flat']:.3f} color={r['color']:.2f} edge={r['edge']}")


if __name__ == "__main__":
    main()
