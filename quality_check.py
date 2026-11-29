"""对采集到的 600 张 GT 做质检：分辨率、锐度、压缩率统计，输出最好/最差样本供人工核看。"""
import json
import os
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "quality.json")


def lap_var(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float((lap ** 2).mean())


def main():
    rows = []
    bad = 0
    for fn in sorted(os.listdir(RAW)):
        p = os.path.join(RAW, fn)
        try:
            with Image.open(p) as im:
                w, h = im.size
                fmt = im.format
                g = np.asarray(im.convert("L").resize((min(w, 1024), min(h, 1024)), Image.BILINEAR))
                rgb = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32)
        except Exception:
            bad += 1
            continue
        size = os.path.getsize(p)
        rows.append(
            {
                "file": fn,
                "w": w,
                "h": h,
                "fmt": fmt,
                "kb": round(size / 1024, 1),
                "bpp": round(size * 8 / (w * h), 3),
                "lap": round(lap_var(g), 1),
                "sat": round(float(rgb.std(axis=2).mean()), 1),
            }
        )

    ws = np.array([r["w"] for r in rows])
    hs = np.array([r["h"] for r in rows])
    laps = np.array([r["lap"] for r in rows])
    bpps = np.array([r["bpp"] for r in rows])
    print(f"可读 {len(rows)} / 损坏 {bad}")
    print(f"宽  min/中位/max = {ws.min()} / {int(np.median(ws))} / {ws.max()}")
    print(f"高  min/中位/max = {hs.min()} / {int(np.median(hs))} / {hs.max()}")
    print(f"锐度(拉普拉斯方差) min/中位/max = {laps.min():.1f} / {np.median(laps):.1f} / {laps.max():.1f}")
    print(f"压缩率 bpp min/中位/max = {bpps.min():.2f} / {np.median(bpps):.2f} / {bpps.max():.2f}")
    print(f"格式分布: {dict((f, sum(1 for r in rows if r['fmt'] == f)) for f in {r['fmt'] for r in rows})}")
    print(f"锐度 < 50 的模糊候选: {int((laps < 50).sum())} 张")
    print(f"bpp < 0.15 的过度压缩候选: {int((bpps < 0.15).sum())} 张")

    rows.sort(key=lambda r: r["lap"])
    print("\n--- 最糊 5 张 ---")
    for r in rows[:5]:
        print(f"  {r['file']:34s} {r['w']}x{r['h']} lap={r['lap']:>7.1f} bpp={r['bpp']:.2f}")
    print("\n--- 最锐 5 张 ---")
    for r in rows[-5:]:
        print(f"  {r['file']:34s} {r['w']}x{r['h']} lap={r['lap']:>7.1f} bpp={r['bpp']:.2f}")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"\n明细写入 {OUT}")


if __name__ == "__main__":
    main()
