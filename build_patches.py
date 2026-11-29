"""把 GT 图切成 512x512 重叠块，供训练时随机裁 192 并在线退化。

重叠步长 384，保证随机裁剪有足够上下文；过滤近空白块。
"""
import json
import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(ROOT, "data", "gt_clean")
OUT = os.path.join(ROOT, "data", "patches")
SIZE, STRIDE = 512, 384


def is_informative(a: np.ndarray) -> bool:
    g = np.asarray(Image.fromarray(a).convert("L"), dtype=np.float32)
    if g.std() < 12:          # 近纯色
        return False
    edge = np.abs(np.gradient(g)[0]).mean() + np.abs(np.gradient(g)[1]).mean()
    return edge > 1.5         # 太干净没有内容


def main():
    os.makedirs(OUT, exist_ok=True)
    files = json.load(open(os.path.join(ROOT, "data", "gt_final.json"), encoding="utf-8"))
    n_img = n_patch = n_skip = 0
    meta = []
    for fn in files:
        p = os.path.join(GT, fn)
        try:
            im = Image.open(p).convert("RGB")
        except Exception as e:
            print("skip", fn, e)
            continue
        w, h = im.size
        n_img += 1
        if w < SIZE or h < SIZE:
            im2 = im.resize((max(w, SIZE), max(h, SIZE)), Image.BICUBIC)
            tiles = [(0, 0, im2)]
        else:
            tiles = []
            for y in range(0, h - SIZE + 1, STRIDE):
                for x in range(0, w - SIZE + 1, STRIDE):
                    tiles.append((x, y, im.crop((x, y, x + SIZE, y + SIZE))))
            if not tiles:
                tiles = [(0, 0, im.crop((0, 0, SIZE, SIZE)))]
        for i, (x, y, t) in enumerate(tiles):
            arr = np.asarray(t)
            if not is_informative(arr):
                n_skip += 1
                continue
            name = f"{os.path.splitext(fn)[0]}_{x}_{y}.png"
            t.save(os.path.join(OUT, name))
            meta.append(name)
            n_patch += 1
    with open(os.path.join(ROOT, "data", "patch_list.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    total = sum(os.path.getsize(os.path.join(OUT, m)) for m in meta)
    print(f"图片 {n_img} 张 -> 块 {n_patch} 个（跳过空白 {n_skip}）")
    print(f"体积 {total/2**20:.0f} MB -> {OUT}")


if __name__ == "__main__":
    main()
