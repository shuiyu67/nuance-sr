"""按严格阈值筛出 GT，复制到 data/gt/，并生成联络表供最终目检。"""
import json
import os
import shutil

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
GT = os.path.join(ROOT, "data", "gt")
CELL, GRID = 160, 10

# 严格阈值（B 档）
TH = dict(color=25, flat_min=0.25, flat_max=0.80, lap=500, edge=0.06)


def main():
    q = {r["file"]: r for r in json.load(open(os.path.join(ROOT, "data", "quality.json"), encoding="utf-8"))}
    m = {r["file"]: r for r in json.load(open(os.path.join(ROOT, "data", "metrics.json"), encoding="utf-8"))}
    os.makedirs(GT, exist_ok=True)
    sel = []
    for f, mm in sorted(m.items()):
        qq = q.get(f)
        if not qq:
            continue
        if mm["color"] < TH["color"] or not (TH["flat_min"] <= mm["flat"] <= TH["flat_max"]):
            continue
        if qq["lap"] < TH["lap"] or mm["edge"] < TH["edge"]:
            continue
        sel.append(f)

    for f in sel:
        dst = os.path.join(GT, f)
        if not os.path.exists(dst):
            shutil.copy2(os.path.join(RAW, f), dst)
    print(f"入选 {len(sel)} 张 -> {GT}")
    with open(os.path.join(ROOT, "data", "gt_list.json"), "w", encoding="utf-8") as fp:
        json.dump(sel, fp, ensure_ascii=False, indent=1)

    # 联络表
    per = GRID * GRID
    for start in range(0, len(sel), per):
        chunk = sel[start:start + per]
        sheet = Image.new("RGB", (CELL * GRID, CELL * GRID), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for i, fn in enumerate(chunk):
            r, c = divmod(i, GRID)
            try:
                with Image.open(os.path.join(GT, fn)) as im:
                    im = im.convert("RGB")
                    im.thumbnail((CELL - 6, CELL - 6))
                    sheet.paste(im, (c * CELL + (CELL - im.width) // 2, r * CELL + (CELL - im.height) // 2))
            except Exception:
                pass
            draw.rectangle([c * CELL + 2, r * CELL + 2, c * CELL + 34, r * CELL + 18], fill=(0, 0, 0))
            draw.text((c * CELL + 5, r * CELL + 4), str(start + i), fill=(255, 220, 0))
        out = os.path.join(ROOT, "data", f"gtsheet_{start//per:02d}.jpg")
        sheet.save(out, quality=92)
        with open(os.path.join(ROOT, "data", f"gtsheet_{start//per:02d}.json"), "w", encoding="utf-8") as fp:
            json.dump(chunk, fp, ensure_ascii=False)
        print(f"{out}  覆盖 index {start}..{start+len(chunk)-1}")


if __name__ == "__main__":
    main()
