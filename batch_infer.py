"""批量超分：递归处理目录，保持相对路径，跳过已处理，统计耗时。

用法:
  python batch_infer.py --input D:/图片库 --output D:/输出 --weight nuance-v1.pth
  python batch_infer.py --input D:/图片库 --output D:/输出 --skip-existing --format jpg
"""
import argparse
import os
import time

import torch
from PIL import Image

from sr_infer import infer_image
from train import SRVGGNetCompact

EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def collect(root: str):
    out = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.lower().endswith(EXTS):
                out.append(os.path.join(dp, fn))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--format", choices=["png", "jpg"], default="png")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--suffix", default="_4x")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    net = SRVGGNetCompact()
    sd = torch.load(args.weight, map_location="cpu", weights_only=True)
    net.load_state_dict(sd.get("params", sd))
    n_par = sum(p.numel() for p in net.parameters())
    print(f"模型 {os.path.basename(args.weight)}  参数量 {n_par:,}")

    files = collect(args.input)
    print(f"待处理 {len(files)} 张，输出格式 {args.format}")
    t0 = time.time()
    ok = skip = fail = 0
    for i, p in enumerate(files, 1):
        rel = os.path.relpath(p, args.input)
        stem = os.path.splitext(rel)[0] + args.suffix
        dst = os.path.join(args.output, stem + "." + args.format)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        if args.skip_existing and os.path.exists(dst):
            skip += 1
            continue
        try:
            with Image.open(p) as im:
                out = infer_image(net, im)
            if args.format == "jpg":
                out.convert("RGB").save(dst, quality=95, subsampling=0)
            else:
                out.save(dst)
            ok += 1
        except Exception as e:
            fail += 1
            print(f"  失败 {rel}: {str(e)[:70]}")
        if i % 10 == 0 or i == len(files):
            el = time.time() - t0
            spd = (ok + fail) / max(el, 1e-6)
            eta = (len(files) - i) / max(spd, 1e-6) / 60
            print(f"  {i}/{len(files)}  成功{ok} 跳过{skip} 失败{fail}  "
                  f"{spd:.2f}张/s ETA {eta:.0f}min", flush=True)

    el = time.time() - t0
    print(f"\n完成：成功 {ok} / 跳过 {skip} / 失败 {fail}，耗时 {el/60:.1f} 分钟")
    print(f"输出目录 {args.output}")


if __name__ == "__main__":
    main()
