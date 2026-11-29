"""从 safebooru 采集二次元高清图作为训练 GT。

用法:
  python collect_data.py --meta-only --pages 25     # 只拉元数据，统计筛选率
  python collect_data.py --download --target 800    # 拉元数据并下载图片
"""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request

API = "https://safebooru.org/index.php"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
META = os.path.join(ROOT, "data", "meta.json")


def fetch_page(pid, limit=100, tags="rating:safe"):
    q = urllib.parse.urlencode(
        {"page": "dapi", "s": "post", "q": "index", "json": 1, "limit": limit, "pid": pid, "tags": tags}
    )
    url = f"{API}?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=30).read())
        except Exception as e:
            print(f"  pid={pid} attempt={attempt+1} fail: {str(e)[:80]}")
            time.sleep(3 + attempt * 3)
    return []


def keep(item, min_side=1000, min_pixels=1_300_000):
    try:
        w, h = int(item["width"]), int(item["height"])
    except (KeyError, ValueError):
        return False
    if min(w, h) < min_side:
        return False
    if w * h < min_pixels:
        return False
    if not item.get("file_url", "").lower().split("?")[0].endswith((".png", ".jpg", ".jpeg", ".webp")):
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=25)
    ap.add_argument("--meta-only", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--target", type=int, default=800)
    args = ap.parse_args()

    os.makedirs(RAW, exist_ok=True)
    pool, total_seen = [], 0
    for pid in range(args.pages):
        batch = fetch_page(pid)
        total_seen += len(batch)
        kept = [x for x in batch if keep(x)]
        pool.extend(kept)
        print(f"pid={pid:>3}  got={len(batch):>3}  keep={len(kept):>3}  pool={len(pool)}")
        if len(pool) >= args.target * 1.5:
            break
        time.sleep(1.2)

    print(f"\n扫描 {total_seen} 条，入选 {len(pool)} 条，筛选率 {len(pool)/max(total_seen,1)*100:.1f}%")
    with open(META, "w", encoding="utf-8") as f:
        json.dump(pool, f, ensure_ascii=False, indent=1)
    print(f"元数据写入 {META}")

    if not args.download:
        print("仅元数据模式，未下载图片。")
        return

    ok = 0
    for i, item in enumerate(pool[: args.target]):
        name = f"{item['id']}_{item['hash'][:10]}{os.path.splitext(item['file_url'].split('?')[0])[1]}"
        dst = os.path.join(RAW, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 20000:
            ok += 1
            continue
        try:
            req = urllib.request.Request(item["file_url"], headers={"User-Agent": UA, "Referer": "https://safebooru.org/"})
            data = urllib.request.urlopen(req, timeout=60).read()
            if len(data) < 20000:
                continue
            with open(dst, "wb") as f:
                f.write(data)
            ok += 1
            if ok % 25 == 0:
                print(f"  已下载 {ok}/{args.target}  最新 {name} {len(data)//1024}KB")
        except Exception as e:
            print(f"  下载失败 {name}: {str(e)[:60]}")
        time.sleep(0.6)
    print(f"\n下载完成：{ok} 张 -> {RAW}")


if __name__ == "__main__":
    main()
