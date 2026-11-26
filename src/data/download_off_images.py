"""Tải ảnh Open Food Facts cho các sản phẩm trong data/processed/off_products.parquet.

- front: bản 400px (đủ cho CLIP/BLIP)
- ingredients, nutrition: bản full (cần độ phân giải cho OCR)
Tải tuần tự, có nghỉ giữa các request (tôn trọng server OFF); chạy lại sẽ bỏ qua ảnh đã có.

    python -m src.data.download_off_images [--limit 50] [--delay 0.3]
Ảnh lưu: data/raw/off/images/<barcode>_<front|ingredients|nutrition>.jpg
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.data.net import fetch

ROOT = Path(__file__).resolve().parents[2]
PRODUCTS = ROOT / "data" / "processed" / "off_products.parquet"
OUT = ROOT / "data" / "raw" / "off" / "images"
BASE = "https://images.openfoodfacts.org/images/products"
SIZES = {"front": "400", "ingredients": "full", "nutrition": "full"}


def product_folder(code: str) -> str:
    """Quy tắc thư mục ảnh của OFF: mã > 8 số được pad 13 số và chia 3/3/3/còn lại."""
    if len(code) <= 8:
        return code
    code = code.zfill(13)
    return f"{code[:3]}/{code[3:6]}/{code[6:9]}/{code[9:]}"


def image_url(code: str, key: str, rev: int, size: str) -> str:
    return f"{BASE}/{product_folder(code)}/{key}.{rev}.{size}.jpg"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="chỉ tải N sản phẩm đầu (thử nghiệm)")
    ap.add_argument("--delay", type=float, default=0.3, help="giây nghỉ giữa các request")
    args = ap.parse_args()

    df = pd.read_parquet(PRODUCTS)
    if args.limit:
        df = df.head(args.limit)

    jobs = []
    for r in df.itertuples(index=False):
        for t, size in SIZES.items():
            key, rev = getattr(r, f"img_{t}_key"), getattr(r, f"img_{t}_rev")
            if key and rev is not None and not pd.isna(rev):
                jobs.append((OUT / f"{r.product_id}_{t}.jpg",
                             image_url(r.product_id, key, int(rev), size)))

    todo = [(d, u) for d, u in jobs if not d.exists()]
    print(f"{len(jobs)} ảnh, đã có {len(jobs) - len(todo)}, cần tải {len(todo)}")
    fails = []
    for dest, url in tqdm(todo, unit="img"):
        try:
            fetch(url, dest)
        except Exception as e:  # noqa: BLE001
            fails.append((dest.name, url, str(e)))
        time.sleep(args.delay)

    if fails:
        log = OUT.parent / "image_failures.tsv"
        log.write_text("\n".join("\t".join(f) for f in fails), encoding="utf-8")
        print(f"{len(fails)} ảnh lỗi, xem {log.relative_to(ROOT)}", file=sys.stderr)
    print("Xong.")


if __name__ == "__main__":
    main()
