"""Tải ViFoodLabel (Mendeley Data, CC BY-NC 4.0) về data/raw/vifoodlabel/.

Duyệt toàn bộ cây thư mục của dataset qua public API, tải từng file,
kiểm tra sha256 và bỏ qua file đã tải đúng, nên chạy lại được khi bị đứt.

    python -m src.data.download_vifoodlabel              # tải hết (~2 GB)
    python -m src.data.download_vifoodlabel --no-images  # chỉ metadata/nhãn
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.data.net import fetch, sha256

DATASET_ID = "v97x4ys84h"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "vifoodlabel"


def get_json(url: str, retries: int = 4):
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            print(f"  retry {url}: {e}", file=sys.stderr)
            time.sleep(2 ** i)


def list_files(version: int) -> list[tuple[Path, dict]]:
    folders = get_json(f"{API}/folders/{version}")
    by_id = {f["id"]: f for f in folders}

    def rel_path(fid: str) -> Path:
        parts = []
        while fid:
            f = by_id[fid]
            parts.append(f["name"])
            fid = f.get("parent_id")
        return Path(*reversed(parts))

    out = []
    for fid in ["root", *by_id]:
        files = get_json(f"{API}/files?folder_id={fid}&version={version}")
        base = Path() if fid == "root" else rel_path(fid)
        out += [(base / f["filename"], f) for f in files]
    return out


def download(rel: Path, meta: dict) -> str:
    dest = OUT / rel
    want = meta["content_details"]["sha256_hash"]
    if dest.exists() and sha256(dest) == want:
        return "skip"
    try:
        fetch(meta["content_details"]["download_url"], dest)
    except Exception as e:  # noqa: BLE001
        return f"FAIL {e}"
    if sha256(dest) != want:
        dest.unlink()
        return "FAIL sha256 mismatch"
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1,
                    help="v1 có đủ images/processed/label_studio/docs")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    files = list_files(args.version)
    if args.no_images:
        files = [(p, m) for p, m in files if p.parts[0] != "images"]
    total = sum(m["size"] for _, m in files) / 1e6
    print(f"{len(files)} files, {total:.0f} MB -> {OUT}")

    done = fails = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(download, p, m): p for p, m in files}
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res.startswith("FAIL"):
                fails += 1
                print(f"  {futs[fut]}: {res}", file=sys.stderr)
            if done % 50 == 0 or done == len(files):
                print(f"  {done}/{len(files)} (fail {fails})", flush=True)
    print("Xong." if not fails else f"Còn {fails} file lỗi, chạy lại script để tải tiếp.")


if __name__ == "__main__":
    main()
