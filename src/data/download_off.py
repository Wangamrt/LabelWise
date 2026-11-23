"""Tải Open Food Facts food.parquet (~7.7 GB) từ Hugging Face, ghim theo commit.

OFF cập nhật file này nhiều lần mỗi ngày. Nếu tải theo nhánh `main` mà bị đứt rồi
tải tiếp sau khi file đổi, ta sẽ được một file trộn hai phiên bản (hỏng). Vì vậy
script ghim một commit (ghi vào data/raw/off/REVISION), tải tiếp bằng HTTP Range
và kiểm tra sha256 ở cuối.

    python -m src.data.download_off               # dùng REVISION đã ghi, hoặc commit mới nhất
    python -m src.data.download_off --latest      # bỏ commit cũ, lấy commit mới nhất
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

from src.data.net import sha256  # noqa: F401  (cũng bật IPv4 + User-Agent)

REPO = "openfoodfacts/product-database"
FILE = "food.parquet"
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "raw" / "off"
DEST = OUT_DIR / FILE
REV_FILE = OUT_DIR / "REVISION"


def latest_commit() -> str:
    url = f"https://huggingface.co/api/datasets/{REPO}/revision/main"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)["sha"]


def file_info(rev: str) -> tuple[int, str]:
    """(size, sha256) của file tại commit `rev`, lấy từ header của Hub."""
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{rev}/{FILE}"
    req = urllib.request.Request(url, method="HEAD")

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    opener.addheaders = urllib.request._opener.addheaders  # type: ignore[attr-defined]
    try:
        r = opener.open(req, timeout=60)
    except urllib.error.HTTPError as e:  # 302 sang CDN
        r = e
    return int(r.headers["X-Linked-Size"]), r.headers["X-Linked-ETag"].strip('"')


def download_resumable(url: str, dest: Path, size: int, max_attempts: int = 100) -> None:
    for attempt in range(1, max_attempts + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if have >= size:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "ab") as f:
                if have and r.status != 206:
                    raise RuntimeError(f"server không hỗ trợ Range (HTTP {r.status})")
                last = time.time()
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    have += len(chunk)
                    if time.time() - last > 30:
                        print(f"  {have / 1e9:.2f}/{size / 1e9:.2f} GB", flush=True)
                        last = time.time()
        except Exception as e:  # noqa: BLE001
            print(f"  lần {attempt} đứt ở {have / 1e9:.2f} GB: {e}; tải tiếp...", flush=True)
            time.sleep(min(30, 2 * attempt))
    raise RuntimeError("quá số lần thử")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latest", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if REV_FILE.exists() and not args.latest:
        rev = REV_FILE.read_text().split()[0]
    else:
        rev = latest_commit()
        if DEST.exists():
            DEST.unlink()  # file dở của commit khác không dùng tiếp được
    size, want = file_info(rev)
    REV_FILE.write_text(f"{rev}\nsize={size}\nsha256={want}\n")
    print(f"commit {rev[:10]}  size {size / 1e9:.2f} GB  -> {DEST.relative_to(ROOT)}")

    if DEST.exists() and DEST.stat().st_size > size:
        print("File lớn hơn dự kiến -> xóa, tải lại.")
        DEST.unlink()
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{rev}/{FILE}"
    download_resumable(url, DEST, size)

    print("Kiểm tra sha256...", flush=True)
    got = sha256(DEST)
    if got != want:
        sys.exit(f"sha256 KHÔNG khớp ({got} != {want}). Xóa {DEST} rồi chạy lại.")
    print("OK, sha256 khớp.")


if __name__ == "__main__":
    main()
