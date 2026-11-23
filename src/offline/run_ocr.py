"""OCR ảnh nhãn bằng EasyOCR (vi + en) và lưu cache (đề cương 3.1, bước 3).

Chỉ chạy trên ảnh có chữ: ảnh thành phần/dinh dưỡng của OFF và ảnh tự chụp,
toàn bộ ảnh ViFoodLabel. Kết quả dùng cho:
  - chấm chất lượng ảnh theo khả năng đọc (quality_check),
  - evidence text khi trả lời, và text retrieval.

    python -m src.offline.run_ocr vifoodlabel
    python -m src.offline.run_ocr off
    python -m src.offline.run_ocr self

Kết quả: cache/ocr/<nguồn>.parquet, mỗi dòng một ảnh. Chạy lại thì bỏ qua ảnh đã có.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "vifoodlabel": ROOT / "data" / "raw" / "vifoodlabel" / "images",
    "off": ROOT / "data" / "raw" / "off" / "images",
    "self": ROOT / "data" / "raw" / "self" / "images",
}
OUT_DIR = ROOT / "cache" / "ocr"
MAX_SIDE = 2560  # thu nhỏ ảnh điện thoại 4032px cho nhanh; chữ nhãn vẫn đủ lớn
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def is_text_image(name: str, source: str) -> bool:
    if source == "vifoodlabel":
        return True
    stem = Path(name).stem
    return not stem.endswith("_front")


def ocr_one(reader, path: Path) -> dict:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"file": path.name, "error": "unreadable"}
    h, w = img.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    t = time.time()
    # batch_size: nhận dạng nhiều hộp chữ một lượt trên GPU (mặc định 1 -> GPU chỉ chạy ~10%)
    res = reader.readtext(img, detail=1, paragraph=False, batch_size=16)
    ms = (time.time() - t) * 1000

    boxes, texts, confs = [], [], []
    for box, text, conf in res:
        pts = np.array(box) / scale
        boxes.append(pts.round(1).tolist())
        texts.append(text)
        confs.append(float(conf))
    heights = [float(np.linalg.norm(np.array(b[3]) - np.array(b[0]))) for b in boxes]
    lens = np.array([len(x) for x in texts], dtype=float)
    return {
        "file": path.name,
        "width": w,
        "height": h,
        "n_boxes": len(texts),
        "n_chars": int(lens.sum()),
        # trung bình có trọng số theo số ký tự: hộp chữ dài quan trọng hơn hộp 1 ký tự
        "ocr_conf": float((lens * np.array(confs)).sum() / lens.sum()) if lens.sum() else 0.0,
        "frac_conf_ok": float(np.mean(np.array(confs) >= 0.5)) if confs else 0.0,
        "text_h_med": float(np.median(heights)) if heights else 0.0,
        "ocr_text": "\n".join(texts),
        "ocr_json": json.dumps([{"box": b, "text": s, "conf": round(c, 4)}
                                for b, s, c in zip(boxes, texts, confs)], ensure_ascii=False),
        "ocr_ms": round(ms, 1),
        "error": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=list(SOURCES))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--save-every", type=int, default=100)
    args = ap.parse_args()

    import easyocr  # nạp chậm, chỉ import khi chạy

    out = OUT_DIR / f"{args.source}.parquet"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    have = set(done["file"]) if len(done) else set()

    files = sorted(p for p in SOURCES[args.source].glob("*")
                   if p.suffix.lower() in EXTS and is_text_image(p.name, args.source))
    todo = [p for p in files if p.name not in have][: args.limit]
    print(f"{len(files)} ảnh chữ, đã OCR {len(have)}, cần chạy {len(todo)}")
    if not todo:
        return

    reader = easyocr.Reader(["vi", "en"], gpu=not args.cpu, verbose=False)
    rows = []

    def flush():
        nonlocal done, rows
        if rows:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_parquet(out, index=False)
            rows = []

    for i, p in enumerate(tqdm(todo, unit="img"), 1):
        try:
            rows.append(ocr_one(reader, p))
        except Exception as e:  # noqa: BLE001  (một ảnh lỗi không làm dừng cả lượt)
            rows.append({"file": p.name, "error": f"{type(e).__name__}: {e}"})
        if i % args.save_every == 0:
            flush()
    flush()
    print(f"-> {out.relative_to(ROOT)} ({len(done)} ảnh), "
          f"trung vị {done['ocr_ms'].median():.0f} ms/ảnh")


if __name__ == "__main__":
    main()
