"""OCR lại kho bằng EasyOCR (tìm vùng chữ) + VietOCR (đọc chữ) — bộ tốt nhất trong so sánh CER
(results/ocr_cer.csv: CER nhận dạng 8,1% so với 16,8% của EasyOCR).

    python -m src.offline.run_ocr_vietocr self          # -> cache/ocr/self_vietocr.parquet
    python -m src.offline.run_ocr_vietocr off --vn-only # chỉ ảnh OFF-VN
    python -m src.data.build_metadata --ocr vietocr     # dùng kết quả này thay EasyOCR khi có

Khác run_ocr: văn bản được gom theo DÒNG (tên chất và giá trị cùng một dòng, như trên bảng dinh dưỡng),
thay vì mỗi khung chữ một dòng. Cùng schema với cache/ocr/<nguồn>.parquet; chạy lại thì bỏ qua ảnh đã có.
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

from src.eval.ocr_cer import MAX_SIDE, _easyocr_reader, _vietocr, imread, reading_order
from src.offline.run_ocr import SOURCES, is_text_image

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "cache" / "ocr"


def ocr_one(reader, viet, path: Path) -> dict:
    img = imread(path)
    if img is None:
        return {"file": path.name, "error": "unreadable"}
    h, w = img.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    t = time.time()
    hor, free = reader.detect(small)
    boxes = [(b[0], b[2], b[1], b[3]) for b in hor[0]]
    boxes += [(*np.array(p).min(0), *np.array(p).max(0)) for p in free[0]]
    boxes = [tuple(float(v) / s for v in b) for b in boxes if b[2] > b[0] and b[3] > b[1]]
    crops, keep = [], []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        c = img[int(max(0, y0)):int(min(h, y1)), int(max(0, x0)):int(min(w, x1))]
        if c.size and min(c.shape[:2]) >= 4:
            crops.append(c)
            keep.append(i)
    texts, probs = [], []
    from PIL import Image
    for k in range(0, len(crops), 64):
        ims = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops[k:k + 64]]
        tt, pp = viet.predict_batch(ims, return_prob=True)
        texts += tt
        probs += [float(p) for p in pp]
    ms = (time.time() - t) * 1000
    items = [(*boxes[i], t) for i, t in zip(keep, texts) if t.strip()]
    conf = [p for p, t in zip(probs, texts) if t.strip()]
    heights = [b[3] - b[1] for b in items]
    text = reading_order(items)
    return {
        "file": path.name, "width": w, "height": h, "n_boxes": len(items), "n_chars": len(text),
        "ocr_conf": float(np.mean(conf)) if conf else 0.0,
        "frac_conf_ok": float(np.mean([c >= 0.5 for c in conf])) if conf else 0.0,
        "text_h_med": float(np.median(heights)) if heights else 0.0,
        "ocr_text": text,
        "ocr_json": json.dumps([{"box": [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]],
                                 "text": b[4], "conf": round(c, 4)} for b, c in zip(items, conf)],
                               ensure_ascii=False),
        "ocr_ms": round(ms, 1), "error": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=list(SOURCES))
    ap.add_argument("--vn-only", action="store_true", help="OFF: chỉ ảnh của sản phẩm OFF-VN")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    files = sorted(p for p in SOURCES[a.source].iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and is_text_image(p.name, a.source))
    if a.vn_only:
        vn = set(pd.read_parquet(ROOT / "data" / "processed" / "off_clean.parquet").query("source == 'OFF-VN'").product_id)
        files = [f for f in files if f.name.split("_")[0] in vn]
        out = OUT_DIR / f"{a.source}_vn_vietocr.parquet"
    else:
        out = OUT_DIR / f"{a.source}_vietocr.parquet"
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    todo = [f for f in files if done.empty or f.name not in set(done.file)][:a.limit]
    print(f"{len(todo)} ảnh cần OCR -> {out.relative_to(ROOT)}", flush=True)
    if not todo:
        return
    reader, viet = _easyocr_reader(), _vietocr()
    rows = []
    for i, f in enumerate(tqdm(todo)):
        try:
            rows.append(ocr_one(reader, viet, f))
        except Exception as ex:  # một ảnh lỗi không làm dừng cả lượt
            rows.append({"file": f.name, "error": repr(ex)[:200]})
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            rows = []
            done.to_parquet(out, index=False)
    print(f"{len(done)} ảnh -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
