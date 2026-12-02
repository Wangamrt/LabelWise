"""Tạo một BIẾN THỂ kho tri thức với OCR khác cho một số ảnh, KHÔNG đụng vào kho chính thức.

    python -m src.offline.make_ocr_variant vnocr cache/ocr/off_vn_vietocr.parquet --sources OFF-VN
      -> data/processed/metadata_vnocr.parquet + cache/text_vnocr.{npy,faiss}
    LABELWISE_VARIANT=vnocr python -m src.eval.run_eval B5 ...   # đánh giá trên biến thể

Bắt đầu từ data/processed/metadata.parquet hiện hành, thay ocr_text/ocr_conf/n_chars của các ảnh có trong file OCR
mới (khớp theo tên file và nguồn), rồi tính lại text index e5 (văn bản mỗi ảnh có chứa OCR). Index CLIP không đổi.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="tên biến thể (khác rỗng, khác 'easyocr')")
    ap.add_argument("ocr", help="file OCR mới (schema như cache/ocr/<nguồn>.parquet)")
    ap.add_argument("--sources", nargs="+", required=True, help="chỉ thay ảnh thuộc các nguồn này")
    a = ap.parse_args()
    assert a.name and a.name not in ("easyocr",), "tên biến thể không hợp lệ"
    m = pd.read_parquet(PROC / "metadata.parquet")
    v = pd.read_parquet(ROOT / a.ocr)
    v = v[v.error.isna() & v.ocr_text.notna()].set_index("file")
    sel = m.source.isin(a.sources) & m.file.isin(v.index)
    for c in ("ocr_text", "ocr_conf", "n_chars"):
        m.loc[sel, c] = m.loc[sel, "file"].map(v[c]).values
    out = PROC / f"metadata_{a.name}.parquet"
    m.to_parquet(out, index=False)
    print(f"{int(sel.sum())} ảnh thay OCR ({', '.join(a.sources)}) -> {out.relative_to(ROOT)}")

    from src.offline.embed import _save_index, encode_e5, passage
    _save_index(f"text_{a.name}", encode_e5([passage(r) for r in m.itertuples()]), m.img_id.tolist())
    print(f"-> cache/text_{a.name}.{{npy,faiss}}")


if __name__ == "__main__":
    main()
