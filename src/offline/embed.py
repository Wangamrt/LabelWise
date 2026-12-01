"""Bước offline 4–7 (đề cương 3.1): caption BLIP, CLIP image embedding + FAISS, text embedding e5 + FAISS.

    python -m src.offline.embed caption   # -> cache/captions/blip.parquet (chạy lại build_metadata để gộp vào)
    python -m src.offline.embed clip      # -> cache/clip.npy, cache/clip.faiss
    python -m src.offline.embed text      # -> cache/text.npy, cache/text.faiss
    python -m src.offline.embed all

Hàng thứ i của mọi file .npy/.faiss ứng với img_id thứ i trong cache/index_ids.csv (thứ tự của
metadata.parquet lúc tạo index). Vector đã chuẩn hóa L2, index là IndexFlatIP nên điểm = cosine.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data" / "processed" / "metadata.parquet"
CACHE = ROOT / "cache"
IDS = CACHE / "index_ids.csv"

BLIP = "Salesforce/blip-image-captioning-base"
CLIP = "openai/clip-vit-base-patch32"
E5 = "intfloat/multilingual-e5-base"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEV == "cuda" else torch.float32
OCR_CHARS = 1200  # e5 nhận tối đa 512 token; phần đầu OCR thường đủ ý


def load_image(path: Path, max_side: int = 768) -> Image.Image:
    """Mở ảnh, xoay theo EXIF, chuyển RGB, thu nhỏ (CLIP/BLIP chỉ dùng 224–384px)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((max_side, max_side))
    return im


def batches(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _meta() -> pd.DataFrame:
    if not META.exists():
        raise SystemExit("Thiếu metadata.parquet: chạy python -m src.data.build_metadata trước.")
    return pd.read_parquet(META)


def _save_index(name: str, emb: np.ndarray, ids: list[str]) -> None:
    import faiss
    emb = emb.astype("float32")
    np.save(CACHE / f"{name}.npy", emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(CACHE / f"{name}.faiss"))
    # mọi index phải cùng thứ tự img_id
    if IDS.exists():
        old = pd.read_csv(IDS).img_id.tolist()
        if old != ids:
            print(f"CẢNH BÁO: thứ tự img_id khác {IDS.name}; ghi lại — hãy chạy lại các index còn lại.")
    pd.DataFrame({"img_id": ids}).to_csv(IDS, index=False)
    print(f"{name}: {emb.shape} -> cache/{name}.npy, cache/{name}.faiss")


# ---------- caption ----------

def run_caption(bs: int = 32) -> None:
    from transformers import BlipForConditionalGeneration, BlipProcessor
    m = _meta()
    out = CACHE / "captions" / "blip.parquet"
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["img_id", "caption"])
    todo = m[~m.img_id.isin(done.img_id)]
    if todo.empty:
        print("Đã có đủ caption.")
        return
    proc = BlipProcessor.from_pretrained(BLIP)
    model = BlipForConditionalGeneration.from_pretrained(BLIP, dtype=DTYPE).to(DEV).eval()
    rows = []
    for b in tqdm(list(batches(todo, bs)), desc="BLIP caption"):
        ims = [load_image(ROOT / p, 512) for p in b.image_path]
        inp = proc(images=ims, return_tensors="pt").to(DEV, DTYPE)
        with torch.no_grad():
            ids = model.generate(**inp, max_new_tokens=30, num_beams=3)
        caps = proc.batch_decode(ids, skip_special_tokens=True)
        rows += [{"img_id": i, "caption": c.strip()} for i, c in zip(b.img_id, caps)]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_parquet(out, index=False)
    print(f"{len(rows)} caption mới -> {out.relative_to(ROOT)}")


# ---------- CLIP ----------

def run_clip(bs: int = 64) -> None:
    from transformers import CLIPModel, CLIPProcessor
    m = _meta()
    proc = CLIPProcessor.from_pretrained(CLIP)
    model = CLIPModel.from_pretrained(CLIP, dtype=DTYPE).to(DEV).eval()
    embs = []
    for b in tqdm(list(batches(m.image_path.tolist(), bs)), desc="CLIP"):
        ims = [load_image(ROOT / p, 448) for p in b]
        inp = proc(images=ims, return_tensors="pt").to(DEV)
        with torch.no_grad():
            e = model.get_image_features(pixel_values=inp["pixel_values"].to(DTYPE))
        if not isinstance(e, torch.Tensor):  # transformers mới trả về output object
            e = e.pooler_output
        e = torch.nn.functional.normalize(e.float(), dim=-1)
        embs.append(e.cpu().numpy())
    _save_index("clip", np.concatenate(embs), m.img_id.tolist())


# ---------- text e5 ----------

def passage(r) -> str:
    """Văn bản đại diện cho một ảnh: thông tin sản phẩm + phần riêng theo loại ảnh + OCR."""
    parts = [r.product_name, r.brand, r.category]
    if r.image_type in ("ingredients", "label", "barcode") and isinstance(r.ingredients_text, str):
        parts.append("Thành phần / ingredients: " + r.ingredients_text)
    if r.image_type in ("nutrition", "label", "barcode") and isinstance(r.nutriments, str):
        try:
            nut = json.loads(r.nutriments)
            basis = f" ({r.nutrition_basis})" if isinstance(r.nutrition_basis, str) else ""
            parts.append(f"Dinh dưỡng / nutrition{basis}: " + "; ".join(f"{k} {v}" for k, v in nut.items()))
        except json.JSONDecodeError:
            pass
    if isinstance(r.caption, str):
        parts.append(r.caption)
    if isinstance(r.ocr_text, str):
        parts.append(r.ocr_text.replace("\n", " ")[:OCR_CHARS])
    return "passage: " + " | ".join(str(p) for p in parts if isinstance(p, str) and p.strip())


def encode_e5(texts: list[str], bs: int = 32, model=None, tok=None) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer
    tok = tok or AutoTokenizer.from_pretrained(E5)
    model = model or AutoModel.from_pretrained(E5, dtype=DTYPE).to(DEV).eval()
    dev = next(model.parameters()).device  # theo thiết bị thật của mô hình (registry có thể đặt e5 lên CPU)
    out = []
    for b in tqdm(list(batches(texts, bs)), desc="e5", disable=len(texts) <= bs):
        inp = tok(b, max_length=512, padding=True, truncation=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            h = model(**inp).last_hidden_state
        mask = inp["attention_mask"].unsqueeze(-1).to(h.dtype)
        e = (h * mask).sum(1) / mask.sum(1)  # mean pooling theo hướng dẫn của e5
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def run_text() -> None:
    m = _meta()
    if m.caption.isna().all():
        print("Lưu ý: metadata chưa có caption (chạy caption + build_metadata trước nếu muốn đưa vào).")
    texts = [passage(r) for r in m.itertuples()]
    _save_index("text", encode_e5(texts), m.img_id.tolist())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["caption", "clip", "text", "all"])
    ap.add_argument("--ocr", choices=["easyocr", "vietocr"], default="easyocr",
                    help="truyền cho build_metadata ở bước all")
    a = ap.parse_args()
    if a.step in ("caption", "all"):
        run_caption()
    if a.step == "all":
        from src.data.build_metadata import main as build
        build(["--ocr", a.ocr])  # gộp caption (và OCR đã chọn) vào metadata trước khi tạo text index
    if a.step in ("clip", "all"):
        run_clip()
    if a.step in ("text", "all"):
        run_text()


if __name__ == "__main__":
    main()
