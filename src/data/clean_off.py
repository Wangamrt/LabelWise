"""Kiểm chứng và làm sạch sản phẩm Open Food Facts -> data/processed/off_clean.parquet.

Mỗi sản phẩm được gắn:
  - chất lượng từng ảnh (từ quality_check) và cờ ảnh sai loại (CLIP + từ khóa OCR)
  - nut_*: số liệu metadata có xuất hiện trên ảnh dinh dưỡng không (qua OCR, có sửa lỗi OCR)
  - label_basis: nhãn in theo 100 g/ml hay chỉ theo khẩu phần
  - ing_overlap: tỉ lệ từ trong ingredients_text có trong OCR ảnh thành phần
  - usable_*: ảnh nào dùng được cho kho tìm kiếm / evidence
  - eval_nutrition, eval_ingredients: đủ tin cậy để làm đáp án câu hỏi đánh giá

Phụ thuộc: off_products.parquet, quality_off.csv, cache/ocr/off.parquet.

    python -m src.data.clean_off
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.numbers import find_value

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
IMG_DIR = ROOT / "data" / "raw" / "off" / "images"
TYPE_CACHE = ROOT / "cache" / "image_type_off.parquet"
OUT = PROC / "off_clean.parquet"

NUT_FIELDS = ["energy_kcal_100g", "sugars_100g", "fat_100g", "proteins_100g", "salt_100g"]

KW = {
    "nutrition": r"energ|kcal|\bkj\b|calor|năng lượng|nutri|dinh dưỡng|protein|eiwei|\bfat\b|béo|"
                 r"glucid|carbo|sugar|đường|sodium|\bsalt\b|muối|valeurs|nährwert|valori|100 ?g|100 ?ml",
    "ingredients": r"ingr|thành phần|zutat|ingredi|contains|chứa|sugar|đường|salt|muối|water|nước|"
                   r"flour|bột|\boil\b|dầu|milk|sữa|acid|\be ?\d{3}|ins ?\d{3}|"
                   # nhãn châu Âu: Séc, Thổ, Ba Lan, Hà Lan, Croatia, Hungary, Phần Lan, Bắc Âu
                   r"složení|içindekiler|i̇çindekiler|skład|ingrediënten|sastojci|összetevők|ainekset|"
                   r"ingredienser",
}
PER100 = r"100 ?(?:g|ml|gr)\b|per 100|pour 100|trên 100|/ ?100|je 100|100g|100ml|por 100"
SERVING = r"serving|portion|khẩu phần|per can|per pack|per bottle|par portion|per bar"
# "trong 90 g", "per 30g", "pour 25 g": khẩu phần khác 100 (vd 8936036027099 in theo 90 g)
# "/237 ml" (vd Ensure 0070074118659: metadata OFF ghi nhầm giá trị khẩu phần thành /100 ml)
OTHER_BASIS = (r"(?:trong|per|pour|cho|je|por)\s*(?!100\b)\d{1,3}\s*(?:g|ml)\b"
               r"|/\s*(?!100\b)\d{2,4}\s*(?:g|ml)\b")

# CLIP zero-shot: loại ảnh
TYPE_PROMPTS = {
    "nutrition": "a close-up photo of a nutrition facts table on food packaging",
    "ingredients": "a close-up photo of an ingredients list printed on food packaging",
    "front": "the front of a food product package",
    "barcode": "a barcode on a package",
    "other": "a photo of something that is not a food label",
}


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d")


def words(s: str) -> list[str]:
    return re.findall(r"[^\W\d_]{4,}", strip_accents(s or ""))


def clip_image_types(files: list[str]) -> pd.DataFrame:
    """Xác suất loại ảnh theo CLIP, cache lại vì chạy ~1 phút."""
    if TYPE_CACHE.exists():
        cached = pd.read_parquet(TYPE_CACHE)
        if set(files) <= set(cached.file):
            return cached
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(name).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(name)

    def feat(o):
        return torch.nn.functional.normalize(o if torch.is_tensor(o) else o.pooler_output, dim=-1)

    rows = []
    with torch.no_grad():
        t = feat(model.get_text_features(**proc(text=list(TYPE_PROMPTS.values()),
                                                 return_tensors="pt", padding=True).to(dev)))
        for i in range(0, len(files), 64):
            batch = files[i:i + 64]
            ims = [Image.open(IMG_DIR / f).convert("RGB") for f in batch]
            e = feat(model.get_image_features(**proc(images=ims, return_tensors="pt").to(dev)))
            prob = (100 * e @ t.T).softmax(-1).cpu().numpy()
            for f, pr in zip(batch, prob):
                rows.append({"file": f, **{f"p_{k}": float(v) for k, v in zip(TYPE_PROMPTS, pr)}})
    df = pd.DataFrame(rows)
    df["clip_type"] = df[[f"p_{k}" for k in TYPE_PROMPTS]].idxmax(axis=1).str[2:]
    TYPE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TYPE_CACHE, index=False)
    return df


def main() -> None:
    p = pd.read_parquet(PROC / "off_products.parquet")
    q = pd.read_csv(PROC / "quality_off.csv")[["file", "quality", "issues"]]
    ocr = pd.read_parquet(ROOT / "cache" / "ocr" / "off.parquet", columns=["file", "ocr_text", "n_chars"])

    # ---- ảnh: chất lượng + loại ----
    img = q.merge(ocr, on="file", how="left")
    img["product_id"] = img.file.str.rsplit("_", n=1).str[0]
    img["type"] = img.file.str.rsplit("_", n=1).str[1].str.replace(".jpg", "", regex=False)
    text_imgs = img[img.type != "front"].copy()
    types = clip_image_types(text_imgs.file.tolist())
    text_imgs = text_imgs.merge(types[["file", "clip_type"]], on="file", how="left")
    text_imgs["kw_ok"] = [bool(re.search(KW[t], (s or "").lower())) for t, s in
                          zip(text_imgs.type, text_imgs.ocr_text)]
    # Sai loại khi CLIP thấy là mặt trước/mã vạch/khác VÀ OCR không có từ khóa đúng loại.
    # (ảnh dinh dưỡng bị CLIP gọi là "ingredients" và ngược lại là bình thường: nhiều nhãn in chung)
    text_imgs["wrong_type"] = text_imgs.clip_type.isin(["front", "barcode", "other"]) & ~text_imgs.kw_ok
    img = img.merge(text_imgs[["file", "clip_type", "kw_ok", "wrong_type"]], on="file", how="left")
    img["wrong_type"] = img.wrong_type.fillna(False).astype(bool)
    img["usable"] = (img.quality != "poor") & ~img.wrong_type

    wide = img.pivot(index="product_id", columns="type",
                     values=["quality", "usable", "wrong_type", "ocr_text"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    df = p.merge(wide, left_on="product_id", right_index=True, how="left")
    for t in ("front", "ingredients", "nutrition"):
        df[f"usable_{t}"] = df[f"usable_{t}"].fillna(False).astype(bool)

    # ---- dinh dưỡng: metadata vs nhãn ----
    def nut_check(r):
        txt = r.ocr_text_nutrition or ""
        res = {c: find_value(r[c], txt) for c in NUT_FIELDS if pd.notna(r[c]) and r[c] > 0}
        return pd.Series({
            "nut_checked": len(res),
            "nut_matched": sum(v is not None for v in res.values()),
            "nut_matched_fields": ",".join(k.replace("_100g", "") for k, v in res.items() if v),
        })

    df = pd.concat([df, df.apply(nut_check, axis=1)], axis=1)
    low = df.ocr_text_nutrition.fillna("").str.lower()
    has100 = low.str.contains(PER100, regex=True)
    df["label_basis"] = np.select(
        [has100, low.str.contains(SERVING, regex=True) | low.str.contains(OTHER_BASIS, regex=True)],
        ["per100", "serving_only"], "unknown")

    # ---- thành phần: metadata vs nhãn ----
    def overlap(r):
        w = words(r.ingredients_text)
        if len(w) < 3:
            return np.nan
        t = set(words(r.ocr_text_ingredients))
        return sum(x in t for x in w) / len(w)

    df["ing_overlap"] = df.apply(overlap, axis=1)

    # ---- tiêu chí dùng làm đáp án đánh giá ----
    # Số liệu metadata (quy về 100 g/ml) khớp >= 2 con số trên nhãn thì nhãn có cột 100 g/ml,
    # kể cả khi OCR sót chữ "100 g" (label_basis = unknown). Chỉ loại nhãn chắc chắn in theo khẩu phần.
    # Năng lượng phải khớp: số nhỏ (0.8, 7.9) dễ khớp nhầm chữ khác trên nhãn, kcal thì hiếm khi.
    energy_ok = df.nut_matched_fields.str.contains("energy_kcal")
    # Ảnh phải "good": OCR ra chữ rác (nhãn nhăn, chữ nhỏ) vẫn có thể khớp số tình cờ (vd Ensure).
    df["eval_nutrition"] = (df.usable_nutrition & (df.quality_nutrition == "good")
                            & (df.label_basis != "serving_only") & energy_ok
                            & (df.nut_matched >= 2) & (df.nut_matched >= 0.6 * df.nut_checked))
    df["eval_ingredients"] = df.usable_ingredients & (df.ing_overlap >= 0.5)
    df["usable_product"] = df.usable_front & (df.usable_ingredients | df.usable_nutrition)

    df = df.drop(columns=[c for c in df.columns if c.startswith("ocr_text_")])
    df.to_parquet(OUT, index=False)

    # ---- báo cáo ----
    df["group"] = np.where(df.source == "OFF-INTL", "quốc tế",
                           np.where(df.product_id.str.startswith("893")
                                    | df.img_front_key.str.endswith("_vi")
                                    | df.img_ingredients_key.str.endswith("_vi")
                                    | df.img_nutrition_key.str.endswith("_vi"),
                                    "hàng Việt", "VN-nhập khẩu"))
    print(f"-> {OUT.relative_to(ROOT)}\n")
    print("Ảnh sai loại (CLIP + từ khóa):",
          img[img.type != "front"].groupby("type").wrong_type.sum().to_dict())
    print("Ảnh dùng được:", img.groupby("type").usable.mean().map("{:.0%}".format).to_dict())
    print("Cơ sở số liệu trên nhãn dinh dưỡng:", df.label_basis.value_counts().to_dict())
    summary = df.groupby("group").agg(
        san_pham=("product_id", "size"),
        dung_duoc=("usable_product", "sum"),
        dap_an_dinh_duong=("eval_nutrition", "sum"),
        dap_an_thanh_phan=("eval_ingredients", "sum"),
    )
    summary.loc["TỔNG"] = summary.sum()
    print("\n" + summary.to_string())


if __name__ == "__main__":
    main()
