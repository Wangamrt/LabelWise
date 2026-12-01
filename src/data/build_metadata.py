"""Gộp 4 nguồn (ViFoodLabel, OFF-VN, OFF-INTL, tự chụp) thành bảng metadata mỗi dòng một ảnh.

    python -m src.data.build_metadata

Đầu vào: data/processed/{vifoodlabel,off_clean}.parquet, data/raw/self/{manifest,products_self}.csv,
data/processed/quality_*.csv, cache/ocr/*.parquet, cache/image_type_off.parquet.
Đầu ra: data/processed/metadata.parquet (schema đề cương mục 2).

img_id (IMG-0001...) được giữ cố định qua các lần chạy nhờ data/img_ids.csv (đưa vào git, vì câu hỏi
đánh giá trích dẫn theo img_id): ảnh đã có id giữ nguyên, ảnh mới được cấp tiếp số lớn nhất.
Ảnh bị loại khỏi dữ liệu vẫn giữ dòng trong img_ids.csv để không ai dùng lại id đó.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.download_off_images import SIZES, image_url

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
SELF = ROOT / "data" / "raw" / "self"
OUT = PROC / "metadata.parquet"
ID_REGISTRY = ROOT / "data" / "img_ids.csv"

SOURCE_ORDER = ["ViFoodLabel", "OFF-VN", "OFF-INTL", "self"]
TYPE_ORDER = ["front", "ingredients", "nutrition", "label", "barcode", "extra"]
IMAGE_DIRS = {
    "ViFoodLabel": "data/raw/vifoodlabel/images",
    "OFF-VN": "data/raw/off/images",
    "OFF-INTL": "data/raw/off/images",
    "self": "data/raw/self/images",
}

# ViFoodLabel có bộ danh mục riêng -> quy về mã của filter_off; giữ mã gốc ở category_src.
# dried_food lẫn hạt, rong biển, mì khô... nên không gán được một mã chung.
VFL_CATEGORY = {
    "beverage": "beverage",
    "cake": "biscuit_candy",
    "candy": "biscuit_candy",
    "snack": "snack",
    "seasoning": "condiment",
    "dried_food": "other",
    "other": "other",
}

NUT_COLS = ["energy_kcal_100g", "sugars_100g", "fat_100g", "saturated_fat_100g",
            "carbohydrates_100g", "proteins_100g", "salt_100g", "sodium_100g"]

COLUMNS = [
    "img_id", "product_id", "source", "image_type", "file", "image_path",
    "product_name", "brand", "category", "category_src", "quantity", "manufacturer", "origin",
    "ingredients_text", "allergens", "additives", "warnings",
    "nutrition_basis", "nutriments", *NUT_COLS,
    "caption", "ocr_text", "ocr_conf", "n_chars",
    "quality", "quality_issues", "width", "height", "usable", "lang",
    "source_url", "image_url", "license", "split", "eval_nutrition", "eval_ingredients",
]


# ---------- tiện ích ----------

def _list(x) -> list[str]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    return [str(v) for v in list(x) if str(v).strip()]


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None and not (isinstance(v, float) and np.isnan(v))}


def parse_basis(basis) -> tuple[float, str] | None:
    """'100 ml' -> (100.0, 'ml'); '30g' -> (30.0, 'g'); không đọc được -> None."""
    if not isinstance(basis, str):
        return None
    m = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*(g|ml)\s*", basis.lower())
    if not m:
        return None
    return float(m.group(1).replace(",", ".")), m.group(2)


def per100(value, basis) -> float:
    """Quy giá trị theo khẩu phần `basis` về trên 100 g/ml. Không quy được -> NaN."""
    b = parse_basis(basis)
    if b is None or value is None or pd.isna(value) or b[0] <= 0:
        return np.nan
    return round(float(value) * 100.0 / b[0], 4)


def assign_ids(df: pd.DataFrame, registry: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Cấp img_id theo khóa (source, file). Ảnh đã có trong registry giữ id cũ; ảnh mới được cấp
    tiếp theo thứ tự hiện tại của df. Trả về (cột img_id, registry mới)."""
    known = dict(zip(zip(registry.source, registry.file), registry.img_id))
    nums = registry.img_id.str.extract(r"IMG-(\d+)")[0].astype(int)
    nxt = int(nums.max()) + 1 if len(nums) else 1
    ids, new = [], []
    for key in zip(df.source, df.file):
        if key not in known:
            known[key] = f"IMG-{nxt:04d}"
            new.append({"img_id": known[key], "source": key[0], "file": key[1]})
            nxt += 1
        ids.append(known[key])
    reg = pd.concat([registry, pd.DataFrame(new, columns=["img_id", "source", "file"])],
                    ignore_index=True)
    return pd.Series(ids, index=df.index), reg


def _quality(name: str) -> pd.DataFrame:
    q = pd.read_csv(PROC / f"quality_{name}.csv")
    return q[["file", "quality", "issues", "width", "height"]].rename(columns={"issues": "quality_issues"})


OCR_ENGINE = "easyocr"  # đặt bởi --ocr; "vietocr" = dùng cache/ocr/<nguồn>*_vietocr.parquet cho ảnh đã có


def _ocr(name: str) -> pd.DataFrame:
    cols = ["file", "ocr_text", "ocr_conf", "n_chars"]
    o = pd.read_parquet(ROOT / "cache" / "ocr" / f"{name}.parquet", columns=cols)
    if OCR_ENGINE == "vietocr":
        for f in sorted((ROOT / "cache" / "ocr").glob(f"{name}*_vietocr.parquet")):
            v = pd.read_parquet(f, columns=cols + ["error"])
            v = v[v.error.isna() & v.ocr_text.notna()].drop(columns="error")
            o = pd.concat([o[~o.file.isin(v.file)], v], ignore_index=True)  # ảnh có bản VietOCR thì thay
            print(f"OCR {name}: {len(v)} ảnh dùng VietOCR ({f.name})")
    return o


# ---------- từng nguồn ----------

def from_vifoodlabel() -> pd.DataFrame:
    v = pd.read_parquet(PROC / "vifoodlabel.parquet")
    rows = []
    for r in v.itertuples():
        try:
            nut = json.loads(r.nutrition_json) if isinstance(r.nutrition_json, str) else {}
        except json.JSONDecodeError:
            nut = {}
        rows.append({
            "product_id": f"VFL-{r.vfl_id}",
            "source": "ViFoodLabel",
            "image_type": "label",
            "file": r.file,
            "product_name": r.product_name,
            "brand": None,
            "category": VFL_CATEGORY.get(r.category, "other"),
            "category_src": r.category,
            "quantity": r.net_weight,
            "manufacturer": r.manufacturer,
            "origin": r.origin,
            # mỗi mục gốc thường còn dấu phẩy/chấm ở cuối -> bỏ trước khi nối
            "ingredients_text": ", ".join(s.strip().rstrip(",;.").strip()
                                          for s in _list(r.ingredients)) or None,
            "allergens": [],
            "additives": _list(r.additives),
            "warnings": _list(r.warnings),
            "nutrition_basis": None,  # nhãn gốc, đơn vị nằm trong từng giá trị
            "nutriments": json.dumps(nut, ensure_ascii=False) if nut else None,
            "lang": "vi",
            "source_url": r.source_url,
            "image_url": None,
            "license": r.license,
            "split": r.split,
        })
    df = pd.DataFrame(rows)
    df = df.merge(_quality("vifoodlabel"), on="file", how="left")
    df = df.merge(_ocr("vifoodlabel"), on="file", how="left")
    df["usable"] = df.quality.ne("poor")
    return df


def from_off() -> pd.DataFrame:
    o = pd.read_parquet(PROC / "off_clean.parquet")
    rows = []
    for r in o.itertuples():
        nut = _clean({c: getattr(r, c) for c in NUT_COLS})
        for t in ("front", "ingredients", "nutrition"):
            key, rev = getattr(r, f"img_{t}_key"), getattr(r, f"img_{t}_rev")
            rows.append({
                "product_id": r.product_id,
                "source": r.source,
                "image_type": t,
                "file": f"{r.product_id}_{t}.jpg",
                "product_name": r.product_name,
                "brand": r.brand,
                "category": r.category,
                "category_src": r.category,
                "quantity": r.quantity,
                "manufacturer": None,
                "origin": None,
                "ingredients_text": r.ingredients_text,
                "allergens": _list(r.allergens),
                "additives": _list(r.additives),
                "warnings": _list(r.traces),
                "nutrition_basis": "100g",
                "nutriments": json.dumps(nut) if nut else None,
                **{c: getattr(r, c) for c in NUT_COLS},
                # ngôn ngữ trên ảnh lấy theo hậu tố key (nutrition_fr -> fr), không theo lang của SP
                "lang": key.rsplit("_", 1)[-1] if "_" in key else r.lang,
                "source_url": r.source_url,
                "image_url": image_url(r.product_id, key, int(rev), SIZES[t]),
                "license": r.license,
                "split": None,
                "usable": bool(r.usable_product and getattr(r, f"usable_{t}")
                               and not getattr(r, f"wrong_type_{t}")),
                "eval_nutrition": bool(r.eval_nutrition),
                "eval_ingredients": bool(r.eval_ingredients),
            })
    df = pd.DataFrame(rows)
    df = df.merge(_quality("off"), on="file", how="left")
    df = df.merge(_ocr("off"), on="file", how="left")  # OCR chỉ có cho ảnh thành phần/dinh dưỡng
    return df


def from_self() -> pd.DataFrame:
    m = pd.read_csv(SELF / "manifest.csv", dtype={"product_id": str})
    m = m[m.out_file.notna()][["out_file", "product_id", "type"]].rename(
        columns={"out_file": "file", "type": "image_type"})
    p = pd.read_csv(SELF / "products_self.csv", dtype={"product_id": str})
    p = p.set_index("product_id")
    rows = []
    for r in m.itertuples():
        pr = p.loc[r.product_id]
        basis = pr.nutrition_basis
        raw = _clean({"energy_kcal": pr.energy_kcal, "proteins_g": pr.protein_g, "fat_g": pr.fat_g,
                      "carbohydrates_g": pr.carbohydrate_g, "sugars_g": pr.sugars_g,
                      "sodium_mg": pr.sodium_mg})
        sodium_g = pr.sodium_mg / 1000 if pd.notna(pr.sodium_mg) else np.nan
        rows.append({
            "product_id": r.product_id,
            "source": "self",
            "image_type": r.image_type,
            "file": r.file,
            "product_name": pr.product_name,
            "brand": pr.brand,
            "category": pr.category,
            "category_src": pr.category,
            "quantity": pr.net_weight,
            "manufacturer": None,
            "origin": pr.origin,
            "ingredients_text": pr.ingredients_text,
            "allergens": [pr.allergen_warning] if isinstance(pr.allergen_warning, str) else [],
            "additives": [],
            "warnings": [],
            "nutrition_basis": basis.replace(" ", "") if isinstance(basis, str) else None,
            "nutriments": json.dumps(raw) if raw else None,
            "energy_kcal_100g": per100(pr.energy_kcal, basis),
            "sugars_100g": per100(pr.sugars_g, basis),
            "fat_100g": per100(pr.fat_g, basis),
            "carbohydrates_100g": per100(pr.carbohydrate_g, basis),
            "proteins_100g": per100(pr.protein_g, basis),
            "sodium_100g": per100(sodium_g, basis),
            "lang": "vi",
            "source_url": pr.source_url,
            "image_url": None,
            "license": pr.license,
            "split": None,
        })
    df = pd.DataFrame(rows)
    df = df.merge(_quality("self"), on="file", how="left")
    df = df.merge(_ocr("self"), on="file", how="left")
    df["usable"] = df.quality.ne("poor") & df.image_type.ne("extra")
    return df


# ---------- gộp ----------

def build() -> pd.DataFrame:
    df = pd.concat([from_vifoodlabel(), from_off(), from_self()], ignore_index=True)
    dup = df.duplicated(["source", "file"], keep=False)
    if dup.any():
        raise ValueError(f"Trùng (source, file):\n{df.loc[dup, ['source', 'file']]}")

    df["_s"] = df.source.map({s: i for i, s in enumerate(SOURCE_ORDER)})
    df["_t"] = df.image_type.map({t: i for i, t in enumerate(TYPE_ORDER)}).fillna(len(TYPE_ORDER))
    df = df.sort_values(["_s", "product_id", "_t", "file"]).drop(columns=["_s", "_t"])
    df = df.reset_index(drop=True)

    df["image_path"] = df.source.map(IMAGE_DIRS) + "/" + df.file
    missing = ~df.image_path.map(lambda p: (ROOT / p).is_file())
    if missing.any():
        print(f"CẢNH BÁO: {missing.sum()} ảnh không thấy file, vd {df.image_path[missing].head(3).tolist()}")
    for c in ("eval_nutrition", "eval_ingredients"):
        df[c] = df[c].astype("boolean")
    df["usable"] = df.usable.fillna(False).astype(bool)

    registry = (pd.read_csv(ID_REGISTRY, dtype=str) if ID_REGISTRY.exists()
                else pd.DataFrame(columns=["img_id", "source", "file"]))
    df["img_id"], registry = assign_ids(df, registry)
    registry.to_csv(ID_REGISTRY, index=False)

    # caption sinh ở bước offline (python -m src.offline.embed caption), gộp vào nếu đã có
    caps = ROOT / "cache" / "captions" / "blip.parquet"
    df["caption"] = (df.img_id.map(pd.read_parquet(caps).set_index("img_id").caption)
                     if caps.exists() else None)
    return df[COLUMNS]


def main(argv: list[str] | None = None) -> None:
    import argparse
    global OCR_ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", choices=["easyocr", "vietocr"], default="easyocr",
                    help="vietocr: thay OCR bằng kết quả run_ocr_vietocr cho những ảnh đã có")
    OCR_ENGINE = ap.parse_args(argv).ocr
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"{len(df)} ảnh, {df.product_id.nunique()} sản phẩm -> {OUT.relative_to(ROOT)}")
    print(df.groupby(["source", "image_type"]).size().unstack(fill_value=0))
    print("usable:", int(df.usable.sum()), "| có OCR:", int(df.ocr_text.notna().sum()),
          "| quality:", df.quality.value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
