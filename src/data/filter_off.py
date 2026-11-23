"""Lọc Open Food Facts (food.parquet) thành danh sách sản phẩm ứng viên.

Tiêu chí (đề cương mục 2):
  - có đủ 3 ảnh đã chọn: front_*, ingredients_*, nutrition_*
  - có tên sản phẩm, có thành phần dạng văn bản
  - có năng lượng (kcal) và đường trên 100 g/ml
Chia 2 nhóm: OFF-VN (countries_tags chứa en:vietnam) và OFF quốc tế (nhãn tiếng Anh),
nhóm quốc tế lấy mẫu cân bằng theo danh mục.

    python -m src.data.filter_off --intl 700
Kết quả: data/processed/off_products.parquet (+ in thống kê)
"""
from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "raw" / "off" / "food.parquet"
OUT = ROOT / "data" / "processed" / "off_products.parquet"
# Danh sách SP đã chọn, đưa vào git để tái tạo đúng tập (chỉ mã vạch + nguồn)
SELECTION = ROOT / "data" / "off_selection.csv"

# danh mục ưu tiên (đề cương: sữa, đồ uống, snack, mì, gia vị, bánh kẹo) -> tag OFF
CATEGORY_MAP = {
    "dairy": ["en:dairies", "en:milks", "en:yogurts", "en:plant-based-milk-alternatives"],
    "beverage": ["en:beverages"],
    "noodle": ["en:instant-noodles", "en:noodles", "en:pastas"],
    "snack": ["en:salty-snacks", "en:chips-and-fries", "en:crackers"],
    "biscuit_candy": ["en:biscuits-and-cakes", "en:biscuits", "en:confectioneries",
                      "en:chocolates", "en:candies"],
    "condiment": ["en:condiments", "en:sauces", "en:seasonings", "en:fats", "en:vegetable-oils"],
    "canned_cereal": ["en:canned-foods", "en:breakfast-cereals", "en:frozen-foods"],
}

SQL = """
WITH base AS (
  SELECT
    code,
    product_name,
    brands,
    categories_tags,
    countries_tags,
    lang,
    quantity,
    serving_size,
    nutrition_data_per,
    ingredients_text,
    allergens_tags,
    traces_tags,
    additives_tags,
    labels_tags,
    scans_n,
    completeness,
    list_filter(images, lambda x: regexp_matches(x.key, '^front_'))       AS img_front,
    list_filter(images, lambda x: regexp_matches(x.key, '^ingredients_')) AS img_ingr,
    list_filter(images, lambda x: regexp_matches(x.key, '^nutrition_'))   AS img_nutr,
    list_filter(nutriments, lambda x: x.name = 'energy-kcal')[1]."100g"   AS energy_kcal_100g,
    list_filter(nutriments, lambda x: x.name = 'sugars')[1]."100g"        AS sugars_100g,
    list_filter(nutriments, lambda x: x.name = 'fat')[1]."100g"           AS fat_100g,
    list_filter(nutriments, lambda x: x.name = 'saturated-fat')[1]."100g" AS saturated_fat_100g,
    list_filter(nutriments, lambda x: x.name = 'carbohydrates')[1]."100g" AS carbohydrates_100g,
    list_filter(nutriments, lambda x: x.name = 'proteins')[1]."100g"      AS proteins_100g,
    list_filter(nutriments, lambda x: x.name = 'salt')[1]."100g"          AS salt_100g,
    list_filter(nutriments, lambda x: x.name = 'sodium')[1]."100g"        AS sodium_100g,
    coalesce(list_contains(countries_tags, 'en:vietnam'), false)       AS is_vn
  FROM read_parquet('{src}')
  WHERE coalesce(obsolete, false) = false
)
SELECT * FROM base
WHERE len(img_front) > 0 AND len(img_ingr) > 0 AND len(img_nutr) > 0
  AND len(list_filter(product_name, lambda x: length(trim(x.text)) > 0)) > 0
  AND len(list_filter(ingredients_text, lambda x: length(trim(x.text)) > 10)) > 0
  AND energy_kcal_100g IS NOT NULL AND sugars_100g IS NOT NULL
  AND (is_vn OR lang = 'en')
"""


def pick_lang_text(items, prefer: list[str]) -> str | None:
    """product_name / ingredients_text là list {lang, text}; chọn theo thứ tự ưu tiên."""
    if items is None:
        return None
    items = [x for x in items if x and x.get("text") and x["text"].strip()]
    for lang in prefer:
        for x in items:
            if x["lang"] == lang:
                return clean_text(x["text"])
    return clean_text(items[0]["text"]) if items else None


_TAG = re.compile(r"<[^>]+>")


def clean_text(s: str) -> str:
    """OFF nhúng HTML vào văn bản, vd <span class="allergen">Wheat</span> -> bỏ thẻ, giải mã &amp;."""
    s = html.unescape(_TAG.sub("", s))
    return re.sub(r"[ \t]+", " ", s).strip()


def pick_image(imgs, prefer: list[str]) -> dict | None:
    """Chọn ảnh đã-chọn theo ngôn ngữ ưu tiên, ví dụ front_vi > front_en > bất kỳ."""
    if imgs is None or len(imgs) == 0:
        return None
    by_lang = {x["key"].split("_", 1)[1]: x for x in imgs}
    for lang in prefer:
        if lang in by_lang:
            return by_lang[lang]
    return imgs[0]


def as_list(v) -> list:
    """Cột list của parquet có thể là None, pd.NA hoặc mảng numpy."""
    try:
        return [] if v is None or v is pd.NA else list(v)
    except TypeError:
        return []


def category_of(tags) -> str:
    tags = set(as_list(tags))
    for cat, keys in CATEGORY_MAP.items():
        if tags & set(keys):
            return cat
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--intl", type=int, default=700, help="số SP quốc tế tối đa")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reselect", action="store_true",
                    help="bỏ danh sách ghim, chọn lại (sẽ phải tải ảnh/OCR cho SP mới)")
    args = ap.parse_args()

    con = duckdb.connect()
    con.sql("SET preserve_insertion_order = false")
    df = con.sql(SQL.format(src=SRC.as_posix())).df()
    print(f"Qua bộ lọc: {len(df)} SP (VN {int(df.is_vn.sum())}, en {int((~df.is_vn).sum())})")

    rows = []
    for r in df.itertuples(index=False):
        prefer = ["vi", "en"] if r.is_vn else ["en"]
        imgs = {t: pick_image(getattr(r, f"img_{s}"), prefer)
                for t, s in [("front", "front"), ("ingredients", "ingr"), ("nutrition", "nutr")]}
        rows.append({
            "product_id": r.code,
            "source": "OFF-VN" if r.is_vn else "OFF-INTL",
            "product_name": pick_lang_text(r.product_name, prefer),
            "brand": r.brands,
            "category": category_of(r.categories_tags),
            "categories_tags": as_list(r.categories_tags),
            "lang": r.lang,
            "quantity": r.quantity,
            "serving_size": r.serving_size,
            "nutrition_data_per": r.nutrition_data_per,
            "ingredients_text": pick_lang_text(r.ingredients_text, prefer),
            "allergens": as_list(r.allergens_tags),
            "traces": as_list(r.traces_tags),
            "additives": as_list(r.additives_tags),
            "labels": as_list(r.labels_tags),
            **{c: getattr(r, c) for c in ["energy_kcal_100g", "sugars_100g", "fat_100g",
                                          "saturated_fat_100g", "carbohydrates_100g",
                                          "proteins_100g", "salt_100g", "sodium_100g"]},
            **{f"img_{t}_key": (v["key"] if v else None) for t, v in imgs.items()},
            **{f"img_{t}_rev": (int(v["rev"]) if v and v["rev"] is not None else None)
               for t, v in imgs.items()},
            "scans_n": r.scans_n,
            "completeness": r.completeness,
            "license": "ODbL (data) / CC BY-SA 3.0 (images)",
            "source_url": f"https://world.openfoodfacts.org/product/{r.code}",
        })
    out = pd.DataFrame(rows)

    if SELECTION.exists() and not args.reselect:
        # Danh sách đã ghim (có trong git): ảnh và OCR đã làm cho đúng tập này.
        keep = pd.read_csv(SELECTION, dtype=str)["product_id"]
        final = out.set_index("product_id").loc[keep].reset_index()
        print(f"Dùng danh sách ghim {SELECTION.relative_to(ROOT)} ({len(final)} SP)")
    else:
        vn = out[out.source == "OFF-VN"]
        intl = out[out.source == "OFF-INTL"]
        # quốc tế: ưu tiên danh mục mục tiêu, chia đều, trong mỗi danh mục ưu tiên SP được quét nhiều.
        # Sắp xếp theo (scans_n, product_id) trước để kết quả không phụ thuộc thứ tự dòng của DuckDB.
        intl = (intl[intl.category != "other"]
                .sort_values(["scans_n", "product_id"], ascending=[False, True]).copy())
        intl["_rank"] = intl.groupby("category").cumcount() + 1
        per_cat = max(1, args.intl // intl.category.nunique()) if len(intl) else 0
        intl = (intl[intl._rank <= per_cat].drop(columns="_rank")
                .sample(frac=1, random_state=args.seed).head(args.intl))
        final = pd.concat([vn.sort_values("product_id"), intl], ignore_index=True)
        final[["product_id", "source"]].to_csv(SELECTION, index=False)
        print(f"Ghi danh sách chọn mới -> {SELECTION.relative_to(ROOT)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    final.to_parquet(OUT, index=False)

    print(f"\nGhi {len(final)} SP -> {OUT.relative_to(ROOT)}")
    print(final.groupby(["source", "category"]).size().unstack(0).fillna(0).astype(int))


if __name__ == "__main__":
    main()
