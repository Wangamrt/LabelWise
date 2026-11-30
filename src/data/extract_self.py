"""Trích thông tin sản phẩm tự chụp -> data/raw/self/products_self.csv để duyệt tay.

Chạy sau organize_self. Với mỗi sản phẩm (theo mã vạch):
  1. Tra mã vạch trong Open Food Facts đã tải (data/raw/off/food.parquet), có thì lấy metadata.
  2. Đọc OCR các ảnh (mặt trước, nhãn, thành phần, dinh dưỡng) bằng LLM nhỏ (Qwen2.5-1.5B)
     -> tên, hãng, khối lượng, thành phần, cảnh báo, dinh dưỡng.
  3. Kiểm tra mọi con số LLM đưa ra có thật sự xuất hiện trong OCR không (src.pipeline.numbers);
     số không tìm thấy bị ghi vào cột `unverified` để người duyệt xem kỹ.
  4. Tên trong capture_log (cột product_name, nếu điền) được ưu tiên hơn OFF và LLM.

Loại sản phẩm (category): capture_log > danh mục OFF (categories_tags) > đoán theo từ khóa
trong tên / chữ mặt trước. Nhãn giống filter_off: dairy, beverage, noodle, snack, biscuit_candy,
condiment, canned_cereal, other.

Dòng đã duyệt (review_status = ok) không bị ghi đè khi chạy lại.

    python -m src.data.extract_self
    python -m src.data.extract_self --fill-category   # chỉ điền ô category còn trống, không chạy LLM
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import duckdb
import pandas as pd

from src.data.filter_off import CATEGORY_MAP, as_list, category_of, clean_text, pick_lang_text
from src.data.organize_self import IMAGES, MANIFEST, OCR_CACHE, ROOT, SELF, read_log

OUT = SELF / "products_self.csv"
OFF = ROOT / "data" / "raw" / "off" / "food.parquet"
LLM = "Qwen/Qwen2.5-1.5B-Instruct"
NUM_FIELDS = ["energy_kcal", "protein_g", "fat_g", "carbohydrate_g", "sugars_g", "sodium_mg"]
OFF_NUT = {"energy_kcal": "energy-kcal", "protein_g": "proteins", "fat_g": "fat",
           "carbohydrate_g": "carbohydrates", "sugars_g": "sugars", "sodium_mg": "sodium"}
COLUMNS = ["product_id", "product_name", "brand", "category", "net_weight", "origin",
           "ingredients_text", "allergen_warning", "nutrition_basis", *NUM_FIELDS,
           "meta_source", "name_source", "unverified", "images",
           "source", "license", "source_url", "review_status", "review_notes"]

PROMPT = """Bạn trích xuất thông tin từ văn bản OCR của nhãn một sản phẩm thực phẩm đóng gói.
OCR có lỗi: mất dấu tiếng Việt, chữ "g" bị đọc thành "9", dòng bị xáo.
Chỉ dùng thông tin có trong văn bản. Không có thì để null. Không bịa số.
Sửa dấu tiếng Việt khi chắc chắn (vd "Nang luong" -> "Năng lượng").
Số liệu dinh dưỡng: lấy theo cột 100 g hoặc 100 ml nếu có; natri đổi ra mg.

Trả về DUY NHẤT một JSON với các khóa:
product_name, brand, net_weight, origin, ingredients_text, allergen_warning,
nutrition_basis ("100g" | "100ml" | "serving" | null),
energy_kcal, protein_g, fat_g, carbohydrate_g, sugars_g, sodium_mg

=== MẶT TRƯỚC ===
{front}

=== NHÃN (thành phần, dinh dưỡng, thông tin khác) ===
{label}
"""


def off_lookup(codes: list[str]) -> dict[str, dict]:
    if not codes or not OFF.exists():
        return {}
    q = f"""
    SELECT code, product_name, brands, quantity, ingredients_text, allergens_tags, nutriments,
           categories_tags
    FROM read_parquet('{OFF.as_posix()}') WHERE code IN ({",".join(f"'{c}'" for c in codes)})
    """
    out = {}
    for r in duckdb.sql(q).df().itertuples():
        nut = {x["name"]: x["100g"] for x in as_list(r.nutriments)}
        out[r.code] = {
            "product_name": pick_lang_text(r.product_name, ["vi", "en"]),
            "brand": r.brands,
            "net_weight": r.quantity,
            "ingredients_text": pick_lang_text(r.ingredients_text, ["vi", "en"]),
            "allergen_warning": ", ".join(t.split(":")[-1] for t in as_list(r.allergens_tags)) or None,
            "category": (lambda c: None if c == "other" else c)(category_of(r.categories_tags)),
            **{k: nut.get(v) for k, v in OFF_NUT.items()},
        }
        if out[r.code]["sodium_mg"] is not None:
            out[r.code]["sodium_mg"] = round(out[r.code]["sodium_mg"] * 1000, 1)  # OFF lưu g
    return out


CATEGORIES = [*CATEGORY_MAP, "other"]
# Từ khóa (không dấu, chữ thường) đoán loại khi OFF không có. Thứ tự quan trọng: từ chỉ DẠNG
# sản phẩm (mì, snack, bánh, kẹo) xét trước từ chỉ nguyên liệu/vị (sữa, phô mai) — "kẹo sữa" là
# kẹo, "snack phô mai" là snack; "nuoc mam" (condiment) xét trước "nuoc" (beverage).
# Cháo/súp ăn liền xếp cùng mì (nhóm "mì, cháo, phở ăn liền").
CATEGORY_KEYWORDS = [
    ("condiment", r"nuoc mam|nuoc tuong|tuong ot|tuong ca|tuong an|xi dau|hat nem|bot nem|gia vi"
                  r"|dau an|dau hao|dau (?:dau )?nanh|dau me|sauces?|ketchup|mayonnaise|seasoning|bot ngot"
                  # "giam" (giấm) chỉ ở đầu tên: tránh "giảm ngọt"
                  r"|mi chinh|muoi|^giam|giam (?:an|gao|tao)|vinegar|maggi|sa te|soy"
                  r"|duong (?:kinh|cat|tinh)|tinh? luyen"),
    ("noodle", r"mi|my|mien|pho(?! mai)|bun|hu tieu|banh canh|banh da|chao|porridge|soups?|sup"
               r"|noodles?|ramen|udon|pasta|spaghetti"),
    ("snack", r"snacks?|bim bim|khoai tay|chips|crackers?|rong bien|seaweed|hat dieu|dau phong|popcorn"),
    ("biscuit_candy", r"banh|keo|chocolate|socola|so co la|biscuits?|cookies?|candy|candies|wafers?"
                      r"|cakes?|pancakes?|mochi|marshmallows?|xop|gum|jelly|thach"),
    ("canned_cereal", r"do hop|hop thit|ca hop|thit hop|pate|mortadelle|xuc xich|sausages?|ca ngu|tuna"
                      r"|chan ga|ngu coc|cereals?|granola|yen mach|oat|oatmeal|canned"),
    ("dairy", r"sua chua|yogurt|yaourt|sua|milk|creamer|phomai|pho mai|cheese|kem|bo sua"
              r"|vinamilk|nesvita|true nut"),
    ("beverage", r"nuoc|tra|tea|ca phe|coffee|cafe|drink|juice|soda|tang luc|energy"
                 r"|bia|beer|nuoc ngot|cola|sprite|pepsi|water"),
]


def _plain(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s).lower().replace("đ", "d"))
    return re.sub(r"\s+", " ", "".join(c for c in s if unicodedata.category(c) != "Mn"))


def guess_category(*texts: str) -> str | None:
    """Đoán loại từ tên trước; không ra thì từ chữ mặt trước. None = không đoán được."""
    for t in texts:
        t = _plain(t or "")
        for cat, pat in CATEGORY_KEYWORDS:  # khớp nguyên từ: "mi" không khớp "mini"
            if re.search(rf"(?<![a-z])(?:{pat})(?![a-z])", t):
                return cat
    return None


class Extractor:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(LLM)
        cuda = torch.cuda.is_available()
        self.model = AutoModelForCausalLM.from_pretrained(
            LLM, dtype=torch.float16 if cuda else torch.float32).to("cuda" if cuda else "cpu").eval()

    def __call__(self, front: str, label: str) -> dict:
        msg = [{"role": "user", "content": PROMPT.format(front=front[:600] or "(không có)",
                                                         label=label[:3000] or "(không có)")}]
        ids = self.tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=500, do_sample=False)
        text = self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\{.*\}", text, re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            return {}


# Tên chỉ tiêu trên bảng dinh dưỡng (OCR hay mất dấu nên có cả dạng không dấu / lỗi phổ biến)
ROW_KEYS = {
    "energy_kcal": r"năng lượng|nang luong|năng luong|nãng|energy|calories",
    "protein_g": r"đạm|dam\b|protein|prolein",
    "fat_g": r"chất béo|chat beo|\bbéo\b|\bbeo\b|total fat|tolal fat|\bfat\b",
    "carbohydrate_g": r"carbohydrat|cacbohydrat|carbohydrate|glucid|bột đường",
    "sugars_g": r"\bđường\b|duong|sugar",
    "sodium_mg": r"natri|nalri|sodium",
}
_NUMERIC_BOX = re.compile(r"^[\s\d.,+\-±%~≤<>]*\d[\s\d.,+\-±%~≤<>]*(g|mg|kcal)?$", re.I)


def numbers_by_row(ocr_json: str) -> dict[str, float]:
    """Đọc bảng dinh dưỡng theo hàng: với mỗi ô chứa tên chỉ tiêu, lấy số đầu tiên trong ô số
    nằm cùng hàng ở bên phải (bỏ cột % và cột STT bên trái).

    Cần thiết vì LLM 1.5B ghép nhầm số giữa các dòng (hộp bánh đậu xanh: béo = 465, là năng lượng).
    """
    boxes = json.loads(ocr_json or "[]")
    geo = []
    for b in boxes:
        pts = b["box"]
        ys, xs = [p[1] for p in pts], [p[0] for p in pts]
        geo.append((b["text"], min(xs), max(xs), (min(ys) + max(ys)) / 2, max(ys) - min(ys)))
    out = {}
    for field, pat in ROW_KEYS.items():
        for text, x0, x1, cy, h in geo:
            if not re.search(pat, text.lower()):
                continue
            # "Đường kính, dầu thực vật" là dòng thành phần, không phải tên dòng bảng:
            # tên dòng bảng ngắn và không có dấu phẩy liệt kê
            if len(text) > 40 or "," in text:
                continue
            row = [(nx0, nt) for nt, nx0, _, ncy, _ in geo
                   if nx0 > x0 and abs(ncy - cy) < 0.6 * h and _NUMERIC_BOX.match(nt.strip())
                   and not nt.strip().endswith("%")]
            for _, nt in sorted(row):
                m = re.search(r"\d+(?:[.,]\d+)?", nt)
                if m:
                    out.setdefault(field, float(m.group(0).replace(",", ".")))
                    break
            if field in out:
                break
    return out


def to_float(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return float(str(v).replace(",", ".").split()[0])
    except (ValueError, IndexError):
        return None


def main() -> None:
    man = pd.read_csv(MANIFEST, dtype=str)
    man = man[man.out_file.notna()]
    ocr_df = pd.read_parquet(OCR_CACHE, columns=["file", "ocr_text", "ocr_json"]).set_index("file")
    ocr, ocr_json = ocr_df.ocr_text, ocr_df.ocr_json
    log = read_log().set_index("code")
    old = pd.read_csv(OUT, dtype=str).set_index("product_id") if OUT.exists() else pd.DataFrame()

    prods = man.groupby("product_id")
    off = off_lookup(list(prods.groups))
    print(f"{prods.ngroups} sản phẩm; có trên Open Food Facts: {len(off)}")

    extractor, rows = None, []
    for pid, g in prods:
        if pid in old.index and str(old.loc[pid].get("review_status", "")).strip().lower() == "ok":
            rows.append(old.loc[pid].to_dict() | {"product_id": pid})
            print(f"  {pid}: đã duyệt, giữ nguyên")
            continue
        files = dict(zip(g.out_file, g.type))
        front = "\n".join(ocr.get(f, "") for f, t in files.items() if t == "front")
        label = "\n\n".join(ocr.get(f, "") for f, t in files.items()
                            if t in ("label", "ingredients", "nutrition", "extra"))
        if extractor is None:
            print("Nạp LLM...", flush=True)
            extractor = Extractor()
        llm = extractor(front, label)

        rec = {k: (", ".join(map(str, v)) if isinstance(v, list) else v)
               for k, v in llm.items() if k in COLUMNS}
        # số liệu: ưu tiên đọc theo hàng của bảng (nhiều ảnh thì lấy giá trị xuất hiện nhiều nhất)
        by_row: dict[str, list[float]] = {}
        for f, t in files.items():
            if t in ("label", "nutrition", "ingredients"):
                for k, v in numbers_by_row(ocr_json.get(f, "[]")).items():
                    by_row.setdefault(k, []).append(v)
        unverified = []
        for k in NUM_FIELDS:
            if by_row.get(k):
                rec[k] = max(set(by_row[k]), key=by_row[k].count)
                continue
            v = to_float(llm.get(k))  # không đọc được theo hàng: dùng LLM, đánh dấu chưa kiểm chứng
            rec[k] = v
            if v is not None:
                unverified.append(k)
        meta_source = "ocr+llm"
        if pid in off:  # OFF có thì ưu tiên: dữ liệu cộng đồng đã có người kiểm
            for k, v in off[pid].items():
                if v is not None and not (isinstance(v, float) and pd.isna(v)):
                    rec[k] = v
            unverified = [k for k in unverified if off[pid].get(k) is None]
            meta_source = "off+ocr"
        name_source = "off" if pid in off and off[pid].get("product_name") else "llm"
        if pid in log.index and str(log.loc[pid].get("product_name", "")).strip():
            rec["product_name"] = str(log.loc[pid]["product_name"]).strip()
            name_source = "capture_log"
        if pid in log.index and str(log.loc[pid].get("category", "")).strip():
            rec["category"] = str(log.loc[pid]["category"]).strip()
        if not rec.get("category"):
            rec["category"] = guess_category(rec.get("product_name") or "", front[:600])
        for k in ("ingredients_text", "product_name"):
            if isinstance(rec.get(k), str):
                rec[k] = clean_text(rec[k])
        where = str(log.loc[pid].get("where", "")).strip() if pid in log.index else ""
        rec.update({
            "product_id": pid, "meta_source": meta_source, "name_source": name_source,
            "unverified": ",".join(unverified), "images": ";".join(sorted(files)),
            "source": "self", "license": "Của nhóm LabelWise",
            "source_url": f"self:{Path(g.src_file.iloc[0]).parent.name}" + (f"/{where}" if where else ""),
            "review_status": "", "review_notes": "",
        })
        rows.append(rec)
        print(f"  {pid}: {rec.get('product_name')!r} [{name_source}, {meta_source}]"
              + (f"  số chưa kiểm chứng: {rec['unverified']}" if unverified else ""), flush=True)

    out = pd.DataFrame(rows).reindex(columns=COLUMNS)
    for k in NUM_FIELDS:  # float32 của OFF: 2.799999952 -> 2.8
        out[k] = pd.to_numeric(out[k], errors="coerce").round(2)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\n-> {OUT}\nMở file, sửa ô sai, ghi 'ok' vào cột review_status cho dòng đã duyệt.")


def fill_category() -> None:
    """Chỉ điền category còn trống trong products_self.csv; mọi cột khác giữ nguyên."""
    df = pd.read_csv(OUT, dtype=str, encoding="utf-8-sig")
    empty = df.category.fillna("").str.strip().eq("")
    man = pd.read_csv(MANIFEST, dtype=str)
    man = man[man.out_file.notna() & man.type.eq("front")]
    ocr = pd.read_parquet(OCR_CACHE, columns=["file", "ocr_text"]).set_index("file").ocr_text
    front = man.groupby("product_id").out_file.apply(lambda fs: "\n".join(ocr.get(f, "") for f in fs))
    log = read_log().set_index("code")
    off = off_lookup(df.loc[empty, "product_id"].tolist())
    src = {"capture_log": 0, "off": 0, "keyword": 0, "none": 0}
    for i in df.index[empty]:
        pid = df.at[i, "product_id"]
        cat, how = None, "none"
        if pid in log.index and str(log.loc[pid].get("category", "")).strip():
            cat, how = str(log.loc[pid]["category"]).strip(), "capture_log"
        elif off.get(pid, {}).get("category"):
            cat, how = off[pid]["category"], "off"
        else:
            cat = guess_category(df.at[i, "product_name"] or "", front.get(pid, "")[:600])
            how = "keyword" if cat else "none"
        src[how] += 1
        df.at[i, "category"] = cat or ""
        print(f"  {pid}: {cat or '(không đoán được)'} [{how}]  {df.at[i, 'product_name']}")
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"-> {OUT}: điền {int(empty.sum())} ô category {src}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill-category", action="store_true",
                    help="chỉ điền category còn trống trong products_self.csv, không chạy LLM")
    fill_category() if ap.parse_args().fill_category else main()
