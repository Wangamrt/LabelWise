"""Trích thông tin sản phẩm tự chụp -> data/raw/self/products_self.csv để duyệt tay.

Chạy sau organize_self. Với mỗi sản phẩm (theo mã vạch):
  1. Tra mã vạch trong Open Food Facts đã tải (data/raw/off/food.parquet), có thì lấy metadata.
  2. Đọc OCR các ảnh (mặt trước, nhãn, thành phần, dinh dưỡng) bằng LLM nhỏ (Qwen2.5-1.5B)
     -> tên, hãng, khối lượng, thành phần, cảnh báo, dinh dưỡng.
  3. Kiểm tra mọi con số LLM đưa ra có thật sự xuất hiện trong OCR không (src.pipeline.numbers);
     số không tìm thấy bị ghi vào cột `unverified` để người duyệt xem kỹ.
  4. Tên trong capture_log (cột product_name, nếu điền) được ưu tiên hơn OFF và LLM.

Dòng đã duyệt (review_status = ok) không bị ghi đè khi chạy lại.

    python -m src.data.extract_self
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import pandas as pd

from src.data.filter_off import clean_text, pick_lang_text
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
        nut = {x["name"]: x["100g"] for x in (r.nutriments if r.nutriments is not None else [])}
        out[r.code] = {
            "product_name": pick_lang_text(r.product_name, ["vi", "en"]),
            "brand": r.brands,
            "net_weight": r.quantity,
            "ingredients_text": pick_lang_text(r.ingredients_text, ["vi", "en"]),
            "allergen_warning": ", ".join(t.split(":")[-1] for t in (r.allergens_tags if r.allergens_tags is not None else [])) or None,
            **{k: nut.get(v) for k, v in OFF_NUT.items()},
        }
        if out[r.code]["sodium_mg"] is not None:
            out[r.code]["sodium_mg"] = round(out[r.code]["sodium_mg"] * 1000, 1)  # OFF lưu g
    return out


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


if __name__ == "__main__":
    main()
