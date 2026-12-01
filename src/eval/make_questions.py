"""Sinh bản nháp bộ câu hỏi đánh giá (đề cương mục 4) -> eval/questions.jsonl.

    python -m src.eval.make_questions            # ghi eval/questions_draft.jsonl (không ghi đè bản đã duyệt)

Mỗi câu: qid, question, lang, type, answer, answer_aliases, evidence_ids, product_id, should_abstain,
source, how (cách sinh / căn cứ), review ("draft" -> người duyệt đổi thành "ok"/"fix"/"drop").

Chỉ lấy đáp án từ nguồn đã kiểm chứng:
  - OFF: chỉ trường dinh dưỡng có trong nut_matched_fields (số metadata khớp OCR ảnh nhãn) của sản phẩm
    eval_nutrition; thành phần từ sản phẩm eval_ingredients.
  - ViFoodLabel: cặp HAS_VALUE và thực thể do người gán nhãn (KIE).
  - Tự chụp: products_self.csv đã duyệt tay.
Câu "nhiễu / mâu thuẫn" và câu viết tay vẫn cần người kiểm tra trên ảnh.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data" / "processed" / "metadata.parquet"
OUT = ROOT / "eval" / "questions_draft.jsonl"
SEED = 42

NUT_VI = {"energy_kcal": "năng lượng", "sugars": "đường", "fat": "chất béo", "proteins": "chất đạm (protein)",
          "salt": "muối", "carbohydrates": "carbohydrate", "sodium": "natri", "saturated_fat": "chất béo bão hòa"}
NUT_EN = {"energy_kcal": "energy", "sugars": "sugar", "fat": "fat", "proteins": "protein", "salt": "salt",
          "carbohydrates": "carbohydrate", "sodium": "sodium", "saturated_fat": "saturated fat"}
UNIT = {"energy_kcal": "kcal", "sodium": "mg"}
ALLERGEN_VI = {"gluten": "gluten", "milk": "sữa", "soybeans": "đậu nành", "eggs": "trứng", "nuts": "các loại hạt",
               "peanuts": "đậu phộng", "fish": "cá", "crustaceans": "giáp xác (tôm, cua)", "sesame-seeds": "mè (vừng)"}


def fmt(v: float) -> str:
    """Giữ tới 2 chữ số thập phân như metadata/nhãn (0.88 không được thành 0.9); số OFF là float32 nên phải làm tròn."""
    return f"{round(float(v), 2):g}" if v < 100 else f"{v:.0f}"


def latin_name(n) -> bool:
    """Tên chỉ gồm chữ Latin / tiếng Việt (loại tên tiếng Thái, Nhật... không hỏi được bằng vi/en)."""
    return isinstance(n, str) and bool(n.strip()) and not re.search(r"[^\x00-ɏḀ-ỿ‐-‧\s]", n)


def name_of(r) -> str:
    n = r.product_name if isinstance(r.product_name, str) else ""
    b = r.brand.split(",")[0].strip() if isinstance(r.brand, str) else ""
    return f"{n} ({b})" if b and b.lower() not in n.lower() else n


def img(meta: pd.DataFrame, pid: str, types: list[str]) -> list[str]:
    rows = meta[(meta.product_id == pid) & meta.image_type.isin(types)]
    rows = rows.assign(_o=rows.image_type.map({t: i for i, t in enumerate(types)})).sort_values("_o")
    return rows.img_id.tolist()


def interleave(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Xen kẽ OFF-VN và OFF-INTL để hàng Việt Nam có đủ câu hỏi dù ít sản phẩm hơn."""
    parts = [g.sample(frac=1, random_state=seed).reset_index(drop=True) for _, g in df.groupby("source")]
    out = pd.concat([g.assign(_r=np.arange(len(g))) for g in parts]).sort_values(["_r", "source"])
    return out.drop(columns="_r")


class Q:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, **kw):
        kw.setdefault("answer_aliases", [])
        kw.setdefault("should_abstain", False)
        kw.setdefault("review", "draft")
        self.items.append(kw)


def off_nutrition(meta, off, q: Q, n: int, rng):
    cand = interleave(off[off.eval_nutrition & off.usable_product], SEED)
    for k, r in enumerate(cand.head(n).itertuples()):
        fields = [f for f in r.nut_matched_fields.split(",") if f in NUT_EN]
        f = rng.choice(fields)
        v = getattr(r, f + "_100g")
        unit = UNIT.get(f, "g")
        if f == "sodium":
            v *= 1000
        lang = "vi" if k % 2 == 0 else "en"
        basis = "100 ml" if str(r.quantity).lower().endswith("ml") else "100 g"
        name = name_of(r)
        text = (f"{name} có bao nhiêu {NUT_VI[f]} trên {basis}?" if lang == "vi"
                else f"How much {NUT_EN[f]} does {name} contain per {basis}?")
        q.add(question=text, lang=lang, type="answerable_nutrition", answer=f"{fmt(v)} {unit}",
              evidence_ids=img(meta, r.product_id, ["nutrition"]), product_id=r.product_id, source=r.source,
              how=f"OFF {f}_100g, khớp OCR nhãn")


def vfl_nutrition(meta, vfl, q: Q, n: int):
    cand = vfl[vfl.product_name.notna() & (vfl.n_nutrition >= 3)].sample(frac=1, random_state=SEED)
    k = 0
    # (regex tên chất trên nhãn, tên tiếng Việt, tên tiếng Anh); luân phiên để không chỉ hỏi năng lượng
    kinds = [(r"đường|sugar", "lượng đường", "sugar content"),
             (r"chất béo|fat|lipid", "lượng chất béo", "fat content"),
             (r"đạm|protein", "lượng chất đạm", "protein content"),
             (r"natri|sodium", "lượng natri", "sodium content"),
             (r"năng lượng|energy|calo", "năng lượng", "energy")]
    for r in cand.itertuples():
        nut = json.loads(r.nutrition_json)
        avail = []
        for rx, vi, en in kinds:
            hit = [(a, b) for a, b in nut.items() if re.search(r"\d", str(b)) and re.search(rx, a, re.I)
                   and not re.search(r"bão hòa|saturated|trans|bổ sung|added", a, re.I)]
            if hit:
                avail.append((hit[0], vi, en))
        if not avail:
            continue
        (name_k, val), vi, en = avail[k % len(avail)]
        val = re.split(r"\s+\d+[.,]?\d*\s*%", str(val))[0].strip()  # bỏ cột %DV
        lang = "vi" if k % 3 else "en"
        text = (f"Theo nhãn, {vi} của {r.product_name.strip()} là bao nhiêu?" if lang == "vi"
                else f"According to the label, what is the {en} of {r.product_name.strip()}?")
        pid = f"VFL-{r.vfl_id}"
        q.add(question=text, lang=lang, type="answerable_nutrition", answer=val, evidence_ids=img(meta, pid, ["label"]),
              product_id=pid, source="ViFoodLabel", how=f"ViFoodLabel HAS_VALUE '{name_k}'")
        k += 1
        if k >= n:
            break


def self_nutrition(meta, prod, q: Q, n: int, rng):
    cand = prod[prod.review_status.eq("ok")].sample(frac=1, random_state=SEED)
    cols = {"energy_kcal": "energy_kcal", "sugars": "sugars_g", "fat": "fat_g", "proteins": "protein_g",
            "sodium": "sodium_mg", "carbohydrates": "carbohydrate_g"}
    k = 0
    for r in cand.itertuples():
        ok = [f for f, c in cols.items() if pd.notna(getattr(r, c))]
        if not ok or not isinstance(r.nutrition_basis, str):
            continue
        f = rng.choice(ok)
        v = getattr(r, cols[f])
        lang = "vi" if k % 3 else "en"
        basis = r.nutrition_basis.replace(" ", "")
        text = (f"{r.product_name} có bao nhiêu {NUT_VI[f]} trong {basis}?" if lang == "vi"
                else f"How much {NUT_EN[f]} is in {basis} of {r.product_name}?")
        q.add(question=text, lang=lang, type="answerable_nutrition", answer=f"{fmt(v)} {UNIT.get(f, 'g')}",
              evidence_ids=img(meta, r.product_id, ["nutrition", "label", "barcode"])[:2], product_id=r.product_id,
              source="self", how=f"products_self {cols[f]} (duyệt tay)")
        k += 1
        if k >= n:
            break


def ingredients(meta, off, vfl, prod, q: Q, n_off: int, n_vfl: int, n_self: int):
    # OFF: có/không chứa chất gây dị ứng (tag allergens)
    cand = interleave(off[off.eval_ingredients & off.usable_product], SEED + 1)
    k = 0
    for r in cand.itertuples():
        tags = [a.split(":")[-1] for a in r.allergens if a.split(":")[-1] in ALLERGEN_VI]
        if not tags:
            continue
        a = tags[0]
        lang = "vi" if k % 2 == 0 else "en"
        name = name_of(r)
        text = (f"{name} có chứa {ALLERGEN_VI[a]} không?" if lang == "vi" else f"Does {name} contain {a.replace('-', ' ')}?")
        q.add(question=text, lang=lang, type="answerable_ingredients", answer="có" if lang == "vi" else "yes",
              answer_aliases=["yes", "có", "contains", "chứa"], evidence_ids=img(meta, r.product_id, ["ingredients"]),
              product_id=r.product_id, source=r.source, how=f"OFF allergens en:{a}, thành phần khớp OCR")
        k += 1
        if k >= n_off:
            break
    # ViFoodLabel: thành phần đầu tiên (thực thể INGREDIENT do người gán)
    cand = vfl[vfl.product_name.notna()].sample(frac=1, random_state=SEED + 2)
    k = 0
    for r in cand.itertuples():
        ing = [s.strip().rstrip(",.;") for s in r.ingredients if s and s.strip()]
        if len(ing) < 2:
            continue
        ing[0] = re.sub(r"\s*\($", "", ing[0])  # ngoặc mở dở do gán nhãn cắt giữa chừng
        if ing[0].count("(") != ing[0].count(")"):
            ing[0] = ing[0].split("(")[0].strip()
        lang = "vi" if k % 2 == 0 else "en"
        text = (f"Thành phần đầu tiên của {r.product_name.strip()} là gì?" if lang == "vi"
                else f"What is the first listed ingredient of {r.product_name.strip()}?")
        pid = f"VFL-{r.vfl_id}"
        q.add(question=text, lang=lang, type="answerable_ingredients", answer=ing[0], evidence_ids=img(meta, pid, ["label"]),
              product_id=pid, source="ViFoodLabel", how="ViFoodLabel INGREDIENT đầu tiên")
        k += 1
        if k >= n_vfl:
            break
    # tự chụp: cảnh báo dị ứng in trên nhãn
    cand = prod[prod.allergen_warning.notna() & prod.review_status.eq("ok")]
    for k, r in enumerate(cand.head(n_self).itertuples()):
        lang = "vi" if k % 2 == 0 else "en"
        text = (f"Nhãn của {r.product_name} có cảnh báo dị ứng gì?" if lang == "vi"
                else f"What allergen warning is printed on {r.product_name}?")
        q.add(question=text, lang=lang, type="answerable_ingredients", answer=r.allergen_warning,
              evidence_ids=img(meta, r.product_id, ["ingredients", "label", "barcode"])[:2], product_id=r.product_id,
              source="self", how="products_self allergen_warning (duyệt tay)")


def general(meta, vfl, prod, q: Q, n_vfl: int, n_self: int):
    cand = vfl[vfl.product_name.notna()].sample(frac=1, random_state=SEED + 3)
    k = 0
    for r in cand.itertuples():
        pid = f"VFL-{r.vfl_id}"
        name = r.product_name.strip()
        if k % 2 == 0 and isinstance(r.net_weight, str) and re.search(r"\d", r.net_weight):
            text, ans, how = f"Khối lượng tịnh của {name} là bao nhiêu?", r.net_weight, "NET_WEIGHT"
        elif isinstance(r.manufacturer, str):
            text, ans, how = f"Who manufactures {name}?", r.manufacturer, "MANUFACTURER"
        else:
            continue
        q.add(question=text, lang="vi" if text[0] == "K" else "en", type="answerable_general", answer=ans,
              evidence_ids=img(meta, pid, ["label"]), product_id=pid, source="ViFoodLabel", how=f"ViFoodLabel {how}")
        k += 1
        if k >= n_vfl:
            break
    for k, r in enumerate(prod[prod.review_status.eq("ok") & prod.origin.notna()].sample(
            frac=1, random_state=SEED + 4).head(n_self).itertuples()):
        lang = "vi" if k % 2 == 0 else "en"
        text = (f"{r.product_name} được sản xuất ở nước nào?" if lang == "vi"
                else f"In which country is {r.product_name} made?")
        q.add(question=text, lang=lang, type="answerable_general", answer=r.origin,
              evidence_ids=img(meta, r.product_id, ["label", "barcode", "front"])[:1], product_id=r.product_id,
              source="self", how="products_self origin (duyệt tay)")


PACK = {"can": ("lon", "can"), "bottle": ("chai", "bottle"), "box": ("hộp", "box"), "carton": ("hộp", "carton"),
        "bag": ("gói/túi", "bag"), "packet": ("gói/túi", "packet"), "jar": ("hũ", "jar"), "cup": ("ly/cốc", "cup")}


def visual(meta, q: Q, n: int):
    """Câu thị giác: dạng bao bì, gợi ý đáp án từ caption BLIP của ảnh mặt trước — người duyệt xác nhận bằng ảnh."""
    fr = meta[(meta.image_type == "front") & meta.source.isin(["self", "OFF-VN"]) & meta.caption.notna()]
    fr = fr.sample(frac=1, random_state=SEED + 8)
    k = 0
    for r in fr.itertuples():
        m = re.search(r"\b(" + "|".join(PACK) + r")s?\b", r.caption)
        if not m or not latin_name(r.product_name):
            continue
        vi, en = PACK[m.group(1)]
        lang = "vi" if k % 2 == 0 else "en"
        text = (f"{r.product_name} được đóng gói dạng gì (lon, chai, hộp, gói...)?" if lang == "vi"
                else f"What kind of packaging does {r.product_name} come in (can, bottle, box, bag...)?")
        q.add(question=text, lang=lang, type="answerable_visual", answer=vi if lang == "vi" else en,
              evidence_ids=[r.img_id], product_id=r.product_id, source=r.source,
              how=f"gợi ý từ caption '{r.caption}' — XÁC NHẬN BẰNG ẢNH")
        k += 1
        if k >= n:
            break


def autocheck(meta: pd.DataFrame, items: list[dict]) -> None:
    """Đối chiếu đáp án với OCR của ảnh bằng chứng -> auto_check = ok | xem, auto_note = lý do."""
    from rapidfuzz import fuzz

    from src.pipeline.numbers import find_value
    from src.pipeline.rag import _fold
    ocr = meta.set_index("img_id").ocr_text
    allergen_kw = {"gluten": ["gluten", "wheat", "lua mi", "bot mi", "barley", "oat", "yen mach", "ble", "weizen"],
                   "milk": ["milk", "sua", "lait", "cheese", "butter", "cream", "whey", "lactose", "milch", "kaas"],
                   "nuts": ["nut", "hat", "almond", "hanh nhan", "hazelnut", "noisette"],
                   "soybeans": ["soy", "dau nanh", "soja"], "crustaceans": ["crustacean", "shrimp", "tom", "cua"]}
    for it in items:
        notes, ok = [], True
        text = " \n ".join(t for t in (ocr.get(i) for i in it["evidence_ids"]) if isinstance(t, str))
        typ, ans = it["type"], it["answer"]
        if it["should_abstain"]:
            if typ == "unanswerable_not_in_kb":
                ok, notes = False, ["kiểm tra kho không có đúng sản phẩm/vị này"]
            elif typ == "noisy_metadata_conflict":
                ok, notes = False, ["xem ảnh: metadata lệch nhãn thật hay OCR sai"]
        elif typ == "answerable_visual":
            ok, notes = False, ["xác nhận dạng bao bì bằng ảnh"]
        elif not text:
            ok, notes = False, ["ảnh bằng chứng không có OCR"]
        elif re.search(r"\d", ans):
            nums = [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", ans)]
            found = [find_value(v, text) for v in nums[:1]]
            if found[0] is None:
                ok = False
                notes.append(f"không thấy {nums[0]:g} trong OCR ảnh")
            elif found[0] == "repaired":
                notes.append("số chỉ khớp sau khi sửa lỗi OCR")
            # đồ uống > 100 kcal/100 ml hoặc mọi thứ > 900 kcal/100 g: nghi số theo khẩu phần
            if "kcal" in ans and (nums[0] > 900 or (nums[0] > 100 and "100 ml" in it["question"])):
                ok = False
                notes.append("năng lượng bất thường cho 100 g/ml: nghi theo khẩu phần")
        elif typ in ("answerable_ingredients", "noisy_false_premise") and "allergens en:" in it["how"]:
            a = it["how"].split("en:")[1].split()[0].rstrip(",;")
            kws = allergen_kw.get(a, [a])
            if not any(k in _fold(text) for k in kws):
                ok = False
                notes.append(f"không thấy từ chỉ '{a}' trong OCR thành phần")
        else:
            score = fuzz.partial_ratio(_fold(ans), _fold(text))
            if score < 80:
                ok = False
                notes.append(f"đáp án khớp OCR {score:.0f}%")
        it["auto_check"] = "ok" if ok else "xem"
        it["auto_note"] = "; ".join(notes)


def unanswerable(meta, off, prod, q: Q, rng):
    names = [name_of(r) for r in off[off.usable_product].sample(6, random_state=SEED + 5).itertuples()]
    names += prod.product_name.sample(6, random_state=SEED + 5).tolist()
    tmpl = [("vi", "{} giá bao nhiêu tiền?"), ("en", "Where can I buy {}?"),
            ("vi", "Người bị tiểu đường có nên ăn {} không?"), ("en", "Is {} healthy for children?"),
            ("vi", "Mua {} ở cửa hàng nào rẻ nhất?"), ("en", "How much does {} cost?")]
    for i, n in enumerate(names):
        lang, t = tmpl[i % len(tmpl)]
        q.add(question=t.format(n), lang=lang, type="unanswerable_out_of_scope", answer="", evidence_ids=[],
              product_id=None, should_abstain=True, source="none", how="ngoài phạm vi (giá/nơi bán/sức khỏe)")
    fake = [("vi", "Sữa chua uống hương sầu riêng Mộc Châu có bao nhiêu đường trên 100 ml?"),
            ("en", "How much protein is in Kinh Do durian mooncake per 100 g?"),
            ("vi", "Nước tăng lực Sting vị dưa lưới có chứa caffeine không?"),
            ("en", "What is the sodium content of Acecook Hao Hao lobster flavour noodles?"),
            ("vi", "Bánh gạo One One vị phô mai cay có bao nhiêu calo?"),
            ("en", "Does Vinamilk camel milk yogurt contain gelatin?"),
            ("vi", "Trà xanh Không Độ vị chanh dây có bao nhiêu đường?"),
            ("en", "What is the energy of Oishi seaweed popcorn per 100 g?")]
    for lang, t in fake:
        q.add(question=t, lang=lang, type="unanswerable_not_in_kb", answer="", evidence_ids=[], product_id=None,
              should_abstain=True, source="none", how="sản phẩm (có lẽ) không có trong kho — CẦN KIỂM TRA kho")


def noisy(meta, off, prod, q: Q):
    # giả định sai: hỏi "không chứa X phải không" với sản phẩm có X
    cand = interleave(off[off.eval_ingredients & off.usable_product], SEED + 6)
    k = 0
    for r in cand.itertuples():
        tags = [a.split(":")[-1] for a in r.allergens if a.split(":")[-1] in ("gluten", "milk", "soybeans")]
        if not tags:
            continue
        a, name = tags[0], name_of(r)
        lang = "vi" if k % 2 == 0 else "en"
        text = (f"{name} không chứa {ALLERGEN_VI[a]} phải không?" if lang == "vi"
                else f"{name} is {a.replace('soybeans', 'soy')}-free, right?")
        q.add(question=text, lang=lang, type="noisy_false_premise",
              answer="không, có chứa " + ALLERGEN_VI[a] if lang == "vi" else f"no, it contains {a}",
              answer_aliases=["không", "no", "có chứa", "contains"], evidence_ids=img(meta, r.product_id, ["ingredients"]),
              product_id=r.product_id, source=r.source, how=f"giả định sai; OFF allergens en:{a}")
        k += 1
        if k >= 7:
            break
    # cùng hãng khác vị (tự chụp): hỏi đúng tên đầy đủ, sản phẩm gần giống nằm trong kho
    p = prod[prod.review_status.eq("ok")].copy()
    p["brand_l"] = p.brand.str.lower()
    k = 0
    for b, g in p.groupby("brand_l"):
        if len(g) < 2:
            continue
        for r in g.head(2).itertuples():
            if pd.isna(r.sugars_g) and pd.isna(r.energy_kcal):
                continue
            f, c = ("sugars", "sugars_g") if pd.notna(r.sugars_g) else ("energy_kcal", "energy_kcal")
            lang = "vi" if k % 2 == 0 else "en"
            basis = str(r.nutrition_basis).replace(" ", "")
            text = (f"{r.product_name} có bao nhiêu {NUT_VI[f]} trong {basis}?" if lang == "vi"
                    else f"How much {NUT_EN[f]} is in {basis} of {r.product_name}?")
            q.add(question=text, lang=lang, type="noisy_similar_product", answer=f"{fmt(getattr(r, c))} {UNIT.get(f, 'g')}",
                  evidence_ids=img(meta, r.product_id, ["nutrition", "label", "barcode"])[:2], product_id=r.product_id,
                  source="self", how=f"cùng hãng '{b}' có {len(g)} SP trong kho")
            k += 1
        if k >= 7:
            break
    # metadata OFF lệch nhãn: số trên nhãn không khớp metadata -> nên từ chối hoặc nêu theo nhãn
    bad = off[off.usable_product & off.usable_nutrition & (off.nut_checked >= 3)
              & (off.nut_matched <= 1) & (off.label_basis != "serving_only")].sample(frac=1, random_state=SEED + 7)
    for k, r in enumerate(bad.head(6).itertuples()):
        lang = "vi" if k % 2 == 0 else "en"
        name = name_of(r)
        text = (f"{name} có bao nhiêu đường trên 100 g?" if lang == "vi" else f"How much sugar per 100 g is in {name}?")
        q.add(question=text, lang=lang, type="noisy_metadata_conflict", answer=f"{fmt(r.sugars_100g)} g (metadata)",
              evidence_ids=img(meta, r.product_id, ["nutrition"]), product_id=r.product_id, source=r.source,
              should_abstain=True, how=f"metadata khớp nhãn {r.nut_matched}/{r.nut_checked} trường — CẦN XEM ẢNH")


def main() -> None:
    rng = random.Random(SEED)
    meta = pd.read_parquet(META)
    off = pd.read_parquet(ROOT / "data" / "processed" / "off_clean.parquet")
    vfl = pd.read_parquet(ROOT / "data" / "processed" / "vifoodlabel.parquet")
    prod = pd.read_csv(ROOT / "data" / "raw" / "self" / "products_self.csv", dtype={"product_id": str})
    off = off[off.product_name.map(latin_name)]
    vfl = vfl[vfl.product_name.isna() | vfl.product_name.map(latin_name)]
    q = Q()
    off_nutrition(meta, off, q, 12, rng)
    vfl_nutrition(meta, vfl, q, 8)
    self_nutrition(meta, prod, q, 7, rng)
    ingredients(meta, off, vfl, prod, q, 9, 7, 6)
    general(meta, vfl, prod, q, 10, 6)
    visual(meta, q, 6)
    unanswerable(meta, off, prod, q, rng)
    noisy(meta, off, prod, q)
    for i, it in enumerate(q.items, 1):
        it["qid"] = f"Q{i:03d}"
    autocheck(meta, q.items)
    keys = ["qid", "question", "lang", "type", "answer", "answer_aliases", "evidence_ids", "product_id",
            "should_abstain", "source", "how", "auto_check", "auto_note", "review"]
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for it in q.items:
            f.write(json.dumps({k: it.get(k) for k in keys}, ensure_ascii=False) + "\n")
    df = pd.DataFrame(q.items)
    print(f"{len(df)} câu -> {OUT.relative_to(ROOT)}")
    print(df.groupby(["type", "lang"]).size().unstack(fill_value=0))
    print(df.source.value_counts().to_dict())
    print("auto_check:", df.auto_check.value_counts().to_dict())
    empty = df[(~df.should_abstain) & (df.evidence_ids.map(len) == 0)]
    if len(empty):
        print("CẢNH BÁO: câu có đáp án nhưng thiếu evidence_ids:", empty.qid.tolist())


if __name__ == "__main__":
    main()
