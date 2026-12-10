"""Pipeline online (đề cương 3.2): một hàm `answer(question, cfg)` cho mọi cấu hình B0–B5, Oracle và ablation.

    from src.pipeline.rag import Pipeline, preset
    pipe = Pipeline()
    res = pipe.answer("Sữa ít đường Vinamilk có bao nhiêu g đường trên 100 ml?", preset("B5"))
    res.answer, res.citations, res.abstained, res.reason, res.evidence, res.trace

Các bước (bật/tắt bằng Config):
  1 tiền xử lý: phát hiện ngôn ngữ, dịch vi->en cho CLIP, phân loại câu hỏi
  2 retrieval: CLIP text->ảnh và/hoặc e5 text->văn bản ảnh, gộp theo product_id
  3 rerank: BLIP-ITM (câu hỏi, ảnh đại diện) + cross-encoder (câu hỏi, văn bản sản phẩm)
  4 mở rộng bằng chứng sang ảnh thành phần/dinh dưỡng cùng product_id
  5 trích bằng chứng: OCR (đoạn liên quan), caption, VQA, metadata
  6 evidence table
  7 kiểm tra mâu thuẫn metadata <-> OCR
  8 sinh câu trả lời (LLM)
  9 hậu kiểm (citation hợp lệ, số liệu có trong bằng chứng) và từ chối
"""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from src.pipeline.numbers import find_value, numbers_in_text
from src.pipeline.registry import REGISTRY, ModelRegistry

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
# biến thể dữ liệu (vd so OCR EasyOCR với VietOCR): LABELWISE_VARIANT=easyocr -> metadata_easyocr.parquet,
# text_easyocr.{faiss,npy}; mặc định dùng bản hiện hành
_VAR = os.environ.get("LABELWISE_VARIANT", "")
META = ROOT / "data" / "processed" / (f"metadata_{_VAR}.parquet" if _VAR else "metadata.parquet")
TEXT_IDX = f"text_{_VAR}" if _VAR else "text"

ABSTAIN_VI = "Không đủ thông tin trên nhãn để trả lời."
ABSTAIN_EN = "Not enough information on the label to answer."


# ---------- cấu hình ----------

@dataclass
class Config:
    name: str = "B5"
    use_retrieval: bool = True
    use_clip: bool = True
    use_text: bool = True            # e5 text retrieval (hybrid khi bật cùng CLIP)
    translate: bool = True           # dịch câu hỏi tiếng Việt sang tiếng Anh cho CLIP/BLIP
    top_n: int = 20                  # số ảnh ứng viên lấy từ mỗi index
    # trọng số chọn trên tập dev riêng (src/eval/tune_retrieval.py, results/tune_retrieval.csv)
    w_clip: float = 0.2              # trọng số gộp hai nguồn retrieval (đã chuẩn hóa min-max)
    w_text: float = 0.8
    use_itm: bool = True             # BLIP-ITM rerank
    use_ce: bool = True              # cross-encoder rerank
    w_ret: float = 0.5               # điểm cuối = w_ret*retrieval + w_itm*ITM + w_ce*CE
    w_itm: float = 0.1
    w_ce: float = 0.4
    use_name: bool = True            # khớp chữ câu hỏi <-> tên sản phẩm (rapidfuzz token_set_ratio, 0..1)
    w_name: float = 0.5              # chọn trên tập dev: R@1 81,5% -> 87,5%, R@3 giữ 95%
    top_k: int = 3                   # số sản phẩm đưa vào context
    expand: bool = True              # mở rộng sang ảnh thành phần/dinh dưỡng cùng sản phẩm
    use_ocr: bool = True
    ocr_mode: str = "always"         # "fallback": chỉ đưa OCR vào prompt khi metadata thiếu trường câu hỏi cần
    use_caption: bool = True
    use_vqa: bool = True
    use_metadata: bool = True
    key_facts: bool = True           # trích sẵn giá trị đúng chất được hỏi (metadata + dòng OCR) lên đầu context
    facts_top1: bool = False         # chỉ trích key facts cho sản phẩm top-1 (tránh lấy số của SP cùng hãng khác vị)
    lang_guard: bool = True          # câu tiếng Việt mà LLM trả lời tiếng Anh -> sinh lại một lần, mồi bằng tiếng Việt
    # lọc + định tuyến câu hỏi thực tế (lạc đề, chèn lệnh, giá, sức khỏe, thiếu tên SP, nhiều ý, không dấu, viết tắt)
    # và câu phản hồi rõ ràng cho từng loại (src/pipeline/guard.py). Chỉ tác dụng khi abstain bật (B5).
    guard: bool = False
    # câu trả lời trái với key fact (có/không chứa chất dị ứng, cảnh báo in trên nhãn, thành phần đầu tiên) ->
    # thay bằng câu dựng từ chính bằng chứng (LLM 1,5B hay thuận theo giả định sai: "không chứa gluten phải không?")
    fact_answer: bool = False
    # nguồn ứng viên theo CHỮ: so khớp mờ câu hỏi với tên mọi SP (token_set_ratio), thêm N SP khớp nhất vào
    # ứng viên và luôn đưa vào rerank — tên ViFoodLabel đảo thứ tự / tên lạ mà e5 bỏ sót (0 = tắt)
    name_cands: int = 0
    # top-1 khớp tên kém nhưng một SP khác trong top-3 khớp tên >= 0,8 -> chọn SP đó thay vì từ chối
    # (dev: cứu 2 câu, 0 chọn nhầm; ngưỡng 0,6 làm 2 câu ngoài kho bị trả lời nhầm)
    name_rescue: bool = False
    # vòng 2 (thử trên dev trước khi dùng): #1 câu dinh dưỡng mà số LLM khác key fact của SP top-1 -> câu dựng từ
    # key fact; #2 reranker (tên trong configs/models.yaml); #3 VLM đọc dạng bao bì; #4 mâu thuẫn theo số VLM đọc
    fact_num: bool = False
    ce_model: str = "cross_encoder"
    vlm_pack: bool = False
    vlm_conflict: bool = False
    # app: câu nối tiếp đã biết SP từ lượt trước -> chỉ dùng bằng chứng của đúng SP đó (thử app: "Còn năng lượng
    # thì sao?" trộn số của Coca-Cola, Coca-Cola Zero…). Không bật trong đánh giá.
    ctx_only: bool = False
    # app (11/12/2026, chạy thử app): (1) top-1 khớp tên chưa đủ mà SP khác trong top-3 khớp ĐỦ tên -> chọn SP đó
    # ("kẹo dẻo Boom vị nho" ra VFL-0409 tên OCR gộp nhiều vị thay vì VFL-0001); (2) câu chỉ nêu hãng/dòng SP
    # ("Bánh Oreo…", "Sữa Vinamilk…") khớp nhiều SP -> hỏi lại SP nào thay vì từ chối "không có trong kho" hay
    # đoán một SP; (3) nhận câu trả lời tiếng Anh dù có tên riêng tiếng Việt viết hoa; (4) bản dịch làm mất tên SP
    # -> nối tên SP (bỏ dấu) vào câu tiếng Anh cho CLIP/ITM. Không bật trong đánh giá (kết quả báo cáo giữ nguyên).
    app_fixes: bool = False
    # từ chối khi ĐỘ PHỦ TÊN của top-1 < ngưỡng (0 = tắt): tỉ lệ từ trong tên SP (không kể hãng) có mặt trong câu hỏi
    # (so mờ >= 85). Chọn trên dev (dev_B4_v3): mọi ngưỡng 0,6–0,8 chặn 12/12 câu ngoài kho, 0/67 câu top-1 đúng;
    # lấy 0,6 (thấp nhất) để chịu được người dùng viết tắt tên. Cách cũ (token_set_ratio cả câu, 0,65) chặn nhầm 2/67.
    name_abstain: float = 0.6
    check_conflict: bool = True
    postcheck: bool = True
    abstain: bool = True             # từ chối theo ngưỡng / ngoài phạm vi / mâu thuẫn / hậu kiểm
    abstain_threshold: float = 0.0   # cross-encoder top-1 gần 0 cả với SP đúng; dev: 0,01 chặn nhầm 5 câu (A10)
    strict_prompt: bool = True
    llm: str = "qwen2.5-1.5b"
    retrieval_only: bool = False     # B1: trả lời bằng metadata của sản phẩm top-1, không LLM
    oracle_ids: tuple[str, ...] = () # Oracle: đưa thẳng ảnh bằng chứng đúng
    blind_pids: tuple[str, ...] = () # nhóm câu "không có metadata": ẩn dữ liệu cấu trúc của các SP này
    max_ctx_chars: int = 3500        # ngân sách context


def preset(name: str, **kw) -> Config:
    off = dict(use_itm=False, use_ce=False, use_name=False, expand=False, use_ocr=False, use_vqa=False,
               key_facts=False,
               check_conflict=False, postcheck=False, abstain=False)
    presets = {
        "B0": Config(name="B0", use_retrieval=False, **{**off, "use_caption": False, "use_metadata": False}),
        "B1": Config(name="B1", retrieval_only=True, **off),
        "B2": Config(name="B2", use_text=False, w_clip=1.0, w_text=0.0, strict_prompt=False, **off),
        "B3": Config(name="B3", strict_prompt=False, name_cands=5,
                     **{**off, "use_itm": True, "use_ce": True, "use_name": True}),
        "B4": Config(name="B4", strict_prompt=False, check_conflict=False, postcheck=False, abstain=False,
                     name_cands=5),
        # cấu hình cuối, chọn trên dev (ghi chú mục 30–37, vòng 2: mục 49–50). Tái hiện vòng 1: --set vlm_pack=false
        # và LABELWISE_VLM=0
        "B5": Config(name="B5", name_cands=5, fact_answer=True, name_rescue=True, guard=True, vlm_pack=True),
        "Oracle": Config(name="Oracle", fact_answer=True, guard=True, vlm_pack=True),
    }
    return replace(presets[name], **kw)


@dataclass
class Result:
    question: str
    answer: str
    citations: list[str]
    abstained: bool
    reason: str | None
    lang: str
    qtype: str
    products: list[dict] = field(default_factory=list)   # [{product_id, score, ...}] sau rerank
    products_pre: list[str] = field(default_factory=list)  # thứ hạng trước rerank
    evidence: list[dict] = field(default_factory=list)   # evidence table
    conflicts: list[str] = field(default_factory=list)
    prompt: str = ""
    raw_answer: str = ""
    llm_citations: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    intent: str = "label"            # ý định do guard định tuyến (src/pipeline/guard.py); "label" khi tắt guard

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- tiền xử lý ----------

_VI_CHARS = re.compile(r"[ăâđêôơưàáạảãằắặẳẵầấậẩẫèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ]", re.I)


def detect_lang(q: str) -> str:
    return "vi" if _VI_CHARS.search(q) else "en"


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


_EN_WORDS = {"the", "is", "of", "contains", "contain", "per", "and", "product", "has", "are", "it", "this",
             "which", "listed", "ingredient", "ingredients", "label", "grams", "does", "not", "with", "in"}


def _looks_english(s: str, q: str = "", skip_caps: bool = False) -> bool:
    """Câu trả lời là tiếng Anh: có ≥ 3 từ chức năng tiếng Anh và < 2 từ có dấu tiếng Việt không lấy từ câu hỏi
    (tên SP tiếng Việt chép từ câu hỏi không tính). Câu chỉ có số "5,4 g [IMG-0001]" không bị coi là tiếng Anh.
    skip_caps: không đếm từ viết hoa chữ đầu (tên riêng: "…is Công ty TNHH Thực phẩm Orion Vina" vẫn là tiếng Anh)."""
    body = re.sub(r"\[?IMG-\d{4}\]?", " ", s)
    en = sum(w in _EN_WORDS for w in re.findall(r"[a-z]+", body.lower()))
    qw = {_fold(w) for w in re.findall(r"\w+", q.lower())}
    words = [w for w in re.findall(r"\w+", body) if not (skip_caps and w[:1].isupper())]
    vi = sum(_fold(w) != w.lower() for w in words if _fold(w) not in qw)
    return en >= 3 and vi < 2


_EN_LEAD = {"the", "according", "this", "there", "it", "yes", "no"}


def _has_english(s: str, q: str = "") -> bool:
    """Câu trả lời tiếng Anh HOẶC trộn Anh–Việt ("The protein content in Sữa bò … là 3,5g", noisy ND021): là tiếng Anh
    theo _looks_english (bỏ tên riêng viết hoa), hoặc mở đầu bằng từ tiếng Anh, hoặc có ≥ 2 từ chức năng tiếng Anh."""
    if _looks_english(s, q, skip_caps=True):
        return True
    body = re.sub(r"\[?IMG-\d{4}\]?", " ", s)
    words = re.findall(r"[A-Za-zÀ-ỹ]+", body)
    if words and words[0].lower() in _EN_LEAD and _fold(words[0]) == words[0].lower():
        return True
    return sum(w.lower() in _EN_WORDS for w in words) >= 2


# dịch câu trả lời tiếng Anh / trộn lẫn sang tiếng Việt (app): có ví dụ mẫu, Qwen 1,5B dịch trọn câu hơn hẳn chỉ dẫn suông
TRANSLATE_VI = ("Dịch TOÀN BỘ câu tiếng Anh sau sang tiếng Việt, không để lại từ tiếng Anh nào (trừ tên sản phẩm). "
                "Giữ nguyên số, đơn vị và mã [IMG-…].\n"
                "Ví dụ: \"The sugar content in Coca-Cola is 10.6 grams per 100 ml [IMG-2965].\" -> "
                "\"Hàm lượng đường trong Coca-Cola là 10.6 gram trên 100 ml [IMG-2965].\"\n\n"
                "Câu cần dịch: \"{a}\"\nBản dịch tiếng Việt:")

# từ khóa so trên chuỗi đã bỏ dấu, chữ thường
OUT_OF_SCOPE = ["gia bao nhieu", "gia ban", "bao nhieu tien", "price", "cost", "mua o dau", "ban o dau",
                "where to buy", "where can i buy", "cua hang nao", "co tot cho suc khoe", "nen an", "nen uong",
                "tieu duong", "diabetes", "benh", "disease", "bac si", "doctor", "giam can", "lose weight",
                "healthy", "lanh manh", "co hai", "harmful", "khuyen mai", "discount", "ship"]
NUTRIENTS = [  # (khóa, từ khóa đã bỏ dấu, cột metadata /100g)
    ("saturated_fat", ["bao hoa", "saturated"], "saturated_fat_100g"),
    ("energy", ["nang luong", "calo", "kcal", "calorie", "energy"], "energy_kcal_100g"),
    ("sugars", ["duong", "sugar"], "sugars_100g"),
    ("fat", ["chat beo", "beo", "fat", "lipid"], "fat_100g"),
    ("carbohydrates", ["carbohydrat", "carb", "glucid", "bot duong"], "carbohydrates_100g"),
    ("proteins", ["dam", "protein"], "proteins_100g"),
    ("sodium", ["natri", "sodium"], "sodium_100g"),
    ("salt", ["muoi", "salt"], "salt_100g"),
    ("fiber", ["chat xo", "fiber", "fibre"], None),
]
NUTRI_WORDS = ["dinh duong", "nutrition", "bao nhieu g", "bao nhieu mg", "how much", "how many", "per 100",
               "tren 100", "moi 100", "trong 100"]
INGR_WORDS = ["thanh phan", "ingredient", "chua", "contain", "di ung", "allergen", "allergy", "gluten",
              "dau phong", "peanut", "lac", "phu gia", "additive", "bot ngot", "msg", "bao quan",
              "preservative", "chat tao", "huong lieu", "flavour", "flavor", "e621", "lactose", "soy", "dau nanh"]


def classify(q: str) -> str:
    f = _fold(q)
    # từ khóa ngoài phạm vi: so theo ranh giới từ, bỏ qua từ IN HOA (thường là tên SP: "5K PRICE", "Healthy Choice"
    # viết hoa) để không nhầm câu hỏi dinh dưỡng thành câu hỏi giá
    f_oos = _fold(re.sub(r"\w+", lambda m: " " if len(m.group()) >= 2 and m.group().isupper() else m.group(), q))
    if any(re.search(r"\b" + re.escape(k) + r"\b", f_oos) for k in OUT_OF_SCOPE):
        return "out_of_scope"
    # khung câu hỏi thông tin chung — xét trước vì tên sản phẩm hay chứa từ khóa ("Sữa Chua", "Dinh Dưỡng")
    general = ["who manufactures", "who makes", "manufacturer", "ai san xuat", "nha san xuat", "khoi luong tinh",
               "net weight", "packaging", "dong goi", "which country", "made in", "san xuat o", "nuoc nao",
               "xuat xu", "origin", "han su dung", "expiry", "ngay san xuat", "mau gi", "what color"]
    if any(re.search(r"\b" + re.escape(k) + r"\b", f) for k in general):
        return "general"
    # hỏi lượng + tên chất -> dinh dưỡng, kể cả khi câu có "contain"/"chứa" ("How much fat does X contain?")
    amount = ["how much", "how many", "bao nhieu", "luong", "content", "amount", "per 100", "tren 100", "trong 100",
              "what is the", "what's the"]
    if asked_nutrient(q) and any(k in f for k in amount):
        return "nutrition"
    if any(k in f for k in INGR_WORDS):
        return "ingredients"
    # câu có/không về chất dị ứng không chứa từ khóa thành phần ("…is milk-free, right?", dev D098)
    from src.pipeline.allergens import asked_allergen
    if re.search(r"free\b|chua|contain|phai khong|right\??\s*$|di ung|allerg", f) and asked_allergen(q):
        return "ingredients"
    if any(k in f for k in NUTRI_WORDS) or asked_nutrient(q):
        return "nutrition"
    return "general"


_ADDR = re.compile(r",|;|\s(?:Lô|Số|số|PO Box|P\.O\.|Địa chỉ|địa chỉ|Address|Đường|đường|KCN|Khu công nghiệp|"
                   r"Km|Km\.|Tòa|tòa|Quận|quận|Phường|phường|Xã|xã)\b|\s\d")


def short_maker(m: str) -> str:
    """Tên nhà sản xuất không kèm địa chỉ: "PT MAYORA INDAH Tbk., PO Box 6138, Jakarta…" -> "PT MAYORA INDAH Tbk.";
    nhiều nhà sản xuất (cách nhau bằng ". ") -> lấy nhà đầu tiên."""
    m = re.sub(r"\s+", " ", unicodedata.normalize("NFC", m or "")).strip(" .")
    if not m:
        return ""
    m = re.sub(r"\b(Co|CO)\.?,?\s+(Ltd|LTD|Limited|Inc)\b\.?", r"\1. \2", m)  # "Co., Ltd." không bị cắt ở dấu phẩy
    cut = _ADDR.search(m)
    short = m[:cut.start()] if cut else m
    # nhiều nhà sản xuất cách nhau ". " -> lấy nhà đầu ("…Tbk. CÔNG TY…"); không tách "Co. Ltd"
    short = re.split(r"(?<=[a-zà-ỹ])\.\s+(?=[A-ZÀ-Ỹ])(?!Ltd|LTD|Limited|Inc)", short)[0]
    short = short.strip(" -–.:")
    if len(short) < 4:
        return m[:80].strip()
    return short if len(short) <= 80 else short[:80].rsplit(" ", 1)[0] + "…"


def has_kw(text: str, kws: list[str]) -> bool:
    """So từ khóa trên chuỗi bỏ dấu; "dinh dưỡng" không phải "đường", "bột đường" là carbohydrate."""
    f = re.sub(r"dinh duong", " ", _fold(text))
    if "duong" in kws:
        f = re.sub(r"bot duong", " ", f)
    return any(re.search(rf"\b{re.escape(k)}", f) for k in kws)


def _other_kw_pos(line: str, key: str) -> int | None:
    """Vị trí (trên chuỗi gốc) của tên chất đầu tiên KHÁC `key` trong dòng, hoặc None. Bỏ dấu từng ký tự để giữ
    nguyên độ dài, nên vị trí trên chuỗi bỏ dấu dùng được cho chuỗi gốc."""
    f = "".join((_fold(c) or " ")[:1] for c in line)
    f = re.sub(r"dinh duong", " " * 10, f)
    pos = [m.start() for k, kws, _ in NUTRIENTS if k != key and not (key == "saturated_fat" and k == "fat")
           for kw in kws for m in [re.search(rf"\b{re.escape(kw)}", f)] if m]
    return min(pos) if pos else None


_HDR_KW = sorted([(kw, k) for k, kws, _ in NUTRIENTS for kw in kws]
                 + [("chat beo bao hoa", "saturated_fat"), ("saturates", "saturated_fat"),
                    ("saturated fat", "saturated_fat"), ("bot duong", "carbohydrates")],
                 key=lambda t: -len(t[0]))
_HDR_RE = re.compile(r"\b(" + "|".join(re.escape(kw) for kw, _ in _HDR_KW) + ")")
_HDR_MAP = dict(_HDR_KW)


def _header_keys(line: str) -> list[str]:
    """Các chất được nêu tên trong dòng, theo thứ tự xuất hiện: "CHẤT BÉO CHẤT BÉO BÃO HÒA NATRI" ->
    [fat, saturated_fat, sodium] ("chất béo bão hòa" là một tên, không phải "béo" + "bão hòa")."""
    f = re.sub(r"dinh duong", " " * 10, _fold(line))
    return [_HDR_MAP[m.group(1)] for m in _HDR_RE.finditer(f)]


CUES = ["how much", "how many", "bao nhieu", "what is the", "what's the", "luong"]


def asked_nutrient(q: str) -> tuple[str, list[str], str | None] | None:
    """Chất được hỏi. Tên sản phẩm có thể chứa từ khóa ("Monster Energy", "Sugar free") nên ưu tiên từ khóa
    đứng sau từ hỏi ("how much sugar", "bao nhiêu đường"); không có thì lấy từ khóa xuất hiện sớm nhất."""
    f = re.sub(r"dinh duong", "          ", _fold(q))  # giữ nguyên độ dài để vị trí khớp
    cue = min((m.end() for c in CUES for m in [re.search(rf"\b{c}\b", f)] if m), default=None)
    hits = []
    for key, kws, col in NUTRIENTS:
        g = re.sub(r"bot duong", "         ", f) if "duong" in kws else f
        pos = [m.start() for k in kws for m in re.finditer(rf"\b{re.escape(k)}", g)]
        if pos:
            hits.append((pos, (key, kws, col)))
    if not hits:
        return None
    if cue is not None:
        after = [(min(p for p in pos if p >= cue), n) for pos, n in hits if any(p >= cue for p in pos)]
        if after:
            return min(after, key=lambda x: x[0])[1]
    return min(((min(pos), n) for pos, n in hits), key=lambda x: x[0])[1]


# ---------- tiện ích ----------

def _minmax(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    lo, hi = float(np.min(x)), float(np.max(x))
    return np.ones_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


def _image(path: str, max_side: int = 512) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(ROOT / path)).convert("RGB")
    im.thumbnail((max_side, max_side))
    return im


def _s(x) -> str:
    return x if isinstance(x, str) else ""


def _num(v):
    """33.599998474121094 -> 33.6 (số float32 của OFF)."""
    return f"{round(float(v), 2):g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else v


class Timer:
    def __init__(self, trace: list, step: str):
        self.trace, self.step = trace, step

    def __enter__(self):
        self.t = time.time()
        self.info: dict = {}
        return self.info

    def __exit__(self, *a):
        self.trace.append({"step": self.step, "ms": round((time.time() - self.t) * 1000, 1), **self.info})


# ---------- pipeline ----------

class Pipeline:
    def __init__(self, registry: ModelRegistry = REGISTRY):
        self.reg = registry
        if not META.exists():
            raise FileNotFoundError("Thiếu data/processed/metadata.parquet: python -m src.data.build_metadata")
        self.meta = pd.read_parquet(META).set_index("img_id", drop=False)
        if os.environ.get("LABELWISE_OCRFIX") == "1":  # O1: hậu xử lý OCR theo từ điển miền (src/offline/ocr_postfix)
            from src.offline.ocr_postfix import fix_text
            self.meta["ocr_text"] = self.meta.ocr_text.map(
                lambda t: fix_text(t, edit1=True, context=True, g9=True, min_len=3))
        # O2: dòng "[VLM] ..." (src/offline/vlm_extract). "1" = luôn đặt lên đầu ocr_text; "fallback" = chỉ dùng cho SP
        # thiếu dữ liệu cấu trúc mà câu hỏi cần (dev: VLM làm giảm 96,0 -> 89,3% khi có metadata, nhưng tăng
        # 46,8 -> 64,5% khi không có) — xem build_evidence
        self._vlm_mode = os.environ.get("LABELWISE_VLM", "0")
        if self._vlm_mode in ("1", "fallback"):
            from src.offline.vlm_extract import OUT as VLM_DIR, parse_json, to_lines
            files = sorted(VLM_DIR.glob("*.parquet"))
            lines = {}
            if files:
                v = pd.concat([pd.read_parquet(f) for f in files]).drop_duplicates("img_id", keep="last")
                lines = {r.img_id: to_lines(parse_json(r.raw)) for r in v.itertuples()}
            if self._vlm_mode == "1":
                self.meta["ocr_text"] = [
                    (lines[i] + "\n" + (t if isinstance(t, str) else "")).strip() if lines.get(i) else t
                    for i, t in zip(self.meta.img_id, self.meta.ocr_text)]
            else:
                self.meta["vlm_text"] = [lines.get(i, "") for i in self.meta.img_id]
        self._indexes = None
        self._vqa_cache: dict[tuple[str, str], str] = {}
        self._tr_cache: dict[str, str] = {}

    # --- index (nạp lười) ---
    @property
    def indexes(self):
        if self._indexes is None:
            import faiss
            missing = [p for p in ("clip.faiss", "text.faiss", "index_ids.csv") if not (CACHE / p).exists()]
            if missing:
                raise FileNotFoundError(f"Thiếu {missing} trong cache/: python -m src.offline.embed all")
            ids = pd.read_csv(CACHE / "index_ids.csv").img_id.tolist()
            pid = self.meta.loc[ids].product_id.to_numpy()
            rows: dict[str, list[int]] = {}
            for i, p in enumerate(pid):
                rows.setdefault(p, []).append(i)
            self._indexes = {"ids": ids, "pid_rows": rows,
                             "clip": faiss.read_index(str(CACHE / "clip.faiss")),
                             "text": faiss.read_index(str(CACHE / f"{TEXT_IDX}.faiss")),
                             # vector gốc để chấm lại mọi ứng viên ở cả hai nguồn (fusion không thiếu điểm)
                             "clip_emb": np.load(CACHE / "clip.npy"),
                             "text_emb": np.load(CACHE / f"{TEXT_IDX}.npy")}
        return self._indexes

    # --- mô hình ---
    def translate(self, q: str) -> str:
        if q in self._tr_cache:
            return self._tr_cache[q]
        m = self.reg.get("translator")
        inp = m.proc([q], return_tensors="pt", truncation=True).to(m.device)
        with torch.no_grad():
            out = m.model.generate(**inp, max_new_tokens=96, num_beams=4)
        self._tr_cache[q] = m.proc.decode(out[0], skip_special_tokens=True)
        return self._tr_cache[q]

    def clip_text(self, q: str) -> np.ndarray:
        m = self.reg.get("clip")
        inp = m.proc(text=[q], return_tensors="pt", padding=True, truncation=True, max_length=77).to(m.device)
        with torch.no_grad():
            e = m.model.get_text_features(**inp)
        if not isinstance(e, torch.Tensor):
            e = e.pooler_output
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()

    def e5_query(self, q: str) -> np.ndarray:
        from src.offline.embed import encode_e5
        m = self.reg.get("e5")
        return encode_e5(["query: " + q], model=m.model, tok=m.proc)

    def itm(self, q_en: str, paths: list[str]) -> np.ndarray:
        m = self.reg.get("blip_itm")
        ims = [_image(p, 384) for p in paths]
        inp = m.proc(images=ims, text=[q_en] * len(ims), return_tensors="pt", padding=True,
                     truncation=True, max_length=64).to(m.device)
        inp["pixel_values"] = inp["pixel_values"].to(m.dtype)
        with torch.no_grad():
            logits = m.model(**inp, use_itm_head=True).itm_score
        return torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()

    def cross_encoder(self, q: str, texts: list[str], name: str = "cross_encoder") -> np.ndarray:
        m = self.reg.get(name)
        inp = m.proc([q] * len(texts), texts, return_tensors="pt", padding=True, truncation=True,
                     max_length=320).to(m.device)
        with torch.no_grad():
            logits = m.model(**inp).logits.float().squeeze(-1)
        return torch.sigmoid(logits).cpu().numpy().reshape(-1)

    def vqa(self, img_id: str, path: str, q_en: str) -> str:
        key = (img_id, q_en)
        if key not in self._vqa_cache:  # cache LRU đơn giản theo (img_id, câu hỏi)
            m = self.reg.get("blip_vqa")
            inp = m.proc(images=_image(path, 384), text=q_en, return_tensors="pt").to(m.device)
            inp["pixel_values"] = inp["pixel_values"].to(m.dtype)
            with torch.no_grad():
                out = m.model.generate(**inp, max_new_tokens=12)
            if len(self._vqa_cache) > 2000:
                self._vqa_cache.pop(next(iter(self._vqa_cache)))
            self._vqa_cache[key] = m.proc.decode(out[0], skip_special_tokens=True).strip()
        return self._vqa_cache[key]

    def generate(self, llm: str, prompt: str, max_new_tokens: int = 160) -> str:
        if llm.startswith("gemini"):  # lựa chọn phụ trong app (src/pipeline/gemini.py), không dùng khi đánh giá
            from src.pipeline import gemini
            try:
                return gemini.generate(prompt, max_new_tokens)
            except gemini.GeminiError as ex:  # hết lượt / mất mạng / thiếu khóa -> dùng mô hình chạy máy, ghi lý do
                self.llm_fallback = str(ex)
                llm = "qwen2.5-1.5b"
        m = self.reg.get(llm)
        if self.reg.specs[llm]["kind"] == "causal":
            msgs = [{"role": "user", "content": prompt}]
            ids = m.proc.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                             enable_thinking=False,
                                             return_dict=True).to(m.device)
            with torch.no_grad():
                out = m.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
            return m.proc.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        inp = m.proc(prompt, return_tensors="pt", truncation=True, max_length=1024).to(m.device)
        with torch.no_grad():
            out = m.model.generate(**inp, max_new_tokens=max_new_tokens, num_beams=2)
        return m.proc.decode(out[0], skip_special_tokens=True).strip()

    # --- dữ liệu sản phẩm ---
    _blind: frozenset = frozenset()
    _route = None  # Route của guard cho lượt hỏi hiện tại (None khi tắt guard)

    def _answer_multi(self, r, cfg: Config, context: str | None) -> Result:
        """Câu nhiều ý: trả lời từng câu con (tối đa 3); câu sau không nêu SP thì dùng SP của câu trước làm ngữ cảnh."""
        parts: list[Result] = []
        ctx = context
        for sq in r.subqs:
            sub = self.answer(sq, cfg, context=ctx)
            parts.append(sub)
            if sub.products and not sub.abstained:
                ctx = sub.products[0].get("product_name") or ctx
        lines = [f"{i}) {p.answer}" for i, p in enumerate(parts, 1)]
        res = Result(r.q, "\n".join(lines), list(dict.fromkeys(c for p in parts for c in p.citations)),
                     all(p.abstained for p in parts), "; ".join(f"{i}: {p.reason}" for i, p in enumerate(parts, 1)
                                                               if p.reason) or None,
                     r.lang, "multi", intent="multi")
        res.products = next((p.products for p in parts if p.products), [])
        res.products_pre = next((p.products_pre for p in parts if p.products_pre), [])
        res.evidence = [e for p in parts for e in p.evidence]
        res.conflicts = [c for p in parts for c in p.conflicts]
        res.raw_answer = "\n".join(p.raw_answer for p in parts)
        res.llm_citations = list(dict.fromkeys(c for p in parts for c in p.llm_citations))
        res.trace = [{"step": "guard", "ms": 0.0, "intent": "multi", "subqs": r.subqs}] + [
            dict(t, sub=i) for i, p in enumerate(parts, 1) for t in p.trace]
        return res
    BLIND_COLS = ("category", "quantity", "manufacturer", "origin", "ingredients_text", "additives",
                  "nutrition_basis", "nutriments")

    def product_rows(self, pid: str) -> pd.DataFrame:
        rows = self.meta[self.meta.product_id == pid]
        if pid in self._blind:  # giả lập SP chưa có dữ liệu cấu trúc: chỉ còn tên, hãng và ảnh (OCR, caption)
            rows = rows.copy()
            for c in self.BLIND_COLS:
                rows[c] = None
            for c in [c for c in rows.columns if c.endswith("_100g")]:
                rows[c] = np.nan
            rows["allergens"] = [[] for _ in range(len(rows))]
            rows["warnings"] = [[] for _ in range(len(rows))]
        return rows

    def rep_image(self, pid: str) -> pd.Series:
        """Ảnh đại diện để rerank: ảnh mặt trước; ViFoodLabel chỉ có ảnh nhãn."""
        rows = self.product_rows(pid)
        front = rows[rows.image_type == "front"]
        return (front if len(front) else rows).iloc[0]

    def product_label(self, pid: str) -> str:
        r0 = self.product_rows(pid).iloc[0]
        name = _s(r0.product_name) or "(không rõ tên)"
        b = _s(r0.brand).split(",")[0].strip()
        return f"{name} ({b})" if b and b.lower() not in name.lower() else name

    def product_text(self, pid: str) -> str:
        r = self.product_rows(pid)
        r0 = r.iloc[0]
        parts = [_s(r0.product_name), _s(r0.brand), _s(r0.category), _s(r0.ingredients_text)[:300]]
        if not _s(r0.product_name):  # ViFoodLabel thiếu tên: dùng đầu OCR
            parts.append(" ".join(_s(t) for t in r.ocr_text)[:400])
        return " | ".join(p for p in parts if p)

    # --- các bước ---
    def retrieve(self, q: str, q_en: str, cfg: Config, trace: list) -> pd.DataFrame:
        """Lấy Top-N ảnh từ từng index, gộp thành sản phẩm ứng viên, rồi chấm lại MỌI ứng viên ở cả hai nguồn
        (cosine lớn nhất trên các ảnh của sản phẩm) trước khi chuẩn hóa min-max và cộng có trọng số.
        Không điền giá trị thiếu: một sản phẩm chỉ có trong danh sách CLIP vẫn có điểm e5 thật."""
        idx = self.indexes
        ids = np.array(idx["ids"])
        pid_of = self.meta.product_id
        qv, cands = {}, []
        if cfg.use_clip and cfg.w_clip > 0:
            with Timer(trace, "retrieval_clip") as info:
                qv["clip"] = self.clip_text(q_en)
                s, i = idx["clip"].search(qv["clip"], cfg.top_n)
                cands += [pid_of[x] for x in ids[i[0]]]
                info["top"] = [{"img_id": a, "clip": round(float(b), 4)} for a, b in zip(ids[i[0]][:5], s[0][:5])]
        if cfg.use_text and cfg.w_text > 0:
            with Timer(trace, "retrieval_text") as info:
                qv["text"] = self.e5_query(q)
                s, i = idx["text"].search(qv["text"], cfg.top_n)
                cands += [pid_of[x] for x in ids[i[0]]]
                info["top"] = [{"img_id": a, "text": round(float(b), 4)} for a, b in zip(ids[i[0]][:5], s[0][:5])]
        named: list[str] = []
        if cfg.name_cands > 0:
            from rapidfuzz import fuzz, process
            with Timer(trace, "retrieval_name") as info:
                if getattr(self, "_labels", None) is None:
                    pids = list(dict.fromkeys(self.meta.product_id))
                    self._labels = (pids, [_fold(self.product_label(x)) for x in pids])
                hits = process.extract(_fold(q), self._labels[1], scorer=fuzz.token_set_ratio, limit=cfg.name_cands)
                named = [self._labels[0][h[2]] for h in hits if h[1] >= 60]
                full = [p for p in self.names_in_query(q) if p not in named]  # tên riêng nằm trọn trong câu hỏi
                named += full
                cands += named
                info["top"] = [{"product_id": self._labels[0][h[2]], "name": round(h[1] / 100, 2)} for h in hits[:5]]
                if full:
                    info["name_in_query"] = full
        prod = pd.DataFrame({"product_id": list(dict.fromkeys(cands))})
        prod["namecand"] = prod.product_id.isin(named)
        score = np.zeros(len(prod))
        for c, w in (("clip", cfg.w_clip), ("text", cfg.w_text)):
            if c in qv:
                emb = idx[f"{c}_emb"]
                sims = emb @ qv[c][0]
                prod[c] = [float(sims[idx["pid_rows"][p]].max()) for p in prod.product_id]
                score += w * _minmax(prod[c].to_numpy())
        prod["ret"] = score
        return prod.sort_values("ret", ascending=False).reset_index(drop=True)

    def rerank(self, q: str, q_en: str, prod: pd.DataFrame, cfg: Config, trace: list) -> pd.DataFrame:
        head = prod.head(max(cfg.top_k * 4, 10))  # rerank Top-10..12 sản phẩm
        if "namecand" in prod:  # + ứng viên theo tên (dù điểm dense thấp)
            head = pd.concat([head, prod[prod.namecand & ~prod.product_id.isin(head.product_id)]])
        prod = head.copy()
        prod["final"] = prod.ret
        if cfg.use_itm or cfg.use_ce or cfg.use_name:
            final = cfg.w_ret * _minmax(prod.ret.to_numpy())
            if cfg.use_name:
                from rapidfuzz import fuzz
                with Timer(trace, "rerank_name_match") as info:
                    fq = _fold(q)
                    full = set(self.names_in_query(q, limit=10))
                    prod["name"] = [1.0 if str(p) in full else fuzz.token_set_ratio(fq, _fold(self.product_label(p))) / 100
                                    for p in prod.product_id]
                    info["top"] = prod["name"].round(2).head(5).tolist()
                final = final + cfg.w_name * prod["name"].to_numpy()  # điểm tuyệt đối 0..1, không min-max
            if cfg.use_itm:
                with Timer(trace, "rerank_blip_itm") as info:
                    prod["itm"] = self.itm(q_en, [self.rep_image(p).image_path for p in prod.product_id])
                    info["n"] = len(prod)
                final = final + cfg.w_itm * _minmax(prod.itm.to_numpy())
            if cfg.use_ce:
                with Timer(trace, "rerank_cross_encoder") as info:
                    prod["ce"] = self.cross_encoder(q, [self.product_text(p) for p in prod.product_id], cfg.ce_model)
                    info["n"] = len(prod)
                final = final + cfg.w_ce * _minmax(prod.ce.to_numpy())
            prod["final"] = final
        prod = prod.sort_values("final", ascending=False).reset_index(drop=True)
        # độ tin cậy tuyệt đối của top-1 (điểm đã min-max luôn = 1 nên không dùng để từ chối được)
        conf = prod.ce if "ce" in prod else prod.itm if "itm" in prod else None
        prod["conf"] = conf if conf is not None else np.nan
        return prod

    def ocr_snippet(self, text: str, q: str, qtype: str, max_lines: int = 8) -> str:
        if not isinstance(text, str) or not text.strip():
            return ""
        lines = [ln for ln in text.split("\n") if ln.strip()]
        nut = asked_nutrient(q)
        kws = list(nut[1]) if nut else []
        if qtype == "ingredients":
            kws += ["thanh phan", "ingredient", "chua", "contain", "di ung", "allerg"]
        if qtype == "general":  # nhà sản xuất / khối lượng tịnh / xuất xứ thường in cuối nhãn
            kws += ["san xuat", "manufactur", "product of", "produced", "cong ty", "company", "co., ltd", "khoi luong",
                    "net weight", "net wt", "trong luong", "xuat xu", "origin", "made in", "phan phoi", "distribut"]
        kws += [w for w in _fold(q).split() if len(w) >= 4]
        hits = [i for i, ln in enumerate(lines) if any(k in _fold(ln) for k in kws)]
        if not hits:
            return " / ".join(lines[:max_lines])
        keep = sorted({j for i in hits for j in (i, i + 1, i + 2) if j < len(lines)})
        if qtype == "ingredients":  # đoạn thành phần thường dài nhiều dòng
            keep = sorted({j for i in hits for j in range(i, min(len(lines), i + 6))})
        return " / ".join(lines[j] for j in keep[:max_lines * 2])

    def metadata_text(self, r: pd.Series, qtype: str) -> str:
        parts = [f"name: {_s(r.product_name)}" if _s(r.product_name) else "",
                 f"brand: {_s(r.brand)}" if _s(r.brand) else "",
                 f"quantity: {_s(r.quantity)}" if _s(r.quantity) else ""]
        if r.source == "ViFoodLabel":
            parts += [f"manufacturer: {_s(r.manufacturer)}" if _s(r.manufacturer) else "",
                      f"origin: {_s(r.origin)}" if _s(r.origin) else ""]
        if qtype in ("nutrition", "general") and _s(r.nutriments):
            basis = _s(r.nutrition_basis) or "label"
            parts.append(f"nutrition per {basis}: " + "; ".join(
                f"{k}={_num(v)}" for k, v in json.loads(r.nutriments).items()))
            if r.source == "self" and basis not in ("100g", "100ml"):
                vals = {c.replace("_100g", ""): round(r[c], 2) for c in
                        ("energy_kcal_100g", "sugars_100g", "fat_100g", "proteins_100g",
                         "carbohydrates_100g", "sodium_100g") if pd.notna(r[c])}
                parts.append("per 100g/ml: " + "; ".join(f"{k}={v}" for k, v in vals.items()))
        if qtype in ("ingredients", "general") and _s(r.ingredients_text):
            parts.append("ingredients: " + _s(r.ingredients_text)[:600])
            if len(r.allergens):
                parts.append("allergens: " + ", ".join(r.allergens))
        if qtype == "ingredients" and len(r.warnings):
            parts.append("warnings/traces: " + ", ".join(list(r.warnings)[:4]))
        return "; ".join(p for p in parts if p)

    def build_evidence(self, q: str, q_en: str, qtype: str, pids: list[str], scores: dict,
                       cfg: Config, trace: list, only_ids: tuple[str, ...] = ()) -> list[dict]:
        want = {"nutrition": ["nutrition", "label", "barcode", "front"],
                "ingredients": ["ingredients", "label", "barcode", "front"],
                "general": ["front", "label", "barcode", "ingredients", "nutrition"],
                "out_of_scope": ["front", "label"]}[qtype]
        ev = []
        with Timer(trace, "evidence") as info:
            for pid in pids:
                rows = self.product_rows(pid)
                rows = rows[rows.usable | (rows.image_type == "front")]
                if only_ids:
                    rows = rows[rows.img_id.isin(only_ids)]
                elif cfg.expand:
                    rows = rows[rows.image_type.isin(want)]
                else:  # không mở rộng: chỉ ảnh đại diện
                    rows = rows[rows.img_id == self.rep_image(pid).img_id]
                rows = rows.assign(_o=rows.image_type.map({t: i for i, t in enumerate(want)}).fillna(9))
                meta_done = False
                for r in rows.sort_values("_o").itertuples():
                    e = {"img_id": r.img_id, "product_id": pid, "image_type": r.image_type,
                         "score": round(float(scores.get(pid, np.nan)), 3), "source": r.source,
                         "image_path": r.image_path, "caption": "", "vqa": "", "ocr": "", "metadata": ""}
                    if cfg.use_caption:
                        e["caption"] = _s(r.caption)
                    if cfg.use_ocr and r.image_type != "front":
                        text = r.ocr_text
                        vt = getattr(r, "vlm_text", "") if getattr(self, "_vlm_mode", "0") == "fallback" else ""
                        if vt and (pid in self._blind or not self.meta_covers(pid, q, qtype)):
                            text = (vt + "\n" + (text if isinstance(text, str) else "")).strip()
                        e["ocr"] = self.ocr_snippet(text, q, qtype)
                    if cfg.use_metadata and not meta_done:  # metadata gắn vào ảnh đầu của sản phẩm
                        e["metadata"] = self.metadata_text(pd.Series(r._asdict()), qtype)
                        meta_done = True
                    ev.append(e)
            info["n_images"] = len(ev)
        if cfg.use_vqa and qtype in ("general",):
            with Timer(trace, "vqa") as info:
                for e in ev:
                    if e["image_type"] in ("front", "label"):
                        e["vqa"] = self.vqa(e["img_id"], e["image_path"], q_en)
                info["n"] = sum(1 for e in ev if e["vqa"])
        return ev

    def conflicts(self, q: str, qtype: str, ev: list[dict], use_vlm: bool = False) -> list[str]:
        """Metadata (trên 100 g) lệch với số OCR đọc được ở dòng cùng tên chất, khi nhãn có ghi 'per 100'."""
        if qtype != "nutrition":
            return []
        nut = asked_nutrient(q)
        if not nut or not nut[2]:
            return []
        out = []
        # chỉ xét sản phẩm top-1 (sản phẩm được hỏi); sản phẩm khác trong context không làm hỏng câu trả lời
        for pid in list(dict.fromkeys(e["product_id"] for e in ev))[:1]:
            rows = self.product_rows(pid)
            r0 = rows.iloc[0]
            val = r0[nut[2]]
            if pd.isna(val) or _s(r0.nutrition_basis) not in ("100g", "100ml"):
                continue
            if nut[0] == "sodium":
                val = val * 1000  # nhãn ghi mg
            if use_vlm:  # số VLM đọc trên nhãn (cột 100 g/ml) lệch metadata, và không dòng OCR nào ủng hộ metadata
                v = self._vlm_value(rows, nut)
                tol = max(0.05 * abs(val), 0.5)
                if v is not None and nut[0] == "energy" and abs(v[0] / 4.184 - val) <= tol:
                    v = None  # VLM chép số kJ nhưng ghi đơn vị kcal (dev: 81 ≈ 19 kcal × 4,184) -> không phải mâu thuẫn
                if v is not None and abs(v[0] - val) > tol:
                    ocr_ok = any(abs(x.value - val) <= max(0.05 * abs(val), 0.5)
                                 for r in rows.itertuples() if _s(r.ocr_text)
                                 for ln in r.ocr_text.split("\n") if has_kw(ln, nut[1]) and not ln.startswith("[VLM]")
                                 for x in numbers_in_text(ln))
                    if not ocr_ok:
                        out.append(f"{v[1]}: metadata {nut[0]}={val:g} nhưng VLM đọc trên nhãn {v[0]:g} (per 100)")
                        continue
            for r in rows[rows.image_type.isin(["nutrition", "label", "barcode"])].itertuples():
                if (not _s(r.ocr_text) or (r.ocr_conf or 0) < 0.6
                        or not re.search(r"100\s*(g|ml|gr|gam)\b", r.ocr_text, re.I)):
                    continue
                lines = r.ocr_text.split("\n")
                for i, ln in enumerate(lines):
                    if not has_kw(ln, nut[1]):
                        continue
                    if ln.startswith("[VLM]") and "(per" in ln and not re.search(r"per 100\s*(g|ml)", ln, re.I):
                        continue  # VLM đọc theo khẩu phần (30 g, 1 gói): không so với số /100 g của metadata
                    # dòng danh sách thành phần ("Thành phần: Đường, nước, nước cốt chanh 12%") không phải dòng
                    # giá trị dinh dưỡng — OCR tốt hơn (VietOCR) đọc đúng chữ "Đường" nên trước đây bị báo mâu thuẫn nhầm
                    fl = _fold(ln)
                    if re.search(r"thanh phan|ingredient", fl) or ln.count(",") >= 2:
                        continue
                    keys = _header_keys(ln)
                    if len(keys) >= 2 and nut[0] in keys and \
                            len([x for x in numbers_in_text(ln) if x.kind == "exact"]) < len(keys):
                        # bảng in theo cột: dòng tên nhiều chất, số nằm ở dòng dưới theo cùng thứ tự
                        # ("CHẤT BÉO CHẤT BÉO BÃO HÒA NATRI" / "37g 17g 530mg" -> natri = 530mg). Không có dòng số
                        # đủ cột thì không biết số nào của chất nào -> không so (Monster Ultra: "... BÃO HÒA 33")
                        col = None
                        for nx in lines[i + 1:i + 3]:
                            ex = [x for x in numbers_in_text(nx) if x.kind == "exact"]
                            if len(ex) == len(keys):
                                col = ex[keys.index(nut[0])]
                                window = f"{ln} / {nx}"
                                nums = [x for x in numbers_in_text(nx) if x.raw == col.raw]
                                break
                        if col is None:
                            break
                    else:
                        # gom thêm tối đa 2 dòng sau (số hay rớt xuống dòng dưới) nhưng dừng ở tên chất khác, để
                        # không lấy số của chất béo cho đường ("Energy 812kJ," / "193kcal Fat 3.3g" -> giữ "193kcal")
                        win = [ln]
                        for nx in lines[i + 1:i + 3]:
                            cut = _other_kw_pos(nx, nut[0])
                            if cut is not None:
                                win.append(nx[:cut])
                                break
                            win.append(nx)
                        window = " ".join(win)
                        nums = numbers_in_text(window)  # gồm cả cách đọc đã sửa lỗi OCR ("<05g" -> 0.5)
                    # bỏ số mang đơn vị không phải của chất này ("Fat 3,8 g ... Cholesterol 103 mg" -> bỏ 103 mg)
                    want = {"energy": {"kcal", "cal", "kj"}, "sodium": {"mg", "g"}}.get(nut[0], {"g", "mg"})
                    bad = {"mg", "g", "kcal", "cal", "kj", "%", "ml", "l", "kg", "mcg"} - want
                    if nut[0] not in ("sodium", "energy"):
                        bad |= {"mg"}
                    nums = [x for x in nums
                            if (re.search(r"[a-zµ%]+$", x.raw.strip().lower()) or [""])[0] not in bad]
                    if nut[0] == "energy":  # số trần trên dòng năng lượng hay là %DV / số dòng khác (dev ND040, ND045)
                        nums = [x for x in nums if (re.search(r"[a-z]+$", x.raw.strip().lower()) or [""])[0]
                                in ("kcal", "cal", "kj")]
                    # dung sai 5%: nhãn và metadata hay lệch do làm tròn / quy đổi kJ-kcal (346 vs 347)
                    if any(x.kind == "exact" for x in nums) and not any(
                            abs(x.value - val) <= max(0.05 * abs(val), 0.5) for x in nums):
                        out.append(f"{r.img_id}: metadata {nut[0]}={val:g} nhưng nhãn đọc được "
                                   f"'{window[:60]}'")
                    break
        return out

    def _vlm_value(self, rows: pd.DataFrame, nut) -> tuple[float, str] | None:
        """Giá trị VLM đọc cho chất `nut` (đổi về đơn vị của metadata: sodium mg, năng lượng kcal), chỉ khi VLM ghi
        khẩu phần 100 g/ml. Trả (giá trị, img_id) hoặc None."""
        js = self.vlm_json()
        for r in rows.itertuples():
            d = js.get(r.img_id)
            if not d or not re.search(r"100\s*(g|ml)", str(d.get("nutrition_basis", "")), re.I):
                continue
            for n in d.get("nutrients") or []:
                if not isinstance(n, dict) or not has_kw(str(n.get("name", "")), nut[1]):
                    continue
                m = re.search(r"\d+(?:[.,]\d+)?", str(n.get("value", "")))
                if not m:
                    continue
                x, u = float(m.group(0).replace(",", ".")), str(n.get("unit", "")).lower()
                if nut[0] == "sodium" and u.strip() == "g":
                    x *= 1000
                if nut[0] == "energy" and "kj" in u:
                    continue
                return x, r.img_id
        return None

    def key_facts(self, q: str, qtype: str, ev: list[dict], pack: bool = False) -> list[str]:
        """Bước 5 (trích bằng chứng có mục tiêu): với câu dinh dưỡng, lấy giá trị của đúng chất được hỏi cho từng
        sản phẩm trong context, kèm dòng OCR trên nhãn. Tránh để LLM nhỏ tự dò và lấy nhầm dòng."""
        if qtype == "ingredients":
            return self.ingredient_facts(q, ev)
        if pack and qtype == "general" and re.search(r"dong goi|bao bi|packag|come in|kind of contain", _fold(q)):
            from src.offline.vlm_extract import PACK_VI
            self._fstruct, facts = {}, []
            for pid in dict.fromkeys(e["product_id"] for e in ev):
                front = self.rep_image(pid)
                lab = self.vlm_pack().get(front.img_id)
                if lab:
                    facts.append(f"[{front.img_id}] {self.product_label(pid)} — packaging seen on the front photo: "
                                 f"{lab} ({PACK_VI[lab]})")
                    self._fstruct[pid] = {"kind": "pack", "lab": lab, "cite": front.img_id,
                                          "name": self.product_label(pid)}
            return facts
        nut = asked_nutrient(q) if qtype == "nutrition" else None
        if not nut:
            return []
        key, kws, col = nut
        unit = {"energy": "kcal", "sodium": "mg"}.get(key, "g")
        facts = []
        self._fstruct = {}
        for pid in dict.fromkeys(e["product_id"] for e in ev):
            pev = [e for e in ev if e["product_id"] == pid]
            cite = next((e["img_id"] for e in pev if e["image_type"] in ("nutrition", "label", "barcode")),
                        pev[0]["img_id"])
            r0 = self.product_rows(pid).iloc[0]
            val = None
            if r0.source.startswith("OFF") and col and pd.notna(r0[col]):
                v = r0[col] * (1000 if key == "sodium" else 1)
                val = f"{_num(v)} {unit} per 100 g/ml (metadata)"
            elif _s(r0.nutriments):
                for k, v in json.loads(r0.nutriments).items():
                    if has_kw(k.replace("_", " "), kws):
                        u = "" if isinstance(v, str) else (" mg" if k.endswith("_mg") else
                                                           " kcal" if "kcal" in k else " g")
                        basis = _s(r0.nutrition_basis)
                        val = f"{_num(v)}{u}" + (f" per {basis}" if basis else " (as printed on label)")
                        break
            line = self.nutrient_text([e for e in pev if e["ocr"]], kws)[:120]
            num = re.search(r"\d+(?:[.,]\d+)?", val or "")
            if num:
                self._fstruct[pid] = {"kind": "nutrient", "key": key, "num": float(num.group(0).replace(",", ".")),
                                      "text": re.sub(r"\s*\((metadata|as printed on label)\)", "", val),
                                      "name": self.product_label(pid), "cite": cite}
            if val or line:
                facts.append(f"[{cite}] {self.product_label(pid)} — {key}: {val or 'n/a'}"
                             + (f"; label text: '{line}'" if line else ""))
        return facts

    def ingredient_facts(self, q: str, ev: list[dict]) -> list[str]:
        """Câu thành phần: (a) "thành phần đầu tiên" -> mục đầu của danh sách thành phần; (b) câu có/không về chất
        dị ứng -> đối chiếu nguồn dị ứng trong thành phần + tag dị ứng OFF + cảnh báo in trên nhãn."""
        from src.pipeline.allergens import asked_allergen, find_sources, off_tag
        f = _fold(q)
        first = re.search(r"dau tien|first (listed )?ingredient", f)
        # (c) hỏi nội dung cảnh báo dị ứng ("có cảnh báo dị ứng gì?", "what allergen warning...") -> chép nguyên văn
        warn = re.search(r"canh bao di ung|thong tin di ung|di ung (gi|nao)|allergen (warning|information|statement)"
                         r"|what allergens|which allergens", f)
        al = (asked_allergen(q) if not warn and re.search(r"chua|contain|free|allerg|di ung|phai khong|right\?", f)
              else None)
        if not first and not al and not warn:
            return []
        facts = []
        self._fstruct = {}  # pid -> kết luận có cấu trúc (dùng cho fact_answer)
        for pid in dict.fromkeys(e["product_id"] for e in ev):
            pev = [e for e in ev if e["product_id"] == pid]
            cite = next((e["img_id"] for e in pev if e["image_type"] in ("ingredients", "label", "barcode")),
                        pev[0]["img_id"])
            r0 = self.product_rows(pid).iloc[0]
            ing = _s(r0.ingredients_text)
            name = self.product_label(pid)
            if warn:
                printed = [str(t) for t in r0.allergens if not str(t).startswith("en:")]
                tags = [str(t)[3:] for t in r0.allergens if str(t).startswith("en:")]
                traces = [str(t).removeprefix("en:") for t in r0.warnings]
                if printed:
                    facts.append(f"[{cite}] {name} — allergen warning printed on the label (copy it verbatim): "
                                 f"\"{'; '.join(printed)}\"")
                    self._fstruct[pid] = {"kind": "warning", "text": "; ".join(printed), "cite": cite, "name": name}
                elif tags or traces:
                    facts.append(f"[{cite}] {name} — allergens: {', '.join(tags) or 'none listed'}"
                                 + (f"; may contain traces of: {', '.join(traces)}" if traces else ""))
                else:
                    # metadata trống hoặc bị ẩn: đọc cảnh báo từ ảnh (dòng VLM trước, rồi dòng OCR); không đọc được
                    # thì KHÔNG khẳng định "không có cảnh báo" (trước đây câu này xúi LLM trả lời sai)
                    vl, ol = self._label_lines(pev, r"\[vlm\] canh bao di ung", r"di ung|allerg|co chua|contains|may contain|co the chua")
                    if vl:
                        facts.append(f"[{vl[0]}] {name} — allergen warning read from the label image: \"{vl[1]}\"")
                        self._fstruct[pid] = {"kind": "warning", "text": vl[1], "cite": vl[0], "name": name}
                    elif ol:
                        facts.append(f"[{ol[0]}] {name} — label text about allergens (OCR, may contain errors): "
                                     f"\"{ol[1][:200]}\"")
                    elif pid not in self._blind:
                        facts.append(f"[{cite}] {name} — no allergen warning recorded for this product")
                continue
            if first:
                src_cite, from_vlm = cite, False
                if not ing:  # metadata trống/bị ẩn: danh sách thành phần đọc từ ảnh (VLM trước, rồi OCR)
                    vl, ol = self._label_lines(pev, r"\[vlm\] thanh phan", r"thanh phan|ingredient")
                    if vl:
                        src_cite, ing, from_vlm = vl[0], vl[1], True
                    elif ol:
                        src_cite, ing = ol[0], re.split(r":\s*", ol[1], maxsplit=1)[-1]
                if ing:
                    item = re.split(r"[,;]\s*(?![^()]*\))", ing)[0].strip().rstrip(".")
                    facts.append(f"[{src_cite}] {name} — first listed ingredient: {item}"
                                 + (" (read from the label image)" if src_cite != cite or from_vlm else ""))
                    if src_cite == cite or from_vlm:  # chỉ dựng câu trả lời mẫu từ metadata hoặc VLM, không từ OCR
                        self._fstruct[pid] = {"kind": "first", "item": item, "cite": src_cite, "name": name}
                continue
            ocr = " ".join(e["ocr"] for e in pev if e["ocr"])
            src = list(dict.fromkeys(find_sources(al, ing) + find_sources(al, ocr)))
            tags = [t for t in r0.allergens if t == off_tag(al) or al in _fold(str(t))]
            traces = [t for t in r0.warnings if t == off_tag(al) or find_sources(al, str(t))]
            if src or tags:
                why = []
                if src:
                    why.append("ingredients include " + ", ".join(f"'{w}'" for w in src[:3]))
                if tags:
                    why.append("allergen label: " + ", ".join(map(str, tags[:2])))
                verdict = f"CONTAINS {al} ({'; '.join(why)})"
            elif traces:
                verdict = f"may contain traces of {al} (warning: {', '.join(map(str, traces[:2]))})"
            elif ing:
                verdict = f"no {al} source found in the listed ingredients"
            else:
                verdict = f"ingredient list not available — cannot tell about {al}"
            facts.append(f"[{cite}] {name} — {verdict}")
            self._fstruct[pid] = {"kind": "allergen", "al": al, "name": name, "cite": cite, "words": src[:3],
                                  "contains": True if (src or tags) else "traces" if traces else False if ing else None}
        return facts

    @staticmethod
    def _label_lines(pev: list[dict], vlm_pat: str, ocr_pat: str) -> tuple:
        """Tìm dòng trên ảnh: (img_id, nội dung sau dấu ':') của dòng [VLM] khớp vlm_pat, và (img_id, dòng) của dòng
        OCR khớp ocr_pat. Trả (vlm | None, ocr | None)."""
        vl = ol = None
        for e in pev:
            for ln in (e.get("ocr") or "").split(" / "):
                f = _fold(ln)
                if vl is None and re.search(vlm_pat, f):
                    vl = (e["img_id"], ln.split(":", 1)[-1].strip())
                elif ol is None and not f.startswith("[vlm]") and re.search(ocr_pat, f):
                    ol = (e["img_id"], ln.strip())
        return vl, ol

    AL_VI = {"gluten": "gluten", "milk": "sữa", "soybeans": "đậu nành", "peanuts": "đậu phộng", "nuts": "các loại hạt",
             "eggs": "trứng", "fish": "cá", "crustaceans": "giáp xác (tôm, cua)", "sesame": "mè (vừng)"}

    NUT_VI = {"energy": "năng lượng", "sugars": "đường", "fat": "chất béo", "saturated_fat": "chất béo bão hòa",
              "carbohydrates": "carbohydrate", "proteins": "chất đạm", "sodium": "natri", "salt": "muối",
              "fiber": "chất xơ"}

    def fact_answer(self, q: str, lang: str, answer: str, pid: str, allow_num: bool = False) -> tuple[str, str] | None:
        """Câu trả lời dựng từ kết luận key fact khi câu của LLM trái với nó. Trả (câu, ảnh trích dẫn) hoặc None."""
        from rapidfuzz import fuzz
        st = getattr(self, "_fstruct", {}).get(pid)
        if not st:
            return None
        vi, fa, fq = lang == "vi", _fold(answer), _fold(q)
        name, cite = st["name"], st["cite"]
        if st["kind"] == "nutrient":
            if not allow_num:
                return None
            nums = [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", re.sub(r"IMG-\d{4}", " ", answer))]
            if any(abs(x - st["num"]) <= max(0.01 * abs(st["num"]), 0.005) for x in nums):
                return None  # LLM đã nêu đúng giá trị
            return ((f"Theo nhãn, {name} có {self.NUT_VI.get(st['key'], st['key'])}: {st['text']} [{cite}]." if vi
                     else f"According to the label, {name} has {st['key']}: {st['text']} [{cite}]."), cite)
        if st["kind"] == "pack":
            from src.offline.vlm_extract import PACK_VI, PACK_MAP
            a2 = re.sub(r"đóng gói|packaged|packaging", " ", answer.lower())  # "đóng gói" là động từ, không phải "gói"
            said = {PACK_MAP[w] for w in re.findall(r"\w+", a2) if w in PACK_MAP}
            said |= {w for w in ("can", "bottle", "box", "bag", "jar", "cup", "tray") if re.search(rf"\b{w}\b", fa)}
            if said == {st["lab"]}:
                return None
            return ((f"{name} được đóng gói dạng {PACK_VI[st['lab']]} [{cite}]." if vi
                     else f"{name} comes in a {st['lab']} [{cite}]."), cite)
        if st["kind"] == "warning":
            if fuzz.partial_ratio(_fold(st["text"]), fa) >= 85:
                return None
            return ((f'Nhãn của {name} ghi cảnh báo: "{st["text"]}" [{cite}].' if vi
                     else f'The label of {name} says: "{st["text"]}" [{cite}].'), cite)
        if st["kind"] == "first":
            if _fold(st["item"]) in fa:
                return None
            return ((f"Thành phần đầu tiên của {name} là {st['item']} [{cite}]." if vi
                     else f"The first listed ingredient of {name} is {st['item']} [{cite}]."), cite)
        c = st["contains"]
        if c is None:
            return None
        al = st["al"]
        alv = self.AL_VI.get(al, al) if vi else al
        from src.pipeline.allergens import words_vi
        words = words_vi(st["words"]) if vi else ", ".join(f"'{w}'" for w in st["words"])
        # câu hỏi khẳng định là KHÔNG chứa ("không chứa gluten phải không?", "is it gluten-free, right?")
        premise_neg = bool(re.search(r"phai khong|dung khong|right\??\s*$|correct\??\s*$|\bisn.?t it\b", fq)) and \
            bool(re.search(r"khong (chua|co)|free|does ?n.?o?t contain|without", fq))
        if c is True:
            why = (f": thành phần có {words}" if words else " (theo nhãn dị ứng)") if vi else \
                  (f": the ingredients include {words}" if words else " (per the allergen label)")
            if vi:
                text = f"{'Không' if premise_neg else 'Có'}. {name} có chứa {alv}{why} [{cite}]."
            else:
                text = f"{'No' if premise_neg else 'Yes'}. {name} contains {alv}{why} [{cite}]."
        elif c == "traces":
            text = (f"{'Không hẳn. ' if premise_neg else ''}{name} không liệt kê {alv} trong thành phần nhưng nhãn cảnh báo "
                    f"có thể chứa vết {alv} [{cite}]." if vi else
                    f"{'Not exactly. ' if premise_neg else ''}{name} does not list {alv} as an ingredient, but the label "
                    f"warns it may contain traces of {alv} [{cite}].")
        else:
            text = (f"{'Đúng' if premise_neg else 'Không'}. Không thấy {alv} trong danh sách thành phần của {name} "
                    f"[{cite}]." if vi else
                    f"{'Right' if premise_neg else 'No'}. No {alv} source is listed in the ingredients of {name} "
                    f"[{cite}].")
        return text, cite

    def keep_percent(self, answer: str, pid: str) -> str:
        """Nhãn in kèm phần trăm ("3,5g (7%)") mà câu trả lời nêu đúng số nhưng bỏ phần trăm (dev D019) -> chèn
        "(7%)" ngay sau con số, đúng như nhãn in. Chỉ với key fact dinh dưỡng của SP top-1."""
        st = getattr(self, "_fstruct", {}).get(pid)
        if not st or st["kind"] != "nutrient":
            return answer
        pct = re.search(r"\(\s*\d+(?:[.,]\d+)?\s*%\s*\)", st["text"])
        if not pct or pct.group(0).replace(" ", "") in answer.replace(" ", ""):
            return answer
        # số trong câu trả lời bằng giá trị trên nhãn (chấp nhận 3,5 / 3.5), kèm đơn vị nếu có
        for m in re.finditer(r"(\d+(?:[.,]\d+)?)(\s*(?:mg|g|gram|kcal|kj|ml)\b)?", answer, flags=re.I):
            if answer[max(0, m.start() - 4):m.start()] == "IMG-":
                continue
            if abs(float(m.group(1).replace(",", ".")) - st["num"]) <= max(0.01 * abs(st["num"]), 0.005):
                return answer[:m.end()] + f" {pct.group(0)}" + answer[m.end():]
        return answer

    def maker_answer(self, q: str, lang: str, answer: str, ev: list[dict]) -> tuple[str, str] | None:
        """Câu hỏi nhà sản xuất -> câu ngắn dựng từ metadata của SP top-1, chỉ tên công ty, bỏ địa chỉ (LLM 1,5B chép
        sai "ORION VINA" thành "Orion Vinatrade", hoặc chép cả địa chỉ dài). Trả (câu, ảnh trích dẫn) hoặc None."""
        if not re.search(r"\b(ai san xuat|nha san xuat|cong ty nao|hang nao san xuat|who (makes|manufactures|produces)"
                         r"|manufacturer|producer)\b", _fold(q)):
            return None
        pid = ev[0]["product_id"]
        full = _s(self.product_rows(pid).iloc[0].manufacturer)
        maker = short_maker(full)
        if not maker:
            return None
        cite = ev[0]["img_id"]
        name = self.product_label(pid)
        # đã bỏ địa chỉ (thường dài, OCR đảo thứ tự) -> chỉ người dùng xem địa chỉ trên ảnh nhãn
        addr = len(re.sub(r"\s+", " ", full).strip(" .")) > len(maker.rstrip("…")) + 3
        if lang == "vi":
            text = f"Theo nhãn, {name} do {maker} sản xuất" + ("; địa chỉ xem trên ảnh nhãn" if addr else "")
        else:
            text = (f"According to the label, {name} is manufactured by {maker}"
                    + ("; the address is printed on the label image" if addr else ""))
        return f"{text} [{cite}].", cite

    def pid_by_name(self, name: str) -> str | None:
        """SP có nhãn hiển thị (product_label) hoặc tên đúng bằng `name` — dùng cho ngữ cảnh hội thoại."""
        if not name:
            return None
        cache = getattr(self, "_name2pid", None)
        if cache is None:
            cache = {}
            for pid in dict.fromkeys(self.meta.product_id):
                r0 = self.product_rows(pid).iloc[0]
                for k in (self.product_label(pid), _s(r0.product_name)):
                    if k:
                        cache.setdefault(_fold(k).strip(), str(pid))
            self._name2pid = cache
        return cache.get(_fold(name).strip())

    def vlm_json(self) -> dict:
        """img_id -> JSON VLM đã đọc (cache/vlm/*.parquet), nạp lười."""
        if getattr(self, "_vlm_json", None) is None:
            from src.offline.vlm_extract import OUT as VD, parse_json
            fs = sorted(VD.glob("*.parquet"))
            v = pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates("img_id", keep="last") if fs else None
            self._vlm_json = {r.img_id: parse_json(r.raw) for r in v.itertuples()} if v is not None else {}
        return self._vlm_json

    def vlm_pack(self) -> dict:
        """img_id (ảnh mặt trước) -> loại bao bì VLM đọc (cache/vlm_pack/pack.parquet), nạp lười."""
        if getattr(self, "_vlm_pack", None) is None:
            from src.offline.vlm_extract import PACK_OUT, pack_label
            f = PACK_OUT / "pack.parquet"
            self._vlm_pack = ({r.img_id: pack_label(r.raw) for r in pd.read_parquet(f).itertuples()}
                              if f.exists() else {})
        return self._vlm_pack

    def _name_tokens(self) -> tuple[dict[str, set[str]], dict[str, int]]:
        """product_id -> tập từ (bỏ dấu, >= 2 ký tự) của TÊN SP (không kèm hãng); và số SP có mỗi từ trong tên."""
        if getattr(self, "_ntok", None) is None:
            ntok: dict[str, set[str]] = {}
            for pid in dict.fromkeys(self.meta.product_id):
                name = _s(self.product_rows(pid).iloc[0].product_name)
                ntok[str(pid)] = {t for t in re.findall(r"\w+", _fold(name)) if len(t) > 1}
            df: dict[str, int] = {}
            for toks in ntok.values():
                for t in toks:
                    df[t] = df.get(t, 0) + 1
            self._ntok, self._ndf = ntok, df
        return self._ntok, self._ndf

    def names_in_query(self, q: str, limit: int = 3) -> list[str]:
        """SP mà TOÀN BỘ tên riêng (không kèm hãng) nằm trong câu hỏi và tên có ít nhất một từ hiếm (<= 3 SP).
        Tên ngắn kèm hãng ("Cosy (KINH DO)") bị khớp mờ chấm thấp khi câu hỏi không nêu hãng (web W078)."""
        ntok, df = self._name_tokens()
        qt = {t for t in re.findall(r"\w+", _fold(q)) if len(t) > 1}
        hits = [(min(df[t] for t in toks), pid) for pid, toks in ntok.items()
                if toks and toks <= qt and min(df[t] for t in toks) <= 3]
        return [pid for _, pid in sorted(hits)[:limit]]

    def name_unique(self, q: str, pid: str) -> bool:
        """Câu hỏi nêu tên ngắn hơn tên trong kho ("Bánh trứng Tipo" so với "Bánh trứng caramel & sữa chua chanh
        leo Tipo", web W033): mọi từ mang tên trong câu hỏi đều có trong tên SP, có ít nhất 2 từ khớp, và chỉ đúng
        một SP trong kho có đủ các từ khớp đó. Biến thể không có trong kho ("Oreo trà xanh") còn từ thừa -> False."""
        from src.pipeline import guard as G
        ntok, _ = self._name_tokens()
        toks = ntok.get(str(pid), set())
        if not toks:
            return False
        qt = {t for t in re.findall(r"\w+", _fold(q)) if len(t) > 1}
        if any(t not in toks for t in G.content_tokens(q)):
            return False
        matched = qt & toks
        if len(matched) < 2:
            return False
        return sum(matched <= other for other in ntok.values()) == 1

    def ambiguous_products(self, q: str, pids: list[str], limit: int = 4) -> list[str]:
        """SP (trong các ứng viên) có tên chứa MỌI từ mang tên của câu hỏi ("Oreo", "Vinamilk"); trả về khi có từ
        2 tên khác nhau trở lên — câu hỏi chưa đủ để chọn một SP. Tên trùng nhau (nhiều mã "Coca-Cola") tính là một."""
        from src.pipeline import guard as G
        key = set(G.content_tokens(q))
        if not key:
            return []
        ntok, _ = self._name_tokens()
        hits, seen = [], set()
        for pid in pids:
            toks = ntok.get(pid, set())
            if not key <= toks:
                continue
            k = " ".join(sorted(toks))
            if k not in seen:
                seen.add(k)
                hits.append(pid)
        return hits[:limit] if len(hits) >= 2 else []

    def name_coverage(self, q: str, pid: str) -> float:
        """Tỉ lệ từ trong tên SP (bỏ dấu, >= 2 ký tự) xuất hiện trong câu hỏi, so mờ >= 85 cho lỗi gõ."""
        from rapidfuzz import fuzz
        name = _s(self.product_rows(pid).iloc[0].product_name) or self.product_label(pid)
        nt = [t for t in re.findall(r"\w+", _fold(name)) if len(t) > 1]
        qt = [t for t in re.findall(r"\w+", _fold(q)) if len(t) > 1]
        if not nt:
            return 1.0
        return sum(max((fuzz.ratio(a, b) for b in qt), default=0) >= 85 for a in nt) / len(nt)

    def meta_covers(self, pid: str, q: str, qtype: str) -> bool:
        """Metadata của SP đã có trường mà câu hỏi cần (-> OCR nhiễu chỉ làm rối LLM, không đưa vào prompt).
        OCR vẫn được dùng cho kiểm tra mâu thuẫn, key facts và hậu kiểm."""
        r0 = self.product_rows(pid).iloc[0]
        if qtype == "nutrition":
            nut = asked_nutrient(q)
            return bool(nut and nut[2] and pd.notna(r0[nut[2]]))
        if qtype == "ingredients":
            return bool(_s(r0.ingredients_text))
        if qtype == "general":
            return bool(_s(r0.quantity) or _s(r0.manufacturer))
        return False

    def build_prompt(self, q: str, lang: str, ev: list[dict], cfg: Config, facts: list[str] | None = None) -> str:
        blocks, used = [], 0
        qtype = classify(q)
        hide = ({pid for pid in dict.fromkeys(e["product_id"] for e in ev) if self.meta_covers(pid, q, qtype)}
                if cfg.ocr_mode == "fallback" else set())
        for e in ev:
            keys = ("image_type", "caption", "vqa", "metadata") if e["product_id"] in hide else \
                ("image_type", "caption", "vqa", "ocr", "metadata")
            body = "; ".join(f"{k}: {e[k]}" for k in keys if e[k])
            name = self.product_label(e["product_id"])
            b = f"[{e['img_id']}] product: {name}; {body}"
            if used + len(b) > cfg.max_ctx_chars:
                b = b[:max(0, cfg.max_ctx_chars - used)]
            if not b:
                break
            blocks.append(b)
            used += len(b)
        ctx = "\n".join(blocks)
        if facts:
            ctx = ("Key facts (extracted by the system for this question — trust these first):\n" + "\n".join(facts)
                   + "\n\nOther evidence:\n" + ctx)
        lang_name = "Vietnamese" if lang == "vi" else "English"
        if cfg.strict_prompt:
            return (f"You read food labels. Answer the question using ONLY the evidence below. "
                    f"After each fact, cite the image ID in square brackets, e.g. [{ev[0]['img_id'] if ev else 'IMG-0001'}]. "
                    f"Copy numbers and units exactly as written in the evidence. "
                    f"If the evidence does not contain the answer, reply exactly: "
                    f"\"{ABSTAIN_VI if lang == 'vi' else ABSTAIN_EN}\"\n"
                    f"Answer in {lang_name}, in one or two short sentences.\n\n"
                    f"Evidence:\n{ctx}\n\nQuestion: {q}\nAnswer:")
        return (f"Use the information below to answer the question in {lang_name}.\n\n"
                f"Information:\n{ctx}\n\nQuestion: {q}\nAnswer:")

    def answer_b1(self, q: str, qtype: str, pid: str) -> tuple[str, list[str]]:
        rows = self.product_rows(pid)
        r0 = rows.iloc[0]
        nut = asked_nutrient(q)
        if qtype == "nutrition" and nut and nut[2] and pd.notna(r0[nut[2]]):
            text = f"{nut[0]}: {r0[nut[2]]:g} per 100 g/ml"
        else:
            text = self.metadata_text(r0, qtype)[:300] or _s(r0.product_name)
        return text, [r0.img_id]

    # --- hàm chính ---
    def answer(self, question: str, cfg: Config | None = None, context: str | None = None) -> Result:
        """context: tên sản phẩm của lượt hỏi trước (app hội thoại) — dùng khi câu hỏi nối tiếp không nêu sản phẩm."""
        cfg = cfg or preset("B5")
        self._blind = frozenset(cfg.blind_pids)
        self._route = None
        if cfg.guard and cfg.abstain and cfg.use_retrieval:
            from src.pipeline import guard as G
            r = G.route(question, context)
            if not G.INTENTS[r.intent]:  # từ chối ngay với câu phản hồi riêng cho từng loại
                return Result(r.q, G.message(r.intent, r.lang), [], True, f"[{r.intent}] {r.reason}", r.lang,
                              "out_of_scope", trace=[{"step": "guard", "ms": 0.0, "intent": r.intent}],
                              intent=r.intent)
            if r.intent == "multi":
                return self._answer_multi(r, cfg, context)
            self._route = r
            question = r.q
        trace: list[dict] = []
        t0 = time.time()
        self.llm_fallback = None  # lý do Gemini không dùng được ở lượt này (đã chuyển sang Qwen)
        q = question.strip()
        if not q or len(q) > 500:
            return Result(q, ABSTAIN_VI, [], True, "câu hỏi rỗng hoặc quá dài (>500 ký tự)", "vi", "invalid",
                          trace=[{"step": "validate", "ms": 0}])
        try:
            return self._answer(q, cfg, trace, t0)
        except Exception as ex:  # lỗi bất kỳ -> từ chối có lý do, không sập app
            trace.append({"step": "error", "ms": round((time.time() - t0) * 1000, 1), "error": repr(ex)[:300]})
            lang = detect_lang(q)
            return Result(q, ABSTAIN_VI if lang == "vi" else ABSTAIN_EN, [], True, f"lỗi pipeline: {ex!r}"[:200],
                          lang, "error", trace=trace)

    def _answer(self, q: str, cfg: Config, trace: list, t0: float) -> Result:
        route = self._route
        with Timer(trace, "preprocess") as info:
            lang = route.lang if route else detect_lang(q)  # guard nhận ra cả tiếng Việt không dấu
            qtype = classify(q)
            if route and route.intent == "health_fact" and qtype == "out_of_scope":
                qtype = classify(re.sub(r"(?i)ti[ểe]u đường|tieu duong|gi[ảa]m c[âa]n|giam can|diabetes|diet", " ", q))
            info.update(lang=lang, qtype=qtype)
            if route:
                info["intent"] = route.intent
        abstain_text = ABSTAIN_VI if lang == "vi" else ABSTAIN_EN
        res = Result(q, "", [], False, None, lang, qtype, trace=trace, intent=route.intent if route else "label")

        def finish(r: Result) -> Result:
            if route and route.note and not r.abstained:  # câu sức khỏe kèm số liệu: thêm lưu ý y tế
                r.answer = f"{r.answer}\n{route.note}"
            trace.append({"step": "total", "ms": round((time.time() - t0) * 1000, 1)})
            return r

        if cfg.use_retrieval and cfg.abstain and qtype == "out_of_scope":
            res.answer, res.abstained, res.reason = abstain_text, True, "ngoài phạm vi (giá, nơi bán, tư vấn sức khỏe)"
            return finish(res)

        q_en = q
        if lang == "vi" and cfg.translate and cfg.use_retrieval:
            with Timer(trace, "translate") as info:
                q_en = self.translate(q)
                if cfg.app_fixes:  # opus-mt hay dịch bừa tên SP ("Hảo Hảo" -> "good noodles"): giữ lại tên gốc
                    from src.pipeline import guard as G
                    names = [t for t in G.content_tokens(q) if t not in _fold(q_en)]
                    if names:
                        q_en = f"{q_en} ({' '.join(names)})"
                info["q_en"] = q_en

        # B0: không retrieval
        if not cfg.use_retrieval:
            prompt = (f"Answer the question about a food product in {'Vietnamese' if lang == 'vi' else 'English'}"
                      f", in one short sentence.\nQuestion: {q}\nAnswer:")
            with Timer(trace, "llm") as info:
                res.raw_answer = res.answer = self.generate(cfg.llm, prompt)
                info["llm"] = cfg.llm
            res.prompt = prompt
            return finish(res)

        # 2–3: retrieval + rerank, hoặc Oracle
        if cfg.oracle_ids:
            pids = list(dict.fromkeys(self.meta.loc[list(cfg.oracle_ids)].product_id))
            prod = pd.DataFrame({"product_id": pids, "final": 1.0, "conf": 1.0})
        else:
            prod = self.retrieve(q, q_en, cfg, trace)
            res.products_pre = prod.product_id.head(20).tolist()
            prod = self.rerank(q, q_en, prod, cfg, trace)
            ctx_pid = self.pid_by_name(route.context) if route and route.context else None
            if ctx_pid:  # câu nối tiếp: đã biết SP từ lượt trước -> đưa lên đầu
                rest = prod[prod.product_id.astype(str) != ctx_pid]
                prod = pd.concat([pd.DataFrame({"product_id": [ctx_pid], "final": [1.0], "conf": [1.0]}), rest],
                                 ignore_index=True)
                if cfg.ctx_only:
                    prod = prod.head(1)
                trace.append({"step": "context_product", "ms": 0.0, "product_id": ctx_pid})
        def set_products(prod: pd.DataFrame) -> pd.DataFrame:
            res.products = [{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                             for k, v in r.items()} for r in prod.head(10).to_dict("records")]
            for p in res.products:
                r0 = self.product_rows(p["product_id"]).iloc[0]
                p["product_name"], p["source"] = _s(r0.product_name), r0.source
            return prod.head(cfg.top_k)

        top = set_products(prod)

        if cfg.retrieval_only:
            res.answer, res.citations = self.answer_b1(q, qtype, top.product_id.iloc[0])
            return finish(res)

        conf = float(top.conf.iloc[0]) if "conf" in top and pd.notna(top.conf.iloc[0]) else None
        if cfg.abstain and conf is not None and conf < cfg.abstain_threshold:
            res.answer, res.abstained = abstain_text, True
            res.reason = f"điểm top-1 thấp ({conf:.2f} < {cfg.abstain_threshold})"
            if route and len(top):  # lạc đề / thiếu tên SP vẫn được báo đúng loại
                from src.pipeline import guard as G
                intent = G.post_route(route, self.name_coverage(q, str(top.product_id.iloc[0])), cfg.name_abstain)
                if intent:
                    res.intent, res.answer = intent, G.message(intent, lang, near=res.products[0]["product_name"])
                    res.reason = f"[{intent}] " + res.reason
            return finish(res)

        if (cfg.abstain and cfg.name_abstain > 0 and not cfg.oracle_ids and len(top)
                and not (route and route.context and self.pid_by_name(route.context))):
            cov = self.name_coverage(q, str(top.product_id.iloc[0]))
            trace.append({"step": "name_coverage", "ms": 0.0, "coverage": round(cov, 2)})
            if cfg.app_fixes and cov < 1.0:  # SP khác trong top-3 có ĐỦ mọi từ của tên trong câu hỏi -> chọn SP đó
                c3 = [str(x) for x in prod.product_id.head(3)]
                full = [i for i, x in enumerate(c3) if i > 0 and self.name_coverage(q, x) >= 1.0]
                if full:
                    b = full[0]
                    order = [c3[b]] + [x for x in prod.product_id.astype(str) if x != c3[b]]
                    prod = prod.set_index(prod.product_id.astype(str)).loc[order].reset_index(drop=True)
                    top = set_products(prod)
                    trace.append({"step": "name_full_match", "ms": 0.0, "from_rank": b + 1})
                    cov = 1.0
            if cov < cfg.name_abstain and cfg.name_rescue:
                c3 = [str(x) for x in prod.product_id.head(3)]
                covs = [self.name_coverage(q, x) for x in c3]
                b = int(np.argmax(covs))
                if b > 0 and covs[b] >= 0.8:  # đưa SP khớp tên lên đầu, giữ thứ tự còn lại
                    order = [c3[b]] + [x for x in prod.product_id.astype(str) if x != c3[b]]
                    prod = prod.set_index(prod.product_id.astype(str)).loc[order].reset_index(drop=True)
                    top = set_products(prod)
                    trace.append({"step": "name_rescue", "ms": 0.0, "from_rank": b + 1, "coverage": round(covs[b], 2)})
                    cov = covs[b]
            if cov < cfg.name_abstain and self.name_unique(q, str(top.product_id.iloc[0])):
                trace.append({"step": "name_unique", "ms": 0.0, "coverage": round(cov, 2)})
                cov = cfg.name_abstain
            if cfg.app_fixes and cov < 1.0 and route:
                many = self.ambiguous_products(q, [str(x) for x in prod.product_id.head(10)], limit=10)
                full = [x for x in many if self.name_coverage(q, x) >= 1.0]
                if len(full) == 1:  # câu nêu ĐỦ tên đúng một SP ("Coca-Cola Zero (Coca Cola)", dev D009) -> chọn SP đó
                    order = full + [x for x in prod.product_id.astype(str) if x != full[0]]
                    prod = prod.set_index(prod.product_id.astype(str)).loc[order].reset_index(drop=True)
                    top = set_products(prod)
                    trace.append({"step": "name_full_match", "ms": 0.0, "from": "ambiguous"})
                    many, cov = [], 1.0
                if many:  # câu chỉ nêu hãng / dòng SP mà kho có nhiều SP khớp -> hỏi lại, không đoán
                    many = many[:4]
                    from src.pipeline import guard as G
                    res.answer, res.abstained, res.intent = G.message(
                        "ambiguous", lang, names=[self.product_label(x) for x in many]), True, "ambiguous"
                    res.reason = f"[ambiguous] {len(many)} sản phẩm khớp tên trong câu hỏi"
                    trace.append({"step": "ambiguous", "ms": 0.0, "products": many})
                    return finish(res)
            if cov < cfg.name_abstain:
                res.answer, res.abstained = abstain_text, True
                res.reason = (f"tên sản phẩm không khớp (độ phủ tên {cov:.2f} < {cfg.name_abstain}): "
                              f"có thể sản phẩm không có trong kho")
                if route:  # phân biệt lạc đề / thiếu tên SP (hỏi lại) / SP không có trong kho
                    from src.pipeline import guard as G
                    intent = G.post_route(route, cov, cfg.name_abstain) or "not_in_kb"
                    res.intent = intent
                    res.answer = G.message(intent, lang, near=res.products[0]["product_name"] if res.products else None)
                    res.reason = f"[{intent}] " + res.reason
                return finish(res)

        # 4–6: bằng chứng
        scores = dict(zip(top.product_id, top.final))
        res.evidence = self.build_evidence(q, q_en, qtype, list(top.product_id), scores, cfg, trace,
                                           only_ids=cfg.oracle_ids)
        # 7: mâu thuẫn
        if cfg.check_conflict:
            with Timer(trace, "conflict_check") as info:
                res.conflicts = self.conflicts(q, qtype, res.evidence, use_vlm=cfg.vlm_conflict)
                info["n"] = len(res.conflicts)
        # 8: sinh
        facts = []
        if cfg.key_facts:
            with Timer(trace, "key_facts") as info:
                fev = res.evidence
                if cfg.facts_top1 and fev:
                    fev = [e for e in fev if e["product_id"] == fev[0]["product_id"]]
                facts = self.key_facts(q, qtype, fev, pack=cfg.vlm_pack)
                info["facts"] = facts
        res.prompt = self.build_prompt(q, lang, res.evidence, cfg, facts)
        with Timer(trace, "llm") as info:
            res.raw_answer = self.generate(cfg.llm, res.prompt)
            info["llm"] = cfg.llm
            if getattr(self, "llm_fallback", None):
                info["llm_fallback"] = self.llm_fallback
            # LLM 1,5B đôi khi trả lời tiếng Anh cho câu tiếng Việt (~10% ở lần chạy 1, đúng ít hơn hẳn)
            if cfg.lang_guard and lang == "vi" and (_has_english(res.raw_answer, q) if cfg.app_fixes
                                                    else _looks_english(res.raw_answer, q)):
                if cfg.app_fixes:  # chỉ đổi đuôi "Answer:" chưa đủ với Qwen 1,5B: viết cả câu hỏi + chỉ dẫn tiếng Việt
                    ex_id = res.evidence[0]["img_id"] if res.evidence else "IMG-0001"  # ví dụ thật, không "IMG-xxxx"
                    res.prompt = re.sub(r"\nQuestion: (.*)\nAnswer:$",
                                        lambda m: f"\nCâu hỏi: {m.group(1)}\nHãy trả lời bằng tiếng Việt, một câu ngắn, "
                                                  f"giữ nguyên tên riêng và trích dẫn mã ảnh như [{ex_id}].\nTrả lời:",
                                        res.prompt)
                else:
                    res.prompt = re.sub(r"Answer:$", "Trả lời bằng tiếng Việt:", res.prompt)
                res.raw_answer = self.generate(cfg.llm, res.prompt)
                info["lang_retry"] = True
                # câu không dấu ("luong chat dam cua ... la bao nhieu"): sinh lại vẫn ra tiếng Anh -> câu dựng từ key
                # fact (nếu có), không thì nhờ LLM dịch chính câu trả lời sang tiếng Việt
                if cfg.app_fixes and _has_english(res.raw_answer, q):
                    fx = (self.fact_answer(q, lang, "", res.evidence[0]["product_id"], allow_num=True)
                          if facts and res.evidence else None)
                    if fx:
                        res.raw_answer, info["lang_fix"] = fx[0], "fact"
                    else:
                        tr = self.generate(cfg.llm, TRANSLATE_VI.format(a=res.raw_answer)).strip().strip('"')
                        if tr and not _has_english(tr, q):
                            res.raw_answer, info["lang_fix"] = tr, "translate"
        ev_ids = [e["img_id"] for e in res.evidence]
        if cfg.app_fixes:  # LLM viết thiếu tiền tố: "[1855]" -> "[IMG-1855]" khi đúng là mã một ảnh bằng chứng
            res.raw_answer = re.sub(r"\[(\d{4})\]", lambda m: f"[IMG-{m.group(1)}]" if f"IMG-{m.group(1)}" in ev_ids
                                    else m.group(0), res.raw_answer)
        res.llm_citations = list(dict.fromkeys(re.findall(r"IMG-\d{4}", res.raw_answer)))
        # bỏ thẻ rác LLM tự sinh ("[TABLE-IMAGE-0615]", "[TABLE-1]") — không phải trích dẫn, làm hậu kiểm tưởng là số
        res.answer = re.sub(r"\[(?!IMG-\d{4}\])[^\]\n]{1,40}\]", " ", res.raw_answer)
        res.answer = re.sub(r"[ \t]+", " ", res.answer).strip()
        if cfg.app_fixes and not re.sub(r"\[?IMG-\d{4}\]?", "", res.answer).strip(" .,"):
            # LLM bọc cả câu trong ngoặc vuông ("[Có 0.02 gram muối…]", noisy ND024) -> bộ lọc thẻ rác xóa hết: bỏ ngoặc
            res.answer = re.sub(r"\[(?!IMG-\d{4}\])([^\]\n]*)\]", r"\1", res.raw_answer).strip()
        res.citations = res.llm_citations
        if (cfg.fact_answer or cfg.fact_num) and facts and res.evidence:
            fx = self.fact_answer(q, lang, res.answer, res.evidence[0]["product_id"], allow_num=cfg.fact_num)
            if fx and not cfg.fact_answer and not fx[0].startswith(("Theo nhãn,", "According to the label,")):
                fx = None  # chỉ bật fact_num: không thay câu dị ứng / cảnh báo / thành phần
            if fx:
                res.answer, res.citations = fx[0], [fx[1]]
                trace.append({"step": "fact_answer", "ms": 0.0, "replaced": True})
        if cfg.app_fixes and res.evidence and not res.abstained:
            res.answer = self.keep_percent(res.answer, res.evidence[0]["product_id"])
        if cfg.app_fixes and res.evidence:
            mx = self.maker_answer(q, lang, res.answer, res.evidence)
            if mx:
                res.answer, res.citations = mx[0], [mx[1]]
                trace.append({"step": "maker_answer", "ms": 0.0, "replaced": True})
        said_abstain = _fold(abstain_text)[:20] in _fold(res.raw_answer) or "not enough information" in res.raw_answer.lower()

        # 9: hậu kiểm + từ chối
        if cfg.postcheck and not said_abstain:
            with Timer(trace, "postcheck") as info:
                problems = self.postcheck(res, ev_ids)
                info["problems"] = problems
            if problems and cfg.abstain:
                res.answer, res.abstained, res.reason = abstain_text, True, "hậu kiểm thất bại: " + "; ".join(problems)
                res.citations = []
                return finish(res)
        if said_abstain:
            res.answer, res.abstained, res.reason, res.citations = abstain_text, True, "LLM không tìm thấy trong bằng chứng", []
        elif cfg.abstain and res.conflicts and not cfg.oracle_ids:
            res.answer, res.abstained = abstain_text, True
            res.reason = "mâu thuẫn chưa giải quyết: " + res.conflicts[0]
            res.citations = []
            if route:
                from src.pipeline import guard as G
                res.answer = G.message("conflict", lang, detail=res.conflicts[0].split(": ", 1)[-1][:120])
        return finish(res)

    @staticmethod
    def nutrient_text(evidence: list[dict], kws: list[str]) -> str:
        """Phần bằng chứng nói về một chất: dòng OCR có tên chất (+2 dòng sau, vì giá trị hay xuống dòng)
        và cặp key=value trong metadata có tên chất."""
        out = []
        for e in evidence:
            lines = e["ocr"].split(" / ") if e["ocr"] else []
            for i, ln in enumerate(lines):
                if has_kw(ln, kws):
                    out.append(" ".join(lines[i:i + 3]))
            for part in re.split(r";", e["metadata"]):
                key = part.split("=")[0]
                if "=" in part and has_kw(key.replace("_", " "), kws):
                    out.append(part)
        return " | ".join(out)

    def postcheck(self, res: Result, ev_ids: list[str]) -> list[str]:
        problems = []
        bad = [c for c in res.citations if c not in ev_ids]
        if bad:
            problems.append(f"trích dẫn ID không có trong bằng chứng: {bad}")
            res.citations = [c for c in res.citations if c in ev_ids]
        body = re.sub(r"\[?IMG-\d{4}\]?", " ", res.answer)
        # trích dẫn bổ sung: LLM không ghi ID thì gắn ảnh có chứa số/từ của câu trả lời
        ev_text = {e["img_id"]: " ".join([e["ocr"], e["metadata"], e["caption"], e["vqa"]]) for e in res.evidence}
        all_text = " ".join(ev_text.values())
        # bỏ số chỉ khẩu phần ("100 ml", "per 100 g") — không phải giá trị được hỏi
        qnums = {round(x.value, 4) for x in numbers_in_text(res.question)}  # LLM nhắc lại số trong câu hỏi
        nums = [r for r in numbers_in_text(body) if r.kind == "exact" and r.value != 100
                and round(r.value, 4) not in qnums]
        unsupported = [r.raw.strip() for r in nums if not find_value(r.value, all_text)]
        if unsupported:
            problems.append(f"số không có trong bằng chứng: {unsupported[:3]}")
        # câu dinh dưỡng: số phải nằm cạnh đúng tên chất được hỏi (bắt lỗi lấy số carbohydrate làm đường)
        nut = asked_nutrient(res.question) if res.qtype == "nutrition" else None
        if nut and nums and not unsupported:
            local = self.nutrient_text(res.evidence, nut[1])
            if local and not any(find_value(r.value, local) for r in nums):
                problems.append(f"số trong câu trả lời không nằm ở dòng '{nut[0]}' của bằng chứng")
        if not res.citations:
            support = []
            for i, t in ev_text.items():
                if nums and all(find_value(r.value, t) for r in nums):
                    support.append(i)
            if not support:
                words = {w for w in re.findall(r"\w{4,}", _fold(body))}
                best = max(ev_text, key=lambda i: len(words & set(re.findall(r"\w{4,}", _fold(ev_text[i])))),
                           default=None)
                support = [best] if best else []
            res.citations = support[:2]
            if not res.citations:
                problems.append("không có trích dẫn")
        return problems
