"""Dò chất gây dị ứng trong câu hỏi và trong danh sách thành phần (bước trích bằng chứng có mục tiêu).

LLM nhỏ không biết "wholewheat flour" / "bột mì" là nguồn gluten hay "whey" là sữa, nên pipeline đối chiếu
sẵn rồi đưa kết luận kèm căn cứ (từ nào trong thành phần, tag dị ứng của OFF, cảnh báo in trên nhãn).
So khớp trên chuỗi đã bỏ dấu, chữ thường, theo ranh giới từ.
"""
from __future__ import annotations

import re
import unicodedata

# khóa -> (từ khóa trong câu hỏi, từ chỉ nguồn trong thành phần, tag OFF)
ALLERGENS: dict[str, tuple[list[str], list[str], str]] = {
    "gluten": (["gluten"],
               ["wheat", "wholewheat", "lua mi", "bot mi", "barley", "lua mach", "rye", "oat", "oats", "yen mach",
                "spelt", "semolina", "durum", "malt", "mach nha", "ble", "weizen", "gerste", "hafer", "farine de ble",
                "frumento", "orzo", "trigo", "cebada", "tarwe", "gluten"], "en:gluten"),
    "milk": (["sua", "milk", "lactose", "dairy"],
             ["milk", "sua", "whey", "lactose", "butter", "cream", "cheese", "pho mai", "casein", "caseinate", "lait",
              "milch", "latte", "leche", "yogurt", "yoghurt", "melk", "kaas", "fromage", "creme", "sahne", "milk powder"],
             "en:milk"),
    "soybeans": (["dau nanh", "soy", "soya", "soja"], ["soy", "soya", "soja", "dau nanh", "tuong dau nanh"],
                 "en:soybeans"),
    "peanuts": (["dau phong", "peanut", "lac"], ["peanut", "peanuts", "dau phong", "arachide", "erdnuss", "cacahuete"],
                "en:peanuts"),
    "nuts": (["cac loai hat", "hat cay", "tree nut", "nuts"],
             ["almond", "hanh nhan", "hazelnut", "hat phi", "cashew", "hat dieu", "walnut", "oc cho", "pistachio",
              "de cuoi", "macadamia", "mac ca", "pecan", "noisette", "amande", "noix", "mandel", "haselnuss",
              "nocciola", "mandorla"], "en:nuts"),
    "eggs": (["trung", "egg", "eggs"], ["egg", "eggs", "trung", "oeuf", "oeufs", "ei", "eier", "uovo", "huevo"],
             "en:eggs"),
    "fish": (["fish", "ca"], ["fish", "anchovy", "anchovies", "ca com", "nuoc mam", "fish sauce", "ca ngu", "tuna",
                              "salmon", "ca hoi", "poisson", "fisch"], "en:fish"),
    "crustaceans": (["giap xac", "tom", "cua", "shrimp", "prawn", "crustacean", "crab"],
                    ["shrimp", "prawn", "tom", "crab", "cua", "crustacean", "lobster", "crevette", "garnele"],
                    "en:crustaceans"),
    "sesame": (["me", "vung", "sesame"], ["sesame", "vung", "me trang", "sesam"], "en:sesame-seeds"),
}


def fold(s: str) -> str:
    s = unicodedata.normalize("NFD", (s or "").lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def _has(text: str, words: list[str]) -> list[str]:
    return [w for w in words if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", text)]


SHORT = ("ca", "me", "lac", "tom", "cua")


def asked_allergen(q: str) -> str | None:
    """Chất dị ứng được hỏi = từ khóa xuất hiện CUỐI CÙNG trong câu ("có chứa X không?", "is X-free?"), vì tên
    sản phẩm đứng trước có thể chứa từ khóa khác ("Almond Milk có chứa các loại hạt không?" hỏi về hạt)."""
    f = fold(q)
    best: tuple[int, str] | None = None
    for key, (qw, _, _) in ALLERGENS.items():
        pos = [m.start() for w in qw if w not in SHORT
               for m in re.finditer(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", f)]
        # "cá", "mè", "tôm"... quá ngắn: chỉ nhận ngay sau động từ chứa/contain hoặc trong ngoặc liệt kê
        short = [w for w in qw if w in SHORT]
        if short:
            pos += [m.start(2) for m in re.finditer(r"(chua|contain|co|\(|,)\s*(" + "|".join(short) + r")(?![a-z])", f)]
        if pos and (best is None or max(pos) > best[0]):
            best = (max(pos), key)
    return best[1] if best else None


def find_sources(key: str, text: str) -> list[str]:
    """Các từ trong `text` (thành phần / OCR) là nguồn của chất `key`."""
    return _has(fold(text), ALLERGENS[key][1])


# tên hiển thị tiếng Việt (có dấu) của từ khóa đã khớp; từ cùng nghĩa gộp lại (vd "bot mi" + "wheat" -> "bột mì")
VI_WORD = {"bot mi": "bột mì", "lua mi": "bột mì", "wheat": "bột mì", "wholewheat": "bột mì nguyên cám",
           "barley": "lúa mạch", "lua mach": "lúa mạch", "oat": "yến mạch", "oats": "yến mạch", "yen mach": "yến mạch",
           "malt": "mạch nha", "mach nha": "mạch nha", "rye": "lúa mạch đen",
           "milk": "sữa", "sua": "sữa", "milk powder": "sữa bột", "whey": "whey (váng sữa)", "cream": "kem sữa",
           "butter": "bơ sữa", "cheese": "phô mai", "pho mai": "phô mai",
           "soy": "đậu nành", "soya": "đậu nành", "soja": "đậu nành", "dau nanh": "đậu nành",
           "tuong dau nanh": "tương đậu nành", "peanut": "đậu phộng", "peanuts": "đậu phộng",
           "dau phong": "đậu phộng", "egg": "trứng", "eggs": "trứng", "trung": "trứng",
           "fish": "cá", "nuoc mam": "nước mắm", "fish sauce": "nước mắm", "ca com": "cá cơm",
           "shrimp": "tôm", "prawn": "tôm", "tom": "tôm", "crab": "cua", "cua": "cua",
           "sesame": "mè (vừng)", "vung": "mè (vừng)", "me trang": "mè (vừng)",
           "almond": "hạnh nhân", "hanh nhan": "hạnh nhân", "cashew": "hạt điều", "hat dieu": "hạt điều",
           "walnut": "óc chó", "oc cho": "óc chó", "hazelnut": "hạt phỉ", "macadamia": "mắc ca", "mac ca": "mắc ca"}


def words_vi(words: list[str]) -> str:
    """Danh sách từ khóa khớp -> chuỗi tiếng Việt có dấu, bỏ trùng nghĩa: ['bot mi', 'wheat'] -> 'bột mì'."""
    return ", ".join(dict.fromkeys(VI_WORD.get(w, w) for w in words))


def off_tag(key: str) -> str:
    return ALLERGENS[key][2]
