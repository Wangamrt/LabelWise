"""Trích và so khớp số liệu trong văn bản OCR của nhãn thực phẩm.

Lỗi OCR hay gặp trên bảng dinh dưỡng (thấy khi đối chiếu OFF metadata với ảnh, 24/11/2026):
  - đơn vị "g" dính sát số bị đọc thành "9":   "12,6 g" -> "12,69",  "17 g" -> "17 9"
  - mất dấu thập phân:                          "23.6g"  -> "236g",   "0.1g" -> "01g"
  - chữ lẫn vào giữa chữ số:                    "1O0" -> "100",       "l5" -> "15"
Hàm `numbers_in_text` trả về các số đọc nguyên văn (exact) và các cách đọc sửa lỗi (repaired).
Bước hậu kiểm chỉ nên chấp nhận "repaired" khi có thêm bằng chứng khác (vd metadata).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_NUM = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)(\s*)([a-zA-Zµ%]*)")
_LETTER_IN_DIGITS = [
    (re.compile(r"(?<=\d)[oO](?=\d|\b)"), "0"),
    (re.compile(r"(?<=\d)[lI|](?=\d)"), "1"),
    (re.compile(r"(?<=\s)[oO](?=[.,]\d)"), "0"),
]
UNITS = {"g", "mg", "kg", "ml", "l", "kcal", "kj", "cal", "%", "mcg", "µg", "ug"}


@dataclass(frozen=True)
class Reading:
    value: float
    kind: str  # "exact" | "repaired"
    raw: str


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for pat, rep in _LETTER_IN_DIGITS:
        text = pat.sub(rep, text)
    return text


def _to_float(s: str) -> float | None:
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def numbers_in_text(text: str) -> list[Reading]:
    out: list[Reading] = []
    for m in _NUM.finditer(normalize(text)):
        num, space, unit = m.group(1), m.group(2), m.group(3).lower()
        v = _to_float(num)
        if v is None:
            continue
        out.append(Reading(v, "exact", m.group(0)))
        digits = num.replace(",", "").replace(".", "")
        has_unit = unit in UNITS
        # "12,69" / "179" có thể là "12,6 g" / "17 g" (g -> 9), khi sau đó không có đơn vị
        if not has_unit and len(digits) >= 2 and num.endswith("9"):
            w = _to_float(num[:-1].rstrip(".,"))
            if w is not None:
                out.append(Reading(w, "repaired", m.group(0)))
        # "236g" có thể là "23.6g", "01g" là "0.1g": chèn dấu thập phân trước chữ số cuối
        if "." not in num and "," not in num and len(num) >= 2 and (has_unit or num.startswith("0")):
            w = _to_float(num[:-1] + "." + num[-1])
            if w is not None:
                out.append(Reading(w, "repaired", m.group(0)))
    return out


def _decimals(raw: str) -> int:
    m = re.match(r"\d+[.,](\d+)", raw)
    return len(m.group(1)) if m else 0


def find_value(value: float, text: str, allow_repaired: bool = True) -> str | None:
    """'exact' / 'repaired' nếu `value` có trong văn bản, ngược lại None.

    So theo độ chính xác của số in trên nhãn: "12,6" khớp 12.6 và 12.63 (làm tròn),
    nhưng "12,69" không khớp 12.6 và "412" không khớp 414.
    """
    if value is None:
        return None
    best = None
    for r in numbers_in_text(text):
        if r.kind == "repaired" and not allow_repaired:
            continue
        dec = _decimals(f"{r.value:g}".replace("e", "")) if r.kind == "repaired" else _decimals(r.raw)
        if abs(r.value - value) <= 0.5 * 10 ** -dec + 1e-9:
            if r.kind == "exact":
                return "exact"
            best = "repaired"
    return best
