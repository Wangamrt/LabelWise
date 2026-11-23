"""Các lỗi OCR thật gặp khi đối chiếu OFF metadata với ảnh nhãn (24/11/2026)."""
import pytest

from src.pipeline.numbers import find_value

CASES = [
    (12.6, "Đuong tông số | 12,69 | 1279", "repaired"),  # "12,6 g" -> "12,69"
    (12.63, "Sugars 12,6 g", "exact"),                   # nhãn làm tròn 1 chữ số
    (17, "Protein | 17 9 |", "exact"),
    (23.6, "Carbohydrate 236g", "repaired"),             # mất dấu thập phân
    (0.1, "Fat | 01g |", "repaired"),
    (100, "per 1O0g", "exact"),                          # chữ O giữa chữ số
    (414, "412 kcal", None),                             # OCR đọc sai số: không được khớp
    (4.4, "Sugars 4.4 g", "exact"),
    (5, "Total Sugars 5g", "exact"),
    (1.8, "Salt 1.8g", "exact"),
    (1.8, "Salt 18g", "repaired"),
    (18, "Fat 1.8g", None),
]


@pytest.mark.parametrize("value,text,expected", CASES)
def test_find_value(value, text, expected):
    assert find_value(value, text) == expected


def test_repaired_can_be_disabled():
    assert find_value(23.6, "Carbohydrate 236g", allow_repaired=False) is None
