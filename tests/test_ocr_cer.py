from src.eval.ocr_cer import page_metrics, reading_order, strip_diacritics


def test_reading_order_groups_lines():
    items = [
        (100, 52, 180, 70, "B"),   # cùng dòng với A, lệch y một chút
        (10, 50, 90, 70, "A"),
        (10, 100, 90, 120, "C"),
    ]
    assert reading_order(items) == "A B\nC"


def test_strip_diacritics():
    assert strip_diacritics("Đường tổng số") == "Duong tong so"


def test_page_metrics_perfect_and_diacritics():
    m = page_metrics("Đường 4,4 g", "Đường 4,4 g")
    assert m["edits"] == 0 and m["match"] == m["gt_words"] == 4
    m = page_metrics("Đường 4,4 g", "Duong 4,4 g")
    assert m["match"] == 3 and m["match_nd"] == 4  # chỉ sai dấu


def test_page_metrics_order_independent_words():
    m = page_metrics("A B\nC", "C A B")
    assert m["match"] == 3 and m["edits"] > 0  # túi từ không phụ thuộc thứ tự, CER thì có
