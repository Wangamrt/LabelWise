from src.offline.ocr_postfix import _fix_number, fix_text


def test_numbers_and_units():
    assert _fix_number("1O0") == "100"
    assert _fix_number("Omg") == "0mg"
    assert fix_text("Natri 80 ng", words=False) == "Natri 80 mg"
    assert fix_text("Chất béo 5 9", words=False, g9=True) == "Chất béo 5 g"
    assert fix_text("Chất béo 5 9,5", words=False, g9=True) == "Chất béo 5 9,5"  # số thật không đổi


def test_context_diacritics_uppercase():
    out = fix_text("THÔNG TIN DINH DƯƠNG", edit1=True, context=True, min_len=3)
    assert out == "THÔNG TIN DINH DƯỠNG"


def test_short_words_untouched():
    assert fix_text("NƯỚC TĂNG LỰC CÓ GA", min_len=3).endswith("GA")


def test_vlm_salvage_truncated_json():
    from src.offline.vlm_extract import parse_json, to_lines
    raw = ('```json\n{"nutrition_basis": "100 g", "nutrients": [{"name": "Năng lượng", "value": "140", "unit": "kcal"}, '
           '{"name": "Đường", "value": "5", "unit": "g"}], "ingredients": ["sữa", "sữa", "sữa",')
    d = parse_json(raw)
    assert d["nutrition_basis"] == "100 g" and len(d["nutrients"]) == 2
    assert "[VLM] Đường: 5 g (per 100 g)" in to_lines(d)
    assert "sữa, đường" in to_lines({"ingredients": ["sữa", "sữa", "đường"]}).lower()
