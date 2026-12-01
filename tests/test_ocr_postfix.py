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
