"""Đọc bảng dinh dưỡng theo hàng, dựng theo bảng thật của hộp bánh đậu xanh (IMG_0753-0756)."""
import json

from src.data.extract_self import numbers_by_row


def box(text, x, y, w=100, h=30):
    return {"box": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], "text": text, "conf": 0.9}


TABLE = json.dumps([
    # cột STT bên trái, tên chỉ tiêu, mức công bố, % sai số
    box("1", 0, 100, 20), box("Đạm (Prolein)", 50, 100), box("10", 400, 102, 40), box("25%", 500, 100, 40),
    box("2", 0, 150, 20), box("Béo", 50, 150), box("24", 400, 151, 40), box("25%", 500, 150, 40),
    box("3", 0, 200, 20), box("Carbohydrat", 50, 200), box("50", 400, 199, 40),
    box("Nãng Iuong", 50, 250), box("Kcal/100g", 250, 250), box("465", 400, 250, 40),
    # dòng thành phần nằm cùng hàng với một con số: không được coi là dòng "đường" của bảng
    box("Đường kính, dáu thực vật.", 700, 300, 250), box("2", 1000, 300, 20),
])


def test_reads_numbers_on_same_row():
    got = numbers_by_row(TABLE)
    assert got["protein_g"] == 10      # không lấy STT "1" bên trái, không lấy "25%"
    assert got["fat_g"] == 24
    assert got["carbohydrate_g"] == 50
    assert got["energy_kcal"] == 465   # bỏ qua ô đơn vị "Kcal/100g"


def test_ingredient_line_is_not_a_table_row():
    assert "sugars_g" not in numbers_by_row(TABLE)
