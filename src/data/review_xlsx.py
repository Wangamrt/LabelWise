"""Duyệt products_self.csv bằng Excel.

    python -m src.data.review_xlsx export   # CSV -> data/raw/self/products_self_review.xlsx
    python -m src.data.review_xlsx import   # sửa xong trong Excel -> ghi ngược vào CSV

File Excel có ảnh mặt trước thu nhỏ, link mở ảnh nhãn, tô màu ô cần xem
(thiếu tên, tên do LLM đọc, số chưa khớp OCR), và dòng chuyển xanh khi
review_status = ok. Lệnh import chỉ cập nhật các cột sửa được, khớp theo product_id.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from src.data.filter_off import CATEGORY_MAP

# Excel hiện tên tiếng Việt (7 nhóm theo kế hoạch chụp); CSV vẫn lưu mã của filter_off để gộp với OFF.
CATEGORY_VI = {
    "noodle": "Mì, phở, cháo ăn liền",
    "condiment": "Gia vị, nước chấm, dầu ăn",
    "dairy": "Sữa, sữa chua, sữa hạt",
    "canned_cereal": "Đồ hộp, đông lạnh, ngũ cốc",
    "biscuit_candy": "Bánh quy, kẹo",
    "snack": "Snack",
    "beverage": "Đồ uống",
}
assert set(CATEGORY_VI) == set(CATEGORY_MAP)
VI_TO_CODE = {v.lower(): k for k, v in CATEGORY_VI.items()}


def cat_to_code(v: str) -> str:
    """Tên tiếng Việt (hoặc mã) -> mã; chữ lạ giữ nguyên để không mất dữ liệu."""
    v = v.strip()
    return VI_TO_CODE.get(v.lower(), v)

SELF = Path("data/raw/self")
CSV = SELF / "products_self.csv"
XLSX = SELF / "products_self_review.xlsx"
IMG_DIR = SELF / "images"

NUM_COLS = ["energy_kcal", "protein_g", "fat_g", "carbohydrate_g", "sugars_g", "sodium_mg"]
EDIT_COLS = ["product_name", "brand", "category", "net_weight", "origin",
             "ingredients_text", "allergen_warning", "nutrition_basis", *NUM_COLS,
             "unverified", "review_status", "review_notes"]
INFO_COLS = ["name_source", "meta_source"]

# (cột, tiêu đề hiển thị, độ rộng)
LAYOUT = [
    ("product_id", "Mã vạch", 16),
    ("_thumb", "Ảnh mặt trước", 17),
    ("review_status", "Duyệt (ok)", 10),
    ("product_name", "Tên sản phẩm", 30),
    ("brand", "Thương hiệu", 18),
    ("category", "Loại", 14),
    ("net_weight", "Khối lượng", 11),
    ("origin", "Xuất xứ", 22),
    ("nutrition_basis", "Tính trên", 9),
    ("energy_kcal", "Năng lượng (kcal)", 11),
    ("protein_g", "Đạm (g)", 9),
    ("fat_g", "Béo (g)", 9),
    ("carbohydrate_g", "Carb (g)", 9),
    ("sugars_g", "Đường (g)", 9),
    ("sodium_mg", "Natri (mg)", 10),
    ("unverified", "Số chưa khớp OCR", 22),
    ("ingredients_text", "Thành phần", 50),
    ("allergen_warning", "Dị ứng", 28),
    ("review_notes", "Ghi chú", 24),
    ("name_source", "Nguồn tên", 10),
    ("meta_source", "Nguồn số liệu", 12),
    ("_links", "Ảnh nhãn (bấm để mở)", 30),
]

FONT = "Arial"
HEADER_FILL = PatternFill("solid", fgColor="1F6F78")
SUBTLE_FILL = PatternFill("solid", fgColor="EEF4F5")
RED_FILL = PatternFill("solid", fgColor="F8CBAD")
ORANGE_FILL = PatternFill("solid", fgColor="FCE4D6")
YELLOW_FILL = PatternFill("solid", fgColor="FFF2CC")
GREEN_FILL = PatternFill("solid", fgColor="C6EFCE")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
ROW_HEIGHT = 96  # pt
THUMB_PX = 120


def _clean(v) -> str:
    return "" if pd.isna(v) else str(v)


def _thumb(path: Path) -> XLImage | None:
    try:
        im = PILImage.open(path)
        im = im.convert("RGB")
        im.thumbnail((THUMB_PX, THUMB_PX))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
        buf.seek(0)
        x = XLImage(buf)
        x.width, x.height = im.size
        return x
    except Exception:
        return None


def export() -> None:
    df = pd.read_csv(CSV, dtype=str, encoding="utf-8-sig")
    wb = Workbook()
    ws = wb.active
    ws.title = "Duyệt sản phẩm"
    col = {name: i + 1 for i, (name, _, _) in enumerate(LAYOUT)}

    for name, title, width in LAYOUT:
        c = ws.cell(row=1, column=col[name], value=title)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HEADER_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = BORDER
        ws.column_dimensions[get_column_letter(col[name])].width = width
    ws.row_dimensions[1].height = 34

    for r, (_, row) in enumerate(df.iterrows(), start=2):
        ws.row_dimensions[r].height = ROW_HEIGHT
        unverified = {u.strip() for u in _clean(row["unverified"]).split(",") if u.strip()}
        images = [i for i in _clean(row["images"]).split(";") if i]

        for name, _, _ in LAYOUT:
            c = ws.cell(row=r, column=col[name])
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(vertical="top", wrap_text=True)
            c.border = BORDER
            if name.startswith("_"):
                continue
            v = _clean(row[name])
            if name == "category":
                v = CATEGORY_VI.get(v, v)
            if name in NUM_COLS and v:
                try:
                    c.value = float(v)
                    c.number_format = "0.0##"
                except ValueError:
                    c.value = v
            else:
                c.value = v or None

            if name == "product_id":
                c.number_format = "@"
                c.font = Font(name=FONT, size=10, bold=True)
                c.fill = SUBTLE_FILL
            elif name in INFO_COLS:
                c.font = Font(name=FONT, size=9, color="7F7F7F")
            elif name == "review_status":
                c.alignment = Alignment(horizontal="center", vertical="top")
                c.font = Font(name=FONT, size=11, bold=True, color="006100")

        # Tô màu ô cần chú ý
        name_cell = ws.cell(row=r, column=col["product_name"])
        if not _clean(row["product_name"]):
            name_cell.fill = RED_FILL
        elif _clean(row["name_source"]) == "llm":
            name_cell.fill = ORANGE_FILL
            ws.cell(row=r, column=col["brand"]).fill = ORANGE_FILL
        for n in unverified & set(NUM_COLS):
            ws.cell(row=r, column=col[n]).fill = YELLOW_FILL
        if unverified:
            ws.cell(row=r, column=col["unverified"]).fill = YELLOW_FILL

        # Ảnh mặt trước thu nhỏ
        front = next((i for i in images if "_front" in i), None) or next(iter(images), None)
        if front and (IMG_DIR / front).exists():
            x = _thumb(IMG_DIR / front)
            if x:
                ws.add_image(x, f"{get_column_letter(col['_thumb'])}{r}")
        elif not front:
            ws.cell(row=r, column=col["_thumb"], value="(không có ảnh)")

        # Link tới ảnh nhãn / thành phần / dinh dưỡng (ưu tiên trước ảnh khác)
        order = ("_label", "_ingredients", "_nutrition", "_front", "_barcode", "_extra")
        ranked = sorted(images, key=lambda i: next((k for k, t in enumerate(order) if t in i), 99))
        link_cell = ws.cell(row=r, column=col["_links"])
        if ranked:
            first = ranked[0]
            link_cell.value = "\n".join(ranked)
            link_cell.hyperlink = f"images/{first}"
            link_cell.font = Font(name=FONT, size=9, color="0563C1", underline="single")

    last = ws.max_row
    last_col = get_column_letter(len(LAYOUT))
    st = get_column_letter(col["review_status"])

    # Dòng chuyển xanh khi đã ghi ok
    ws.conditional_formatting.add(
        f"A2:{last_col}{last}",
        FormulaRule(formula=[f'LOWER(TRIM(${st}2))="ok"'], fill=GREEN_FILL, stopIfTrue=True))

    dv = DataValidation(type="list", formula1='"ok"', allow_blank=True,
                        showErrorMessage=False,
                        promptTitle="Đã duyệt?", prompt="Chọn ok khi dòng này đã đúng.")
    ws.add_data_validation(dv)
    dv.add(f"{st}2:{st}{last}")

    cat = get_column_letter(col["category"])
    # Tên có dấu phẩy nên không ghi thẳng vào danh sách được: để ở sheet ẩn rồi tham chiếu
    lst = wb.create_sheet("DanhMuc")
    for i, v in enumerate(CATEGORY_VI.values(), start=1):
        lst.cell(row=i, column=1, value=v)
    lst.sheet_state = "hidden"
    dv_cat = DataValidation(type="list", formula1=f"=DanhMuc!$A$1:$A${len(CATEGORY_VI)}",
                            allow_blank=True, showErrorMessage=False, promptTitle="Loại sản phẩm",
                            prompt="Chọn 1 trong 7 nhóm. Script đã điền sẵn (từ OFF hoặc đoán theo tên): kiểm lại.")
    ws.add_data_validation(dv_cat)
    dv_cat.add(f"{cat}2:{cat}{last}")

    ws.freeze_panes = ws.cell(row=2, column=col["product_name"])
    ws.auto_filter.ref = f"A1:{last_col}{last}"

    _legend(wb.create_sheet("Hướng dẫn"), len(df), df)
    wb.save(XLSX)
    print(f"-> {XLSX} ({len(df)} dòng)")


def _legend(ws, n: int, df: pd.DataFrame) -> None:
    ws.column_dimensions["A"].width = 4
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 80
    ws["B2"] = "Duyệt sản phẩm tự chụp"
    ws["B2"].font = Font(name=FONT, size=16, bold=True, color="1F6F78")

    n_missing = int(df["product_name"].isna().sum())
    n_llm = int(((df["name_source"] == "llm") & df["product_name"].notna()).sum())
    n_unv = int(df["unverified"].fillna("").str.strip().ne("").sum())
    ws["B3"] = f"{n} sản phẩm · {n_missing} thiếu tên · {n_llm} tên do LLM đọc · {n_unv} dòng có số chưa khớp"
    ws["B3"].font = Font(name=FONT, size=10, italic=True, color="595959")

    rows = [
        (RED_FILL, "Đỏ", "Chưa có tên sản phẩm. Xem ảnh mặt trước rồi điền."),
        (ORANGE_FILL, "Cam", "Tên và thương hiệu do LLM đọc từ OCR, hay sai chính tả hoặc quá chung chung. Sửa cho đúng tên trên bao bì."),
        (YELLOW_FILL, "Vàng", "Số dinh dưỡng không khớp với chữ OCR. Đối chiếu ảnh nhãn: sửa số sai, hoặc xóa nếu nhãn không ghi. Kiểm xong thì xóa tên cột đó khỏi ô 'Số chưa khớp OCR'."),
        (GREEN_FILL, "Xanh", "Dòng đã ghi ok ở cột 'Duyệt (ok)'. Lần chạy lại extract_self sẽ giữ nguyên dòng này."),
        (SUBTLE_FILL, "Xám", "Mã vạch: không sửa. Cột 'Nguồn tên' / 'Nguồn số liệu' chỉ để tham khảo, sửa cũng không được ghi lại."),
    ]
    r = 5
    for fill, label, text in rows:
        ws.cell(row=r, column=2, value=label).fill = fill
        ws.cell(row=r, column=2).font = Font(name=FONT, bold=True)
        ws.cell(row=r, column=3, value=text).font = Font(name=FONT)
        ws.cell(row=r, column=3).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 32
        r += 1

    r += 1
    steps = [
        "1. Sang trang 'Duyệt sản phẩm'. Cột 'Ảnh nhãn' có link: bấm để mở ảnh (file Excel phải nằm cạnh thư mục images/).",
        "2. Sửa trực tiếp trong ô. Không thêm, xóa hay đổi thứ tự cột; không sửa mã vạch.",
        "3. Cột 'Loại': bấm ô, chọn 1 trong 7 nhóm: " + "; ".join(CATEGORY_VI.values()) + ".",
        "   Dòng nào xong thì chọn ok ở cột 'Duyệt (ok)'.",
        "4. Lưu file (giữ định dạng .xlsx), rồi chạy: python -m src.data.review_xlsx import",
        "   Lệnh này ghi các ô đã sửa ngược vào products_self.csv.",
        "Số dinh dưỡng tính trên đơn vị ở cột 'Tính trên' (vd 100g). Natri tính bằng mg.",
    ]
    ws.cell(row=r, column=2, value="Cách làm").font = Font(name=FONT, bold=True, size=12, color="1F6F78")
    for s in steps:
        r += 1
        c = ws.cell(row=r, column=2, value=s)
        c.font = Font(name=FONT)
    ws.sheet_view.showGridLines = False


def _fmt_num(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "":
        return ""
    try:
        return str(float(str(v).replace(",", ".")))
    except ValueError:
        return str(v).strip()


def do_import() -> None:
    wb = load_workbook(XLSX)
    ws = wb["Duyệt sản phẩm"]
    title_to_col = {title: name for name, title, _ in LAYOUT}
    header = [title_to_col.get(c.value) for c in ws[1]]
    if "product_id" not in header:
        sys.exit("Không thấy cột 'Mã vạch' trong file Excel — có ai đổi tiêu đề cột không?")

    df = pd.read_csv(CSV, dtype=str, encoding="utf-8-sig").set_index("product_id")
    changed, unknown = 0, []
    for row in ws.iter_rows(min_row=2, values_only=True):
        rec = dict(zip(header, row))
        pid = _clean(rec.get("product_id")).strip()
        if not pid:
            continue
        if pid not in df.index:
            unknown.append(pid)
            continue
        for name in EDIT_COLS:
            if name not in rec:
                continue
            v = rec[name]
            new = _fmt_num(v) if name in NUM_COLS else ("" if v is None else str(v).strip())
            if name == "review_status":
                new = new.lower()
            elif name == "category":
                new = cat_to_code(new)
            old = _clean(df.at[pid, name])
            if name in NUM_COLS:
                old = _fmt_num(old)
            if new != old:
                df.at[pid, name] = new
                changed += 1

    df.reset_index().to_csv(CSV, index=False, encoding="utf-8-sig")
    n_ok = int(df["review_status"].fillna("").str.lower().eq("ok").sum())
    print(f"-> {CSV}: {changed} ô thay đổi, {n_ok}/{len(df)} dòng ok")
    if unknown:
        print("Bỏ qua mã không có trong CSV:", ", ".join(unknown))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["export", "import"])
    a = ap.parse_args()
    export() if a.cmd == "export" else do_import()


if __name__ == "__main__":
    main()
