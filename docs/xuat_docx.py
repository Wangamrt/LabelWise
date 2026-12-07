"""Xuất docs/bao_cao.md ra docs/bao_cao.docx (A4, Times New Roman 13, mục lục, danh mục bảng/hình).

Cần python-docx:  pip install python-docx
Chạy:            python docs/xuat_docx.py
Sau khi chạy, mở file trong Word và cập nhật trường (Ctrl+A, F9) để mục lục có số trang,
hoặc dùng docs/cap_nhat_docx.ps1 (Word tự cập nhật và xuất thêm PDF).
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

DOCS = Path(__file__).resolve().parent
import os
# SHORT=1: bản rút gọn docs/bao_cao_ngan.md -> docs/bao_cao_ngan.docx (không có danh mục bảng/hình, chương không
# sang trang mới, ảnh nhỏ hơn)
SHORT = os.environ.get("SHORT", "0") == "1"
SRC = DOCS / ("bao_cao_ngan.md" if SHORT else "bao_cao.md")
OUT = DOCS / ("bao_cao_ngan.docx" if SHORT else "bao_cao.docx")

FONT = "Times New Roman"
MONO = "Consolas"
BODY_PT = 13
TEXT_WIDTH_CM = 16.0  # A4 21 cm - lề trái 3 - lề phải 2

import os
KEEP_TABLES = os.environ.get("KEEP_TABLES", "1") == "1"
PLACEHOLDER = re.compile(r"\[CẦN BỔ SUNG[^\]]*\]")


# ---------------------------------------------------------------- tiện ích XML
def set_font(run, name=FONT, size=None, bold=None, italic=None, color=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def add_field(paragraph, instr, cached="", size=None, bold=None, italic=None):
    """Chèn trường Word (TOC, SEQ, PAGE...) kèm giá trị hiển thị sẵn."""
    def r():
        run = paragraph.add_run()
        set_font(run, size=size, bold=bold, italic=italic)
        return run

    begin = r()
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "begin"); fc.set(qn("w:dirty"), "true")
    begin._element.append(fc)
    ins = r()
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {instr} "
    ins._element.append(it)
    sep = r()
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "separate")
    sep._element.append(fc)
    val = r(); val.text = cached
    end = r()
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "end")
    end._element.append(fc)


def shade(cell, fill):
    tcpr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def para_shade(paragraph, fill):
    ppr = paragraph._element.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def repeat_header(row):
    trpr = row._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader"); h.set(qn("w:val"), "true")
    trpr.append(h)


def keep_with_next(paragraph):
    paragraph.paragraph_format.keep_with_next = True


# ---------------------------------------------------------------- chữ trong dòng
INLINE = re.compile(r"(`[^`]+`|\$[^$]+\$|\[CẦN BỔ SUNG[^\]]*\])")


def add_inline(paragraph, text, size=BODY_PT, italic=None, bold=None):
    for part in INLINE.split(text):
        if not part:
            continue
        if len(part) > 2 and part.startswith("$") and part.endswith("$"):  # công thức trong dòng
            paragraph._p.append(omml(part[1:-1]))
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            set_font(run, MONO, size=size - 2, italic=italic, bold=bold)
        elif PLACEHOLDER.fullmatch(part):
            run = paragraph.add_run(part)
            set_font(run, size=size, italic=True, bold=bold, color="C00000")
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        else:
            run = paragraph.add_run(part)
            set_font(run, size=size, italic=italic, bold=bold)


# ---------------------------------------------------------------- đọc markdown
def blocks(lines):
    """Tách markdown thành các khối: heading, para, list, table, code, quote, image, caption."""
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            yield ("math", s[2:-2].strip())
            i += 1
            continue
        if s.startswith("```"):
            lang = s[3:]
            j = i + 1
            body = []
            while j < n and not lines[j].strip().startswith("```"):
                body.append(lines[j])
                j += 1
            yield ("code", lang, body)
            i = j + 1
            continue
        m = re.match(r"^(#{1,3}) (.*)$", line)
        if m:
            yield ("heading", len(m.group(1)), m.group(2).strip())
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            cells = [r for r in cells if not all(re.fullmatch(r":?-{3,}:?", c) for c in r)]
            yield ("table", cells)
            continue
        m = re.match(r"^!\[(.*)\]\((.*)\)$", s)
        if m:
            m2 = re.match(r"^!\[(.*)\]\((.*)\)$", lines[i + 1].strip()) if i + 1 < n else None
            if m2:  # hai ảnh viết liền nhau: đặt cạnh nhau trên một hàng
                yield ("image2", (m.group(1), m.group(2)), (m2.group(1), m2.group(2)))
                i += 2
                continue
            yield ("image", m.group(1), m.group(2))
            i += 1
            continue
        if s.startswith(">"):
            body = []
            while i < n and lines[i].strip().startswith(">"):
                body.append(lines[i].strip()[1:].strip())
                i += 1
            yield ("quote", " ".join(body))
            continue
        m = re.match(r"^(\s*)(- |\d+\. )(.*)$", line)
        if m:
            items = []
            while i < n:
                m = re.match(r"^(\s*)(- |\d+\. )(.*)$", lines[i])
                if not m:
                    break
                marker = m.group(2).strip()
                text = [m.group(3).strip()]
                i += 1
                while i < n and lines[i].startswith("  ") and lines[i].strip() and \
                        not re.match(r"^\s*(- |\d+\. )", lines[i]):
                    text.append(lines[i].strip())
                    i += 1
                items.append((marker, " ".join(text)))
                # bỏ qua dòng trống giữa các mục của cùng một danh sách
                k = i
                while k < n and not lines[k].strip():
                    k += 1
                if k < n and re.match(r"^(- |\d+\. )", lines[k]) and k > i:
                    i = k
            yield ("list", items)
            continue
        body = []
        while i < n and lines[i].strip() and not re.match(r"^(#{1,3} |\||```|>|!\[|- |\d+\. |\$\$)", lines[i].strip()):
            body.append(lines[i].strip())
            i += 1
        text = " ".join(body)
        if re.match(r"^(Bảng|Hình) \d+\. ", text):
            yield ("caption", text)
        else:
            yield ("para", text)


# ---------------------------------------------------------------- công thức
MML2OMML = Path(r"C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL")
_xslt = None


def omml(latex):
    """Công thức LaTeX -> MathML (latex2mathml) -> phần tử m:oMath của Word (MML2OMML.XSL của Office)."""
    global _xslt
    from latex2mathml.converter import convert
    from lxml import etree
    from docx.oxml import parse_xml
    if _xslt is None:
        _xslt = etree.XSLT(etree.parse(str(MML2OMML)))
    return parse_xml(etree.tostring(_xslt(etree.fromstring(convert(latex))).getroot()))


def add_math(doc, latex):
    """Công thức riêng một dòng, căn giữa."""
    from docx.oxml import parse_xml
    M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0); pf.space_before = Pt(3); pf.space_after = Pt(6); pf.line_spacing = 1.0
    para = parse_xml(f'<m:oMathPara xmlns:m="{M}"><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr></m:oMathPara>')
    para.append(omml(latex))
    p._p.append(para)
    return p


# ---------------------------------------------------------------- bảng
def col_widths(cells):
    ncol = max(len(r) for r in cells)
    lens = [0] * ncol
    for r in cells:
        for j, c in enumerate(r):
            lens[j] = max(lens[j], min(len(c), 60) + 4)
    total = sum(lens)
    w = [TEXT_WIDTH_CM * l / total for l in lens]
    w = [max(x, 1.4) for x in w]
    scale = TEXT_WIDTH_CM / sum(w)
    return [x * scale for x in w]


NUMERIC = re.compile(r"^[\d\s,.%/;\[\]()+−\-–≤×sGBms]*$")


def add_table(doc, cells, caption=None):
    ncol = max(len(r) for r in cells)
    cells = [r + [""] * (ncol - len(r)) for r in cells]
    size = 10.5 if ncol <= 5 else 10  # bảng trơn: viền đen mảnh, không tô nền, tiêu đề in đậm
    t = doc.add_table(rows=len(cells), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = col_widths(cells)
    for i, r in enumerate(cells):
        row = t.rows[i]
        for j, c in enumerate(r):
            cell = row.cells[j]
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            pf = p.paragraph_format
            pf.space_before = Pt(2); pf.space_after = Pt(2); pf.line_spacing = 1.0
            pf.first_line_indent = Cm(0)
            if i == 0:
                add_inline(p, c, size=size, bold=True)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                add_inline(p, c, size=size)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (j > 0 and NUMERIC.match(c)) else WD_ALIGN_PARAGRAPH.LEFT
        if i == 0:
            repeat_header(row)
        trpr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); trpr.append(cs)
        if KEEP_TABLES and len(cells) <= 16 and (i < len(cells) - 1 or caption):
            for cell in row.cells:
                for cp in cell.paragraphs:
                    cp.paragraph_format.keep_with_next = True
    for j, col in enumerate(t.columns):
        col.width = Cm(widths[j])
    if caption:  # tên bảng đặt dưới bảng
        cp = add_caption(doc, caption)
        cp.paragraph_format.space_before = Pt(4)
    # khoảng cách sau bảng
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 0.8


# ---------------------------------------------------------------- tài liệu
def setup(doc):
    sec = doc.sections[0]
    sec.page_height = Cm(29.7); sec.page_width = Cm(21.0)
    sec.top_margin = Cm(2.5); sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(3); sec.right_margin = Cm(2)

    st = doc.styles
    normal = st["Normal"]
    normal.font.name = FONT; normal.font.size = Pt(BODY_PT)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    pf = normal.paragraph_format
    pf.space_before = Pt(0); pf.space_after = Pt(6); pf.line_spacing = 1.3

    for name, size, before, after in (("Heading 1", 15, 0, 12), ("Heading 2", 13.5, 12, 6), ("Heading 3", 13, 10, 4)):
        h = st[name]
        h.font.name = FONT; h.font.size = Pt(size); h.font.bold = True; h.font.italic = False
        h.font.color.rgb = RGBColor(0, 0, 0)
        rpr = h.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(a), FONT)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
        h.paragraph_format.space_before = Pt(before); h.paragraph_format.space_after = Pt(after)
        h.paragraph_format.keep_with_next = True; h.paragraph_format.line_spacing = 1.15
    st["Heading 1"].paragraph_format.page_break_before = not SHORT
    if SHORT:  # chương không sang trang mới nên cần khoảng trống phía trên để tách khỏi đoạn trước
        st["Heading 1"].paragraph_format.space_before = Pt(18)
    st["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    cap = st["Caption"]
    cap.font.name = FONT; cap.font.size = Pt(12); cap.font.italic = True; cap.font.bold = False
    cap.font.color.rgb = RGBColor(0, 0, 0)
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(6); cap.paragraph_format.space_after = Pt(6)
    cap.paragraph_format.line_spacing = 1.15

    for name in ("TOC 1", "TOC 2"):
        try:
            s = st[name]
        except KeyError:
            from docx.enum.style import WD_STYLE_TYPE
            s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        s.font.name = FONT; s.font.size = Pt(BODY_PT)
        s.paragraph_format.space_after = Pt(1 if SHORT else 3)
        if SHORT:  # mục lục bản rút gọn gọn trong một trang
            s.paragraph_format.line_spacing = 1.15
        s.paragraph_format.left_indent = Cm(0 if name == "TOC 1" else 0.8)
    st["TOC 1"].font.bold = True

    # số trang ở chân trang, bỏ ở trang bìa
    sec.different_first_page_header_footer = True
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(fp, "PAGE", "1", size=12)


def cover(doc, title, subtitle, info_line):
    # Theo mẫu bìa của trường (lấy từ báo cáo Thị giác máy tính): viền trang đầu, logo, cỡ chữ.
    def line(text, size, bold=True, after=0):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.space_before = Pt(0); pf.space_after = Pt(after); pf.line_spacing = 1.0
        add_inline(p, text, size=size, bold=bold)
        return p

    def blank(size=12, n=1):
        for _ in range(n):
            line("", size)

    # dòng 5 của bao_cao.md: "Sinh viên: ... Mã sinh viên: ... Lớp: ... Giảng viên hướng dẫn: ... Ngày nộp: dd/mm/yyyy."
    def field(label):
        labels = "Sinh viên|Mã sinh viên|Lớp|Giảng viên hướng dẫn|Ngày nộp"
        m = re.search(r"(?:^|\. )" + label + r": (.*?)\.(?= (?:" + labels + r"):|$)", info_line)
        return m.group(1).strip() if m else f"[CẦN BỔ SUNG: {label.lower()}]"
    d = re.search(r"Ngày nộp: \d{1,2}/\d{1,2}/(\d{4})", info_line)

    def info(label, value):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(1.5); pf.space_before = Pt(0); pf.space_after = Pt(10); pf.line_spacing = 1.0
        pf.tab_stops.add_tab_stop(Cm(7.5))
        add_inline(p, f"{label}	: {value}", size=14, bold=True)

    def page():
        line("TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI", 15.5, bold=False)
        line("KHOA CÔNG NGHỆ THÔNG TIN", 15.5)
        line("-----------***-----------", 15.5)
        blank(12)
        p = line("", 12)
        p.add_run().add_picture(str(DOCS / "assets" / "logo_utc.png"), width=Cm(4.6))
        blank(12)
        line("BÁO CÁO BÀI TẬP LỚN", 27.5, after=6)
        line("MÔN: CHUYÊN ĐỀ CÔNG NGHỆ THÔNG TIN", 18)
        blank(14)
        name, _, rest = title.partition(":")
        line(f"ĐỀ TÀI: {name.strip().upper()} – {rest.strip().upper()}", 18)
        blank(14, 3)

        info("Giảng viên hướng dẫn", field("Giảng viên hướng dẫn"))
        info("Sinh viên thực hiện", field("Sinh viên"))
        info("Mã sinh viên", field("Mã sinh viên"))
        info("Lớp", field("Lớp"))
        blank(12, 9)
        line(f"Hà Nội - {d.group(1) if d else '2026'}", 12)

    page()
    # bìa phụ: giống bìa chính nhưng không có viền (viền chỉ hiện ở trang đầu)
    doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)
    page()

    # viền trang bìa (chỉ trang đầu), giống mẫu
    sect = doc.sections[0]._sectPr
    b = OxmlElement("w:pgBorders"); b.set(qn("w:display"), "firstPage")
    for side, space in (("top", "1"), ("left", "4"), ("bottom", "1"), ("right", "4")):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "twistedLines1"); e.set(qn("w:sz"), "25"); e.set(qn("w:space"), space); e.set(qn("w:color"), "auto")
        b.append(e)
    sect.find(qn("w:pgMar")).addnext(b)


def front_lists(doc):
    def heading(text):
        # đoạn thường (không phải Heading) để không lọt vào mục lục
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.page_break_before = True; pf.space_after = Pt(12); pf.keep_with_next = True
        r = p.add_run(text); set_font(r, size=15, bold=True)
        return p

    heading("MỤC LỤC")
    add_field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u',
              "Mở bằng Word rồi bấm Ctrl+A, F9 để cập nhật mục lục.", size=12, italic=True)
    if SHORT:
        return
    heading("DANH MỤC BẢNG")
    add_field(doc.add_paragraph(), 'TOC \\h \\z \\c "Bảng"',
              "Mở bằng Word rồi bấm Ctrl+A, F9 để cập nhật danh mục bảng.", size=12, italic=True)
    heading("DANH MỤC HÌNH")
    add_field(doc.add_paragraph(), 'TOC \\h \\z \\c "Hình"',
              "Mở bằng Word rồi bấm Ctrl+A, F9 để cập nhật danh mục hình.", size=12, italic=True)


def add_caption(doc, text):  # doc: Document hoặc ô bảng
    m = re.match(r"^(Bảng|Hình) (\d+)\. (.*)$", text)
    kind, num, rest = m.groups()
    p = doc.add_paragraph(style="Caption")
    r = p.add_run(f"{kind} "); set_font(r, size=12, bold=True, italic=False)
    add_field(p, f"SEQ {kind} \\* ARABIC", num, size=12, bold=True, italic=False)
    r = p.add_run(". "); set_font(r, size=12, bold=True, italic=False)
    add_inline(p, rest, size=12, italic=True)
    return p


def build():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    title = lines[0].lstrip("# ").strip()
    subtitle = lines[2].strip()
    body = lines[5:]  # bỏ tiêu đề, dòng phụ đề và dòng thông tin sinh viên (đưa lên trang bìa)

    doc = Document()
    setup(doc)
    cover(doc, title, subtitle, lines[4].strip())
    front_lists(doc)

    pending = None
    for b in blocks(body):
        kind = b[0]
        assert pending is None or kind == "table", f"tên bảng không có bảng đi kèm: {pending}"
        if kind == "heading":
            level, text = b[1], b[2]
            style = {2: "Heading 1", 3: "Heading 2"}.get(level, "Heading 3")
            if level == 2:
                text = text.upper() if not re.match(r"^\d", text) else \
                    re.sub(r"^(\d+)\. (.*)$", lambda m: f"CHƯƠNG {m.group(1)}. {m.group(2).upper()}", text)
            p = doc.add_paragraph(style=style)
            if SHORT and not getattr(build, "_first_done", False):
                p.paragraph_format.page_break_before = True
                build._first_done = True
            if SHORT and text == "TÀI LIỆU THAM KHẢO":
                p.paragraph_format.page_break_before = True  # cả danh mục nằm trọn một trang, không để vài mục lẻ ở trang trước
            add_inline(p, text, size=None)
        elif kind == "para":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if b[1].count("`") >= 4 else WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Cm(1)
            if PLACEHOLDER.fullmatch(b[1]):
                p.paragraph_format.first_line_indent = Cm(0)
            if b[1].endswith(":"):
                keep_with_next(p)
            if re.match(r"^\[\d+\] ", b[1]):  # mục tài liệu tham khảo: thụt treo, chữ 12, dòng sát hơn
                pf = p.paragraph_format
                pf.first_line_indent = Cm(-0.9); pf.left_indent = Cm(0.9)
                pf.line_spacing = 1.0 if SHORT else 1.1; pf.space_after = Pt(2 if SHORT else 3)
                pf.keep_together = True  # không tách một tài liệu sang hai trang
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                add_inline(p, b[1], size=12)
            else:
                add_inline(p, b[1])
        elif kind == "caption":
            if b[1].startswith("Bảng"):
                pending = b[1]  # chờ bảng ngay sau đó
            else:
                add_caption(doc, b[1])
        elif kind == "math":
            add_math(doc, b[1])
        elif kind == "list":
            for marker, text in b[1]:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pf = p.paragraph_format
                hang = 0.6 if marker == "-" else 0.8
                pf.left_indent = Cm(1.0 + (0 if marker == "-" else 0.2)); pf.first_line_indent = Cm(-hang)
                pf.space_after = Pt(3)
                pf.tab_stops.add_tab_stop(pf.left_indent)
                r = p.add_run(("–" if marker == "-" else marker) + "\t"); set_font(r, size=BODY_PT)
                add_inline(p, text)
        elif kind == "table":
            add_table(doc, b[1], pending)
            pending = None
        elif kind == "code":
            for k, ln in enumerate(b[2]):
                p = doc.add_paragraph()
                pf = p.paragraph_format
                pf.space_after = Pt(0); pf.line_spacing = 1.0; pf.left_indent = Cm(0.3)
                if k == len(b[2]) - 1:
                    pf.space_after = Pt(8)
                para_shade(p, "F2F2F2")
                r = p.add_run(ln if ln else " "); set_font(r, MONO, size=8)
        elif kind == "quote":
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Cm(1.5); pf.right_indent = Cm(1.0)
            add_inline(p, b[1], italic=True)
        elif kind == "image2":
            t = doc.add_table(rows=1, cols=2)  # bảng không viền
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for cell, (alt, path) in zip(t.rows[0].cells, b[1:]):
                cell.width = Cm(TEXT_WIDTH_CM / 2)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.first_line_indent = Cm(0); p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(0)
                p.add_run().add_picture(str((DOCS / path).resolve()), width=Cm(7.0 if SHORT else TEXT_WIDTH_CM / 2 - 0.4))
                add_caption(cell, alt)
            trpr = t.rows[0]._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); trpr.append(cs)
        elif kind == "image":
            alt, path = b[1], b[2]
            img = (DOCS / path).resolve()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            keep_with_next(p)
            if SHORT:  # bản rút gọn: ảnh chụp app cao gần một trang nên thu nhỏ hơn biểu đồ
                w = 15 if img.name == "kien_truc.png" else 9 if img.name == "app_tra_loi_dung.png" else \
                    8 if img.name.startswith("app_") else 13 if img.name == "main_answer_hit.png" else 9.5 if img.name == "loi_vi_du.png" else 11
            else:
                w = 16 if img.name == "kien_truc.png" else 14.5
            p.add_run().add_picture(str(img), width=Cm(w))
            add_caption(doc, alt)

    doc.save(OUT)
    print("Saved", OUT)


if __name__ == "__main__":
    build()
