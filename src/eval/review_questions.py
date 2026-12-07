"""Duyệt bộ câu hỏi bằng Excel.

    python -m src.eval.review_questions export   # eval/questions_draft.jsonl -> eval/questions_review.xlsx
    python -m src.eval.review_questions import   # Excel -> eval/questions.jsonl (bỏ câu review=drop)

Excel có ảnh bằng chứng thu nhỏ + link mở ảnh gốc; cột sửa được: question, answer, answer_aliases (cách nhau
bởi "|"), evidence_ids (cách nhau bởi ","), should_abstain, review (ok / fix / drop), notes.
Dòng tô vàng: cần xem ảnh kỹ (câu nhiễu, câu sản phẩm ngoài kho). Dòng chuyển xanh khi review = ok.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image as PILImage, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DRAFT = ROOT / "eval" / "questions_draft.jsonl"
FINAL = ROOT / "eval" / "questions.jsonl"
XLSX = ROOT / "eval" / "questions_review.xlsx"
META = ROOT / "data" / "processed" / "metadata.parquet"
THUMB = 150
COLS = [("qid", 7), ("type", 22), ("lang", 5), ("source", 11), ("question", 48), ("answer", 26),
        ("answer_aliases", 16), ("evidence_ids", 14), ("should_abstain", 9), ("auto_check", 8), ("auto_note", 28), ("how", 30), ("product", 30),
        ("image", 22), ("open", 10), ("review", 8), ("notes", 30)]
EDIT = {"question", "answer", "answer_aliases", "evidence_ids", "should_abstain", "review", "notes"}
CHECK_TYPES = {"noisy_metadata_conflict", "unanswerable_not_in_kb", "noisy_false_premise"}


def _thumb(path: Path) -> XLImage | None:
    try:
        im = ImageOps.exif_transpose(PILImage.open(path)).convert("RGB")
        im.thumbnail((THUMB, THUMB))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        buf.seek(0)
        return XLImage(buf)
    except Exception:
        return None


def export() -> None:
    qs = [json.loads(x) for x in DRAFT.read_text(encoding="utf-8").splitlines() if x.strip()]
    meta = pd.read_parquet(META).set_index("img_id")
    wb = Workbook()
    ws = wb.active
    ws.title = "questions"
    for j, (c, w) in enumerate(COLS, 1):
        ws.cell(1, j, c).font = Font(bold=True)
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "F2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLS))}1"
    yellow = PatternFill("solid", fgColor="FFF2CC")
    col = {c: j for j, (c, _) in enumerate(COLS, 1)}
    L = lambda c: get_column_letter(col[c])  # noqa: E731
    for i, q in enumerate(qs, 2):
        ev = q["evidence_ids"]
        r0 = meta.loc[ev[0]] if ev and ev[0] in meta.index else None
        vals = {**q, "answer_aliases": "|".join(q.get("answer_aliases") or []),
                "evidence_ids": ",".join(ev), "should_abstain": "yes" if q["should_abstain"] else "no",
                "product": "" if r0 is None else f"{r0.product_name or ''} · {r0.brand or ''}",
                "notes": q.get("notes", "")}
        for j, (c, _) in enumerate(COLS, 1):
            cell = ws.cell(i, j, vals.get(c, ""))
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if q["type"] in CHECK_TYPES and c not in ("review", "notes"):
                cell.fill = yellow
        if r0 is not None:
            path = ROOT / r0.image_path
            ws.cell(i, col["open"], "mở ảnh").hyperlink = path.as_uri()
            x = _thumb(path)
            if x:
                ws.add_image(x, f"{get_column_letter(col['image'])}{i}")
            ws.row_dimensions[i].height = THUMB * 0.78
    n = len(qs) + 1
    dv = DataValidation(type="list", formula1='"draft,ok,fix,drop"', allow_blank=False)
    ws.add_data_validation(dv)
    dv.add(f"{L('review')}2:{L('review')}{n}")
    dv2 = DataValidation(type="list", formula1='"yes,no"')
    ws.add_data_validation(dv2)
    dv2.add(f"{L('should_abstain')}2:{L('should_abstain')}{n}")
    green = PatternFill("solid", fgColor="D9EAD3")
    last, rv = L("notes"), L("review")
    ws.conditional_formatting.add(f"A2:{last}{n}", FormulaRule(formula=[f'${rv}2="ok"'], fill=green))
    ws.conditional_formatting.add(f"{L('auto_check')}2:{L('auto_check')}{n}", FormulaRule(
        formula=[f'${L("auto_check")}2="xem"'], fill=PatternFill("solid", fgColor="F4CCCC")))
    ws.conditional_formatting.add(f"A2:{last}{n}", FormulaRule(formula=[f'${rv}2="drop"'],
                                                         fill=PatternFill("solid", fgColor="EEEEEE")))
    wb.save(XLSX)
    print(f"{len(qs)} câu -> {XLSX.relative_to(ROOT)}")


def do_import() -> None:
    qs = {q["qid"]: q for q in (json.loads(x) for x in DRAFT.read_text(encoding="utf-8").splitlines() if x.strip())}
    ws = load_workbook(XLSX).active
    head = [c.value for c in ws[1]]
    out, counts = [], {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        d = dict(zip(head, row))
        if not d.get("qid") or d["qid"] not in qs:
            continue
        q = qs[d["qid"]]
        for c in EDIT:
            v = d.get(c)
            v = "" if v is None else str(v).strip()
            if c == "answer_aliases":
                q[c] = [a.strip() for a in v.split("|") if a.strip()]
            elif c == "evidence_ids":
                q[c] = [a.strip() for a in v.split(",") if a.strip()]
            elif c == "should_abstain":
                q[c] = v.lower() in ("yes", "true", "1", "có")
            else:
                q[c] = v
        counts[q["review"]] = counts.get(q["review"], 0) + 1
        if q["review"] != "drop":
            out.append(q)
    FINAL.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in out), encoding="utf-8")
    print(f"{len(out)} câu -> {FINAL.relative_to(ROOT)}  (review: {counts})")
    if counts.get("draft"):
        print(f"Lưu ý: còn {counts['draft']} câu chưa duyệt (review=draft).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "import"])
    ap.add_argument("--set", default="main", choices=["main", "nometa", "extra", "extra2", "nometa_extra", "dev2", "eval2", "eval3"],
                    help="nometa: nhóm câu không có metadata; extra: đợt câu bổ sung cho bộ chính (file Excel riêng)")
    a = ap.parse_args()
    if a.set != "main":
        global DRAFT, FINAL, XLSX
        DRAFT = ROOT / "eval" / f"questions_{a.set}_draft.jsonl"
        FINAL = ROOT / "eval" / f"questions_{a.set}.jsonl"
        XLSX = ROOT / "eval" / f"questions_{a.set}_review.xlsx"
    {"export": export, "import": do_import}[a.action]()


if __name__ == "__main__":
    main()
