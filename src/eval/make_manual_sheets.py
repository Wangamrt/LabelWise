"""File Excel cho phần chấm TAY (đề cương mục 4 và 5.3), trên lần chạy B5 vòng 1 (kết quả chính):

    python -m src.eval.make_manual_sheets
      -> results/manual_groundedness.xlsx  50 câu trả lời B5 (chọn ngẫu nhiên, chia theo loại câu) + ảnh được trích dẫn;
                                            người chấm điền cột `diem` (0/1/2) và `ghi_chu`
      -> results/manual_errors.xlsx        mọi ca B5 sai / từ chối nhầm / không từ chối (phân loại tự động theo Oracle)
                                            + ảnh bằng chứng; người chấm chọn `manual_category` từ danh sách
    python -m src.eval.make_manual_sheets summarize   # đọc lại 2 file đã chấm -> results/manual_summary.md

Thang groundedness (đề cương): 2 = mọi khẳng định trong câu trả lời đều có trong ảnh/bằng chứng được trích dẫn;
1 = đúng một phần hoặc trích dẫn thiếu; 0 = có khẳng định không có trong bằng chứng (bịa) hoặc trích dẫn sai ảnh.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

import src.eval.run_eval as E
from src.eval.review_questions import _thumb

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
CATS = ["OCR đọc sai số/chữ", "nhầm SP (cùng hãng khác vị)", "nhầm SP khác", "nhầm đơn vị / khẩu phần",
        "bỏ sót chất dị ứng", "LLM bịa / diễn giải sai", "LLM thuận theo giả định sai", "từ chối nhầm",
        "không từ chối khi cần", "đáp án mẫu sai / chấm sai", "khác"]


def scored(path: Path) -> pd.DataFrame:
    qm = {q["qid"]: q for q in E._read_questions()}
    d = pd.read_json(path, lines=True)
    d = d[d.qid.isin(qm)].copy()
    s = pd.DataFrame([E.score_row(r, qm[r["qid"]]) for r in d.to_dict("records")], index=d.index)
    for c in s.columns:
        d[c] = s[c]
    return d


def sheet(ws, rows: list[dict], cols: list[tuple[str, int]], img_col: str, meta: pd.DataFrame) -> None:
    ws.append([c for c, _ in cols])
    for i, (c, w) in enumerate(cols, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
        ws.cell(1, i).font = Font(bold=True)
        ws.cell(1, i).fill = PatternFill("solid", fgColor="DDEBF7")
    ws.freeze_panes = "A2"
    for r in rows:
        ws.append([r.get(c, "") for c, _ in cols])
        n = ws.max_row
        ws.row_dimensions[n].height = 115
        for j in range(1, len(cols) + 1):
            ws.cell(n, j).alignment = Alignment(wrap_text=True, vertical="top")
        for k, img_id in enumerate((r.get("_imgs") or [])[:2]):
            if img_id in meta.index:
                im = _thumb(ROOT / meta.loc[img_id, "image_path"])
                if im is not None:
                    col = ws.cell(n, [c for c, _ in cols].index(img_col) + 1 + k).coordinate
                    ws.add_image(im, col)


def make() -> None:
    meta = pd.read_parquet(ROOT / "data" / "processed" / "metadata.parquet").set_index("img_id")
    b5 = scored(RES / "runs" / "B5.jsonl")
    # groundedness: 50 câu đã trả lời (không từ chối), chia theo loại câu
    ans = b5[~b5.should_abstain & ~b5.abstained]
    per = max(1, 50 // ans.type.nunique())
    samp = (ans.groupby("type", group_keys=False).apply(lambda g: g.sample(min(len(g), per), random_state=0)))
    if len(samp) < 50:
        samp = pd.concat([samp, ans.drop(samp.index).sample(50 - len(samp), random_state=1)])
    rows = [{"qid": r.qid, "loai": r.type, "cau_hoi": r.question, "cau_tra_loi": r.answer,
             "trich_dan": ", ".join(r.citations), "dap_an_mau": r.gold, "dung_theo_cham_tu_dong": int(r.hit),
             "_imgs": list(r.citations) or list(r.evidence_ids[:1]), "diem": "", "ghi_chu": ""}
            for r in samp.itertuples()]
    wb = Workbook()
    ws = wb.active
    ws.title = "groundedness"
    cols = [("qid", 7), ("loai", 18), ("cau_hoi", 40), ("cau_tra_loi", 55), ("trich_dan", 14), ("dap_an_mau", 22),
            ("dung_theo_cham_tu_dong", 9), ("anh_1", 22), ("anh_2", 22), ("diem", 7), ("ghi_chu", 30)]
    sheet(ws, rows, cols, "anh_1", meta)
    dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"J2:J{ws.max_row}")
    g = wb.create_sheet("huong_dan")
    for ln in ["Thang điểm groundedness:", "2 = mọi khẳng định trong câu trả lời đều có trong ảnh được trích dẫn",
               "1 = đúng một phần, hoặc thiếu trích dẫn cho một phần", "0 = có khẳng định không có trong bằng chứng "
               "(bịa) hoặc trích dẫn sai ảnh", "Chấm theo BẰNG CHỨNG, không theo đáp án mẫu (câu đúng nhưng không có "
               "căn cứ trong ảnh vẫn là 0/1)."]:
        g.append([ln])
    wb.save(RES / "manual_groundedness.xlsx")
    print(f"{len(rows)} câu -> results/manual_groundedness.xlsx")

    # phân loại lỗi
    err = pd.read_csv(RES / "error_cases.csv")
    ev = b5.set_index("qid")
    rows = [{**r, "_imgs": list(ev.loc[r["qid"], "evidence_ids"][:2]) if r["qid"] in ev.index else []}
            for r in err.fillna("").to_dict("records")]
    wb = Workbook()
    ws = wb.active
    ws.title = "loi"
    cols = [("qid", 7), ("type", 18), ("source", 10), ("category", 22), ("question", 40), ("gold", 22),
            ("answer", 50), ("reason", 30), ("anh_1", 22), ("anh_2", 22), ("manual_category", 26), ("ghi_chu", 30)]
    sheet(ws, rows, cols, "anh_1", meta)
    dv = DataValidation(type="list", formula1='"' + ",".join(CATS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"K2:K{ws.max_row}")
    wb.save(RES / "manual_errors.xlsx")
    print(f"{len(rows)} ca lỗi -> results/manual_errors.xlsx (cần phân loại tay ≥ 30)")


def summarize() -> None:
    out = ["# Kết quả chấm tay\n"]
    g = pd.DataFrame(load_workbook(RES / "manual_groundedness.xlsx")["groundedness"].values)
    g = g.iloc[1:].set_axis(list(g.iloc[0]), axis=1)
    g = g[g["diem"].astype(str).str.strip().isin(["0", "1", "2"])]
    if len(g):
        g["diem"] = g["diem"].astype(int)
        qt = {q["qid"]: q["type"] for q in E._read_questions()}
        g["loai"] = g["qid"].map(qt).fillna(g["loai"])  # lấy loại câu theo qid (ô `loai` có thể bị xóa khi chấm)
        out += [f"## Groundedness ({len(g)} câu)\n", f"Điểm trung bình {g.diem.mean():.2f}/2; tỷ lệ 2 điểm "
                f"{(g.diem == 2).mean():.0%}, 0 điểm {(g.diem == 0).mean():.0%}\n",
                g.groupby("loai").diem.mean().round(2).to_markdown()]
    e = pd.DataFrame(load_workbook(RES / "manual_errors.xlsx")["loi"].values)
    e = e.iloc[1:].set_axis(list(e.iloc[0]), axis=1)
    e = e[e["manual_category"].fillna("").astype(str).str.strip() != ""]
    if len(e):
        out += [f"\n\n## Phân loại lỗi thủ công ({len(e)} ca)\n",
                e.manual_category.value_counts().rename("so_ca").to_markdown(),
                "\n\nĐối chiếu với phân loại tự động theo Oracle:\n",
                pd.crosstab(e.manual_category, e.category.astype(str).str.replace(r"\s*\(.*$", "", regex=True)).to_markdown()]
    (RES / "manual_summary.md").write_text("\n".join(out), encoding="utf-8")
    print("-> results/manual_summary.md")


if __name__ == "__main__":
    summarize() if "summarize" in sys.argv else make()
