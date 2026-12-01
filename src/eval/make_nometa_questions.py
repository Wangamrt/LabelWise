"""Nhóm câu "không có metadata": đo giá trị thật của OCR / ảnh khi sản phẩm CHƯA có dữ liệu cấu trúc.

    python -m src.eval.make_nometa_questions                  # -> eval/questions_nometa_draft.jsonl
    python -m src.eval.review_questions export --set nometa   # -> eval/questions_nometa_review.xlsx (duyệt tay)
    python -m src.eval.review_questions import --set nometa   # -> eval/questions_nometa.jsonl
    python -m src.eval.run_eval B5 --questions eval/questions_nometa.jsonl --runs-dir results/nometa_runs

Lý do: trong bộ chính, mọi sản phẩm đều có metadata sạch (OFF / nhãn KIE ViFoodLabel / duyệt tay) và đáp án mẫu
sinh từ chính metadata đó, nên bộ chính chỉ đo kịch bản "sản phẩm đã có trong cơ sở dữ liệu". Ở nhóm này, khi trả
lời, pipeline ẩn toàn bộ trường cấu trúc của sản phẩm được hỏi (Config.blind_pids: thành phần, dinh dưỡng, khối lượng,
nhà sản xuất, dị ứng...) — chỉ còn tên, hãng và ảnh (OCR, caption, VQA). Retrieval vẫn dùng index sẵn có (giả định
sản phẩm đã được nhận diện); giới hạn này cần nêu trong báo cáo.

Đáp án lấy từ nguồn đọc trên nhãn (ViFoodLabel KIE do người gán, products_self duyệt tay, OFF có số khớp OCR nhãn),
KHÔNG lọc theo OCR (lọc như vậy sẽ thiên vị bộ OCR hiện tại). Người duyệt cần xác nhận đáp án nhìn thấy được trên ảnh.
Loại mọi sản phẩm đã dùng trong bộ đánh giá chính và bộ dev.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

import src.eval.make_questions as mq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval" / "questions_nometa_draft.jsonl"


def used_pids() -> set:
    pids = set()
    for f in ("questions_draft.jsonl", "questions.jsonl", "questions_dev.jsonl"):
        p = ROOT / "eval" / f
        if p.exists():
            pids |= {json.loads(x).get("product_id") for x in p.read_text(encoding="utf-8").splitlines() if x.strip()}
    return pids - {None}


def make_dev() -> None:
    """Bản DEV của nhóm không-metadata: các câu có đáp án của bộ dev, trả lời khi ẩn metadata của SP được hỏi.
    Dùng để QUYẾT ĐỊNH bật VLM (bộ dev thường có metadata đầy đủ nên không đo được giá trị của VLM);
    nhóm không-metadata chính thức chỉ để báo cáo."""
    src = [json.loads(x) for x in (ROOT / "eval" / "questions_dev.jsonl").read_text(encoding="utf-8").splitlines()
           if x.strip()]
    items = []
    for q in src:
        if q["should_abstain"] or not q["type"].startswith("answerable_") or q["type"] == "answerable_visual" \
                or not q["evidence_ids"]:
            continue
        it = dict(q, qid="MD" + q["qid"][1:], type=q["type"].replace("answerable_", "nometa_"), no_metadata=True)
        items.append(it)
    out = ROOT / "eval" / "questions_nometa_dev.jsonl"
    out.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    print(f"{len(items)} câu -> {out.relative_to(ROOT)}")


def main() -> None:
    import sys
    if "--dev" in sys.argv:
        return make_dev()
    used = used_pids()
    mq.SEED = 777
    rng = random.Random(mq.SEED)
    meta = pd.read_parquet(mq.META)
    off = pd.read_parquet(ROOT / "data" / "processed" / "off_clean.parquet")
    vfl = pd.read_parquet(ROOT / "data" / "processed" / "vifoodlabel.parquet")
    prod = pd.read_csv(ROOT / "data" / "raw" / "self" / "products_self.csv", dtype={"product_id": str})
    off = off[off.product_name.map(mq.latin_name) & ~off.product_id.isin(used)]
    vfl = vfl[vfl.product_name.notna() & vfl.product_name.map(mq.latin_name) & ~("VFL-" + vfl.vfl_id).isin(used)]
    prod = prod[~prod.product_id.isin(used)]
    q = mq.Q()
    mq.vfl_nutrition(meta, vfl, q, 8)
    mq.self_nutrition(meta, prod, q, 8, rng)
    mq.off_nutrition(meta, off, q, 4, rng)
    mq.ingredients(meta, off, vfl, prod, q, 2, 4, 4)
    mq.general(meta, vfl, prod, q, 5, 0)
    items = [it for it in q.items if it["evidence_ids"]]
    for i, it in enumerate(items, 1):
        it["qid"] = f"M{i:03d}"
        it["type"] = it["type"].replace("answerable_", "nometa_")
        it["no_metadata"] = True
    mq.autocheck(meta, items)
    for it in items:  # ở nhóm này "xem" nghĩa là OCR hiện tại chưa đọc được -> vẫn giữ, người duyệt xem trên ảnh
        it["auto_note"] = ("OCR hiện tại đọc được đáp án" if it["auto_check"] == "ok"
                           else "OCR hiện tại KHÔNG đọc được (" + it["auto_note"] + ") — xem ảnh: đáp án có in trên nhãn không")
        it["auto_check"] = "xem"
    OUT.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    df = pd.DataFrame(items)
    print(f"{len(df)} câu -> {OUT.relative_to(ROOT)}  (trùng SP với bộ chính/dev: {len(set(df.product_id) & used)})")
    print(df.groupby(["type", "source"]).size().unstack(fill_value=0))
    print("OCR hiện tại đọc được đáp án:", int(df.auto_note.str.startswith("OCR hiện tại đọc được").sum()), "/", len(df))


if __name__ == "__main__":
    main()
