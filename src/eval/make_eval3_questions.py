"""Bộ đánh giá MỚI eval3 (eval/questions_eval3_draft.jsonl, qid K…), làm sau khi đã chốt cấu hình cuối (vòng 2).

Cùng công thức với eval2 (make_round2_questions.py) nhưng seed khác và loại MỌI sản phẩm đã có trong bất kỳ bộ câu hỏi
nào (kể cả dev2, eval2). Ảnh tự chụp đã dùng hết nên eval3 chỉ có SP từ OFF và ViFoodLabel.
Quy trình: sinh nháp -> duyệt tay (review_questions --set eval3) -> chạy MỘT lần B1, B5 vòng 2, Oracle vòng 2
(scripts/eval3_official.sh) -> báo cáo kết quả dù cao hay thấp. Không chỉnh hệ thống theo eval3.

    python -m src.eval.make_eval3_questions
    python -m src.eval.review_questions export --set eval3   (duyệt)  ->  import --set eval3
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

import src.eval.make_questions as mq
from src.eval.make_round2_questions import write

ROOT = Path(__file__).resolve().parents[2]
FAKE_EVAL3 = [("vi", "Nước ngọt Mirinda vị sầu riêng có bao nhiêu đường trên 100 ml?"),
              ("en", "How much fat is in Lay's bánh xèo flavour chips per 100 g?"),
              ("vi", "Sữa đặc Ông Thọ vị matcha có chứa gluten không?"),
              ("en", "What is the energy of Milo banana flavour per 100 ml?"),
              ("vi", "Mì Omachi vị phở cuốn có bao nhiêu natri?"),
              ("en", "Does KitKat durian flavour contain soy?")]


def all_used() -> set:
    used = set()
    for f in (ROOT / "eval").glob("questions*.jsonl"):
        if f.name.startswith("questions_eval3"):
            continue
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                used.add(json.loads(x).get("product_id"))
    return used - {None}


def main() -> None:
    meta = pd.read_parquet(mq.META)
    off0 = pd.read_parquet(ROOT / "data" / "processed" / "off_clean.parquet")
    vfl0 = pd.read_parquet(ROOT / "data" / "processed" / "vifoodlabel.parquet")
    prod0 = pd.read_csv(ROOT / "data" / "raw" / "self" / "products_self.csv", dtype={"product_id": str})
    used = all_used()
    off = off0[off0.product_name.map(mq.latin_name) & ~off0.product_id.isin(used)]
    vfl = vfl0[vfl0.product_name.notna() & vfl0.product_name.map(mq.latin_name) & ~("VFL-" + vfl0.vfl_id).isin(used)]
    prod = prod0[~prod0.product_id.isin(used)]
    print("SP còn trống: OFF", len(off), "| VFL", len(vfl), "| tự chụp", len(prod))

    mq.SEED = 999003
    rng = random.Random(mq.SEED)
    q = mq.Q()
    mq.off_nutrition(meta, off, q, 14, rng)
    mq.vfl_nutrition(meta, vfl, q, 12)
    mq.ingredients(meta, off, vfl, prod, q, 10, 10, 0)
    mq.general(meta, vfl, prod, q, 12, 0)
    mq.visual(meta[~meta.product_id.isin(used)], q, 8)
    mq.noisy(meta, off, prod, q)
    for lang, text in FAKE_EVAL3:
        q.add(question=text, lang=lang, type="unanswerable_not_in_kb", answer="", evidence_ids=[], product_id=None,
              should_abstain=True, source="viết tay", how="hãng thật, vị bịa — kiểm tra kho không có đúng SP/vị này")
    ev3 = [it for it in q.items if it["evidence_ids"] or it["should_abstain"]]
    mq.autocheck(meta, ev3)
    write(ev3, "questions_eval3_draft.jsonl", "K")
    print("trùng SP với các bộ cũ:", len({it.get("product_id") for it in ev3} & used))


if __name__ == "__main__":
    main()
