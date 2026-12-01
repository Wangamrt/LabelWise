"""Bộ câu hỏi DEV để thử cải tiến pipeline mà không chạm vào bộ đánh giá (tránh học trên đề thi).

    python -m src.eval.make_dev_questions        # -> eval/questions_dev.jsonl
    python -m src.eval.run_eval B5 --questions eval/questions_dev.jsonl --tag dev_B5

Cùng bộ sinh với make_questions nhưng seed khác, LOẠI mọi sản phẩm có trong bộ đánh giá, và chỉ giữ câu có
đáp án đã được tự kiểm tra khớp OCR (auto_check = ok) cùng câu ngoài phạm vi — đáp án đủ tin cậy để so sánh
tương đối giữa các biến thể mà không cần duyệt tay.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

import src.eval.make_questions as mq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval" / "questions_dev.jsonl"


def main() -> None:
    eval_pids = set()
    for f in ("questions_draft.jsonl", "questions.jsonl"):
        p = ROOT / "eval" / f
        if p.exists():
            eval_pids |= {json.loads(x).get("product_id") for x in p.read_text(encoding="utf-8").splitlines()
                          if x.strip()}
    mq.SEED = 1234
    rng = random.Random(mq.SEED)
    meta = pd.read_parquet(mq.META)
    off = pd.read_parquet(ROOT / "data" / "processed" / "off_clean.parquet")
    vfl = pd.read_parquet(ROOT / "data" / "processed" / "vifoodlabel.parquet")
    prod = pd.read_csv(ROOT / "data" / "raw" / "self" / "products_self.csv", dtype={"product_id": str})
    off = off[off.product_name.map(mq.latin_name) & ~off.product_id.isin(eval_pids)]
    vfl = vfl[vfl.product_name.notna() & vfl.product_name.map(mq.latin_name)
              & ~("VFL-" + vfl.vfl_id).isin(eval_pids)]
    prod = prod[~prod.product_id.isin(eval_pids)]
    q = mq.Q()
    mq.off_nutrition(meta, off, q, 16, rng)
    mq.vfl_nutrition(meta, vfl, q, 10)
    mq.self_nutrition(meta, prod, q, 10, rng)
    mq.ingredients(meta, off, vfl, prod, q, 10, 8, 6)
    mq.general(meta, vfl, prod, q, 10, 6)
    mq.unanswerable(meta, off, prod, q, rng)
    mq.noisy(meta, off, prod, q)
    for i, it in enumerate(q.items, 1):
        it["qid"] = f"D{i:03d}"
    mq.autocheck(meta, q.items)
    keep = [it for it in q.items if it["type"] == "unanswerable_out_of_scope"
            or (not it["should_abstain"] and it["auto_check"] == "ok")]
    OUT.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in keep), encoding="utf-8")
    df = pd.DataFrame(keep)
    overlap = set(df.product_id.dropna()) & eval_pids
    print(f"{len(df)} câu dev -> {OUT.relative_to(ROOT)}  (trùng sản phẩm với bộ đánh giá: {len(overlap)})")
    print(df.groupby(["type", "lang"]).size().unstack(fill_value=0))
    print(df.source.value_counts().to_dict())


if __name__ == "__main__":
    main()
