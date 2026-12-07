"""Đợt câu hỏi BỔ SUNG cho bộ đánh giá chính (01/12): thu hẹp khoảng tin cậy (bộ chính ~80 câu có đáp án -> ±8 điểm).

    python -m src.eval.make_extra_questions                    # -> eval/questions_extra_draft.jsonl
    python -m src.eval.review_questions export --set extra     # -> eval/questions_extra_review.xlsx (duyệt tay)
    python -m src.eval.review_questions import --set extra     # -> eval/questions_extra.jsonl (gộp vào bộ chính)

Cùng bộ sinh và cùng nguồn đáp án đã kiểm chứng như make_questions, seed khác, CHỈ dùng sản phẩm chưa xuất hiện trong
bất kỳ bộ câu hỏi nào (chính, dev, không-metadata, thực tế). Nghiêng về câu có đáp án (dinh dưỡng, thành phần,
thông tin chung) vì đó là nơi khoảng tin cậy rộng nhất. qid E001…
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

import src.eval.make_questions as mq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval" / "questions_extra_draft.jsonl"


def used_pids() -> set:
    used = set()
    for f in (ROOT / "eval").glob("questions*.jsonl"):
        if f.name.startswith("questions_extra"):
            continue
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                used.add(json.loads(x).get("product_id"))
    return used - {None}


def main() -> None:
    used = used_pids()
    mq.SEED = 2024
    rng = random.Random(mq.SEED)
    meta = pd.read_parquet(mq.META)
    off = pd.read_parquet(ROOT / "data" / "processed" / "off_clean.parquet")
    vfl = pd.read_parquet(ROOT / "data" / "processed" / "vifoodlabel.parquet")
    prod = pd.read_csv(ROOT / "data" / "raw" / "self" / "products_self.csv", dtype={"product_id": str})
    off = off[off.product_name.map(mq.latin_name) & ~off.product_id.isin(used)]
    vfl = vfl[vfl.product_name.notna() & vfl.product_name.map(mq.latin_name) & ~("VFL-" + vfl.vfl_id).isin(used)]
    prod = prod[~prod.product_id.isin(used)]
    q = mq.Q()
    mq.off_nutrition(meta, off, q, 22, rng)
    mq.vfl_nutrition(meta, vfl, q, 18)
    mq.self_nutrition(meta, prod, q, 8, rng)
    mq.ingredients(meta, off, vfl, prod, q, 12, 12, 6)
    mq.general(meta, vfl, prod, q, 12, 6)
    mq.noisy(meta, off, prod, q)  # giả định sai / SP tương tự / mâu thuẫn metadata — trên SP chưa dùng
    items = [it for it in q.items if it["evidence_ids"]]
    for i, it in enumerate(items, 1):
        it["qid"] = f"E{i:03d}"
    mq.autocheck(meta, items)
    OUT.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    df = pd.DataFrame(items)
    print(f"{len(df)} câu -> {OUT.relative_to(ROOT)}  (trùng SP với các bộ khác: {len(set(df.product_id) & used)})")
    print(df.groupby(["type", "source"]).size().unstack(fill_value=0))
    print("auto_check:", df.auto_check.value_counts().to_dict())


if __name__ == "__main__":
    main()
