"""Bộ câu hỏi cho VÒNG 2 (sau khi đã thấy kết quả chính thức vòng 1 — báo cáo theo cách A, kèm bộ đánh giá mới):
  dev2  (eval/questions_dev2_draft.jsonl, qid G…): câu BAO BÌ + MÂU THUẪN METADATA + giả định sai — bộ dev cũ không có
        các loại này (chúng luôn cần duyệt tay nên bị loại khỏi dev) -> dùng để thử VLM đọc bao bì và kiểm tra mâu thuẫn
        bằng số VLM.
  eval2 (eval/questions_eval2_draft.jsonl, qid H…): bộ đánh giá MỚI, cân bằng các loại câu, chỉ để báo cáo vòng 2.

    python -m src.eval.make_round2_questions
    python -m src.eval.review_questions export --set dev2   /  --set eval2   (duyệt)  ->  import --set dev2 / eval2

Chỉ dùng SP chưa xuất hiện trong bất kỳ bộ câu hỏi nào; dev2 và eval2 không trùng SP với nhau.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

import src.eval.make_questions as mq

ROOT = Path(__file__).resolve().parents[2]
FAKE_EVAL2 = [("vi", "Sữa chua uống Yakult vị xoài có bao nhiêu đường trên 100 ml?"),
              ("en", "How much protein is in Hảo Hảo chicken pho flavour noodles per 100 g?"),
              ("vi", "Bánh Chocopie vị trà sữa trân châu có chứa trứng không?"),
              ("en", "What is the sodium content of Pringles pho flavour per 100 g?"),
              ("vi", "Pepsi vị chanh dây có bao nhiêu năng lượng?"),
              ("en", "Does Oreo matcha flavour contain milk?")]


def used_pids() -> set:
    used = set()
    for f in (ROOT / "eval").glob("questions*.jsonl"):
        if f.name.startswith(("questions_dev2", "questions_eval2")):
            continue
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                used.add(json.loads(x).get("product_id"))
    return used - {None}


def write(items: list[dict], name: str, prefix: str) -> None:
    for i, it in enumerate(items, 1):
        it["qid"] = f"{prefix}{i:03d}"
    out = ROOT / "eval" / name
    out.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    df = pd.DataFrame(items)
    print(f"{len(df)} câu -> {out.relative_to(ROOT)}")
    print("   ", df.groupby("type").size().to_dict(), "| auto_check:", df.auto_check.value_counts().to_dict())


def main() -> None:
    meta = pd.read_parquet(mq.META)
    off0 = pd.read_parquet(ROOT / "data" / "processed" / "off_clean.parquet")
    vfl0 = pd.read_parquet(ROOT / "data" / "processed" / "vifoodlabel.parquet")
    prod0 = pd.read_csv(ROOT / "data" / "raw" / "self" / "products_self.csv", dtype={"product_id": str})

    def pools(excl: set):
        return (off0[off0.product_name.map(mq.latin_name) & ~off0.product_id.isin(excl)],
                vfl0[vfl0.product_name.notna() & vfl0.product_name.map(mq.latin_name)
                     & ~("VFL-" + vfl0.vfl_id).isin(excl)],
                prod0[~prod0.product_id.isin(excl)])

    used = used_pids()
    # dev2
    mq.SEED = 777001
    off, vfl, prod = pools(used)
    q = mq.Q()
    mq.visual(meta[~meta.product_id.isin(used)], q, 12)
    mq.noisy(meta, off, prod, q)
    dev2 = [it for it in q.items if it["evidence_ids"] or it["should_abstain"]]
    mq.autocheck(meta, dev2)
    write(dev2, "questions_dev2_draft.jsonl", "G")

    # eval2 (loại cả SP của dev2)
    used2 = used | {it.get("product_id") for it in dev2}
    mq.SEED = 888002
    rng = random.Random(mq.SEED)
    off, vfl, prod = pools(used2)
    q = mq.Q()
    mq.off_nutrition(meta, off, q, 12, rng)
    mq.vfl_nutrition(meta, vfl, q, 10)
    mq.self_nutrition(meta, prod, q, 4, rng)
    mq.ingredients(meta, off, vfl, prod, q, 8, 8, 2)
    mq.general(meta, vfl, prod, q, 10, 2)
    mq.visual(meta[~meta.product_id.isin(used2)], q, 8)
    mq.noisy(meta, off, prod, q)
    for lang, text in FAKE_EVAL2:
        q.add(question=text, lang=lang, type="unanswerable_not_in_kb", answer="", evidence_ids=[], product_id=None,
              should_abstain=True, source="viết tay", how="hãng thật, vị bịa — kiểm tra kho không có đúng SP/vị này")
    ev2 = [it for it in q.items if it["evidence_ids"] or it["should_abstain"]]
    mq.autocheck(meta, ev2)
    write(ev2, "questions_eval2_draft.jsonl", "H")
    both = {it.get("product_id") for it in dev2 + ev2} - {None}
    print("trùng SP với các bộ cũ:", len(both & used), "| dev2 ∩ eval2:",
          len({it.get('product_id') for it in dev2} & {it.get('product_id') for it in ev2} - {None}))


if __name__ == "__main__":
    main()
