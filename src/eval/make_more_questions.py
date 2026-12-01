"""Đợt câu hỏi bổ sung thứ hai (01/12 chiều), nhắm vào chỗ khoảng tin cậy rộng nhất:
  (1) nhóm KHÔNG metadata (35 câu, CI ±15) -> thêm ~35 câu: eval/questions_nometa_extra_draft.jsonl (qid MX…)
  (2) các loại câu khó của bộ chính (bao bì, giả định sai, SP tương tự, mâu thuẫn, SP không có trong kho):
      eval/questions_extra2_draft.jsonl (qid F…)

    python -m src.eval.make_more_questions
    python -m src.eval.review_questions export --set nometa_extra   /   --set extra2
    python -m src.eval.review_questions import --set nometa_extra   /   --set extra2

Chỉ dùng SP chưa xuất hiện trong bất kỳ bộ câu hỏi nào. Câu không-metadata: đáp án lấy từ nguồn đọc trên nhãn,
không lọc theo OCR; người duyệt xác nhận đáp án nhìn thấy trên ảnh.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

import src.eval.make_questions as mq

ROOT = Path(__file__).resolve().parents[2]

# SP "hãng thật, vị bịa" cho câu không có trong kho — kiểm tra lại bằng so khớp mờ với kho trước khi ghi
FAKE = [("vi", "Coca-Cola vị đào có bao nhiêu đường trên 100 ml?"),
        ("en", "How much sugar is in Pocky durian flavour per 100 g?"),
        ("vi", "Milo vị bạc hà có chứa sữa không?"),
        ("en", "What is the energy of Vinamilk dragon fruit yogurt per 100 g?"),
        ("vi", "Snack Oishi vị kem dâu có bao nhiêu chất béo?"),
        ("en", "Does Nescafé coconut latte contain milk?")]


def used_pids() -> set:
    used = set()
    for f in (ROOT / "eval").glob("questions*.jsonl"):
        if f.name.startswith(("questions_extra2", "questions_nometa_extra")):
            continue
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                used.add(json.loads(x).get("product_id"))
    return used - {None}


def write(items: list[dict], name: str) -> None:
    out = ROOT / "eval" / name
    out.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    df = pd.DataFrame(items)
    print(f"{len(df)} câu -> {out.relative_to(ROOT)}")
    print("   ", df.groupby("type").size().to_dict(), "| auto_check:", df.auto_check.value_counts().to_dict())


def main() -> None:
    from rapidfuzz import fuzz, process
    used = used_pids()
    meta = pd.read_parquet(mq.META)
    off0 = pd.read_parquet(ROOT / "data" / "processed" / "off_clean.parquet")
    vfl0 = pd.read_parquet(ROOT / "data" / "processed" / "vifoodlabel.parquet")
    prod0 = pd.read_csv(ROOT / "data" / "raw" / "self" / "products_self.csv", dtype={"product_id": str})

    def pools(excl: set):
        off = off0[off0.product_name.map(mq.latin_name) & ~off0.product_id.isin(excl)]
        vfl = vfl0[vfl0.product_name.notna() & vfl0.product_name.map(mq.latin_name)
                   & ~("VFL-" + vfl0.vfl_id).isin(excl)]
        prod = prod0[~prod0.product_id.isin(excl)]
        return off, vfl, prod

    # (1) không metadata
    mq.SEED = 31337
    rng = random.Random(mq.SEED)
    off, vfl, prod = pools(used)
    q = mq.Q()
    mq.vfl_nutrition(meta, vfl, q, 12)
    mq.self_nutrition(meta, prod, q, 6, rng)
    mq.off_nutrition(meta, off, q, 6, rng)
    mq.ingredients(meta, off, vfl, prod, q, 2, 5, 2)
    mq.general(meta, vfl, prod, q, 6, 0)
    nm = [it for it in q.items if it["evidence_ids"]]
    for i, it in enumerate(nm, 1):
        it.update(qid=f"MX{i:03d}", type=it["type"].replace("answerable_", "nometa_"), no_metadata=True)
    mq.autocheck(meta, nm)
    for it in nm:
        it["auto_note"] = ("OCR hiện tại đọc được đáp án" if it["auto_check"] == "ok"
                           else "OCR hiện tại KHÔNG đọc được (" + it["auto_note"] + ") — xem ảnh: đáp án có in trên nhãn không")
        it["auto_check"] = "xem"
    write(nm, "questions_nometa_extra_draft.jsonl")

    # (2) loại câu khó cho bộ chính — loại cả SP vừa dùng ở (1)
    mq.SEED = 4242
    used2 = used | {it["product_id"] for it in nm}
    off, vfl, prod = pools(used2)
    q = mq.Q()
    mq.visual(meta[~meta.product_id.isin(used2)], q, 8)
    mq.noisy(meta, off, prod, q)
    labels = (meta.product_name.fillna("") + " " + meta.brand.fillna("")).drop_duplicates().tolist()
    for lang, text in FAKE:
        best = process.extractOne(text, labels, scorer=fuzz.token_set_ratio)
        q.add(question=text, lang=lang, type="unanswerable_not_in_kb", answer="", evidence_ids=[], product_id=None,
              should_abstain=True, source="viết tay", how=f"hãng thật, vị bịa; SP gần nhất trong kho: {best[0][:60]}")
    ex = [it for it in q.items if it["evidence_ids"] or it["should_abstain"]]
    for i, it in enumerate(ex, 1):
        it["qid"] = f"F{i:03d}"
    mq.autocheck(meta, ex)
    write(ex, "questions_extra2_draft.jsonl")
    print("trùng SP với các bộ khác:", len(({it['product_id'] for it in nm + ex} - {None}) & used))


if __name__ == "__main__":
    main()
