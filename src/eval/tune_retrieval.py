"""Chọn trọng số retrieval/rerank trên TẬP DEV riêng (không dùng bộ câu hỏi đánh giá, tránh học trên đề thi).

    python -m src.eval.tune_retrieval            # -> results/tune_retrieval.csv + in cấu hình tốt nhất

Tập dev: 200 câu hỏi theo mẫu (vi/en, dinh dưỡng/thành phần/chung) về sản phẩm ngẫu nhiên KHÔNG có trong
eval/questions*.jsonl; nhãn đúng = product_id. Chỉ chạy retrieval + rerank (không LLM), điểm từng nguồn
được tính một lần rồi tổ hợp trọng số offline.
"""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.rag import Config, Pipeline, _minmax

ROOT = Path(__file__).resolve().parents[2]
SEED = 7
TEMPL = [("vi", "{n} có bao nhiêu đường trên 100 g?"), ("en", "How much protein does {n} contain?"),
         ("vi", "Thành phần của {n} gồm những gì?"), ("en", "Does {n} contain milk?"),
         ("vi", "{n} có bao nhiêu năng lượng?"), ("en", "Who makes {n}?"),
         ("vi", "{n} có chứa gluten không?"), ("en", "What is the sodium content of {n}?")]


def dev_queries(pipe: Pipeline, n: int = 200) -> list[dict]:
    used = set()
    for f in ("questions_draft.jsonl", "questions.jsonl"):
        p = ROOT / "eval" / f
        if p.exists():
            used |= {json.loads(x).get("product_id") for x in p.read_text(encoding="utf-8").splitlines() if x.strip()}
    prods = pipe.meta.drop_duplicates("product_id")
    prods = prods[prods.product_name.notna() & ~prods.product_id.isin(used)]
    # cân bằng theo nguồn để tiếng Việt (ViFoodLabel, tự chụp, OFF-VN) không bị OFF-INTL lấn át
    per = n // prods.source.nunique()
    pick = pd.concat([g.sample(min(per, len(g)), random_state=SEED) for _, g in prods.groupby("source")])
    rng = random.Random(SEED)
    out = []
    for r in pick.itertuples():
        lang, t = rng.choice(TEMPL)
        out.append({"q": t.format(n=r.product_name.strip()), "lang": lang, "pid": r.product_id, "source": r.source})
    return out


def main() -> None:
    cache = ROOT / "cache" / "tune_retrieval_scores.parquet"
    if cache.exists():
        grid(pd.read_parquet(cache))
        return
    pipe = Pipeline()
    qs = dev_queries(pipe)
    cfg = Config(top_n=20, w_clip=0.5, w_text=0.5)
    rows = []
    for k, d in enumerate(qs):
        q_en = pipe.translate(d["q"]) if d["lang"] == "vi" else d["q"]
        prod = pipe.retrieve(d["q"], q_en, cfg, [])
        prod = prod.copy()
        # chấm rerank cho mọi ứng viên của hợp Top-N (tối đa 40 SP) để tổ hợp trọng số offline
        prod = prod.head(40)
        prod["itm"] = pipe.itm(q_en, [pipe.rep_image(p).image_path for p in prod.product_id])
        prod["ce"] = pipe.cross_encoder(d["q"], [pipe.product_text(p) for p in prod.product_id])
        prod["qi"], prod["gold"] = k, prod.product_id == d["pid"]
        prod["source"] = d["source"]
        rows.append(prod)
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(qs)}", flush=True)
    allp = pd.concat(rows, ignore_index=True)
    allp.to_parquet(cache, index=False)
    grid(allp)


def grid(allp: pd.DataFrame) -> None:
    res = []
    grid_ret = [(1.0, 0.0), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.2, 0.8), (0.0, 1.0)]  # (w_clip, w_text)
    grid_rr = [(1, 0, 0), (0.6, 0.4, 0), (0.6, 0, 0.4), (0.4, 0.2, 0.4), (0.5, 0.1, 0.4), (0.3, 0.1, 0.6),
               (0.2, 0.2, 0.6), (0.5, 0.5, 0)]                                                    # (w_ret, w_itm, w_ce)
    for (wc, wt), (wr, wi, we) in itertools.product(grid_ret, grid_rr):
        ranks = []
        for qi, g in allp.groupby("qi"):
            ret = wc * _minmax(g["clip"].to_numpy()) + wt * _minmax(g["text"].to_numpy())
            # như pipeline: rerank Top-12 theo retrieval
            top = g.assign(ret=ret).sort_values("ret", ascending=False).head(12)
            final = (wr * _minmax(top.ret.to_numpy()) + wi * _minmax(top.itm.to_numpy())
                     + we * _minmax(top.ce.to_numpy()))
            order = top.assign(final=final).sort_values("final", ascending=False).gold.to_numpy()
            ranks.append(int(np.argmax(order)) + 1 if order.any() else 99)
        r = np.array(ranks)
        res.append({"w_clip": wc, "w_text": wt, "w_ret": wr, "w_itm": wi, "w_ce": we,
                    "R@1": (r == 1).mean(), "R@3": (r <= 3).mean(), "R@5": (r <= 5).mean(),
                    "MRR": np.where(r < 99, 1 / r, 0).mean()})
    df = pd.DataFrame(res).sort_values(["MRR", "R@1"], ascending=False)
    df.to_csv(ROOT / "results" / "tune_retrieval.csv", index=False)
    print(df.head(12).round(3).to_string(index=False))
    print("\ncận trên (gold nằm trong ứng viên):", round(allp.groupby("qi").gold.any().mean(), 3))


if __name__ == "__main__":
    main()
