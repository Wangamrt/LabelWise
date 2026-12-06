"""Gộp eval2 + eval3 (hai bộ đánh giá mới, duyệt tay trước khi chạy): tỷ lệ trả lời đúng và độ chính xác từ chối,
kèm khoảng tin cậy Wilson 95%. Chỉ đọc kết quả đã chạy, không chạy mô hình.

    python -m src.eval.eval23_combined   ->  results/eval23_combined.csv
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

import src.eval.run_eval as E

ROOT = Path(__file__).resolve().parents[2]
SETS = {"eval2": ("eval/questions_eval2.jsonl", "results/eval2_runs"),
        "eval3": ("eval/questions_eval3.jsonl", "results/eval3_runs")}
CONFIGS = ["B1", "B5_v1", "B5_r2", "Oracle_r2"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def rows(set_name: str, cfg: str) -> pd.DataFrame | None:
    qf, rd = SETS[set_name]
    f = ROOT / rd / f"{cfg}.jsonl"
    if not f.exists():
        return None
    qm = {q["qid"]: q for q in (json.loads(x) for x in (ROOT / qf).read_text(encoding="utf-8").splitlines() if x.strip())
          if q.get("review") != "drop"}
    d = pd.read_json(f, lines=True)
    d = d[d.qid.isin(qm)].copy()
    d["hit"] = [E.score_row(r, qm[r["qid"]])["hit"] for r in d.to_dict("records")]
    d["set"] = set_name
    return d


def main() -> None:
    out = []
    for cfg in CONFIGS:
        parts = {s: rows(s, cfg) for s in SETS}
        parts["eval2+eval3"] = pd.concat([p for p in parts.values() if p is not None]) if all(
            p is not None for p in parts.values()) else None
        for s, d in parts.items():
            if d is None:
                continue
            ans = d[~d.should_abstain.astype(bool)]
            k, n = int(ans.hit.sum()), len(ans)
            lo, hi = wilson(k, n)
            ab = (d.should_abstain.astype(bool) == d.abstained.astype(bool))
            out.append({"config": cfg, "set": s, "n": len(d), "n_answerable": n, "hit": k, "answer_hit": k / n,
                        "ci_lo": lo, "ci_hi": hi, "abst_acc": ab.mean()})
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "results" / "eval23_combined.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
