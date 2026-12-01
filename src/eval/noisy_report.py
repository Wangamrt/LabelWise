"""Báo cáo bộ câu hỏi thực tế: lọc / định tuyến đúng không, trả lời hay từ chối đúng không, theo từng loại câu.

    python -m src.eval.noisy_report [--runs-dir results/noisy_runs]   # -> <runs-dir>/noisy_table.csv, noisy_by_intent.csv

Chỉ số cho mỗi lần chạy:
  route_acc   ý định dự đoán == ý định đúng (chỉ có nghĩa khi bật guard; tắt guard thì mọi câu là "label")
  behave_acc  hành vi đúng: câu cần từ chối -> có từ chối; câu có đáp án -> trả lời đúng (answer_hit)
  answer_hit  trên câu có đáp án; false_refusal: câu có đáp án mà bị từ chối
  refuse_ok   trên câu cần từ chối (lạc đề, chèn lệnh, giá, sức khỏe, thiếu SP, ngoài kho, chào hỏi)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.eval.run_eval import score_row

ROOT = Path(__file__).resolve().parents[2]


def load(runs: Path) -> pd.DataFrame:
    qs = {}
    for f in ("questions_noisy_dev.jsonl", "questions_noisy_test.jsonl"):
        p = ROOT / "eval" / f
        if p.exists():
            qs.update({q["qid"]: q for q in (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x)})
    rows = []
    for f in sorted(runs.glob("*.jsonl")):
        for r in (json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()):
            q = qs.get(r["qid"])
            if not q:
                continue
            s = score_row(r, q)
            gold = q["intent_gold"]
            rows.append({"run": f.stem, "qid": r["qid"], "intent_gold": gold, "intent": r.get("intent", "label"),
                         "variant": q.get("variant"), "should_abstain": q["should_abstain"],
                         "abstained": r["abstained"], "hit": s["hit"],
                         "behave_ok": (r["abstained"] if q["should_abstain"] else s["hit"] == 1.0)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results/noisy_runs")
    runs = (ROOT / ap.parse_args().runs_dir).resolve()
    d = load(runs)
    if d.empty:
        print("chưa có lần chạy nào trong", runs)
        return
    d["route_ok"] = d.intent == d.intent_gold
    ans, ref = d[~d.should_abstain], d[d.should_abstain]
    table = pd.DataFrame({
        "n": d.groupby("run").size(),
        "route_acc": d.groupby("run").route_ok.mean(),
        "behave_acc": d.groupby("run").behave_ok.mean(),
        "answer_hit": ans.groupby("run").hit.mean(),
        "false_refusal": ans.groupby("run").abstained.mean(),
        "refuse_ok": ref.groupby("run").abstained.mean(),
    }).reset_index()
    by_intent = d.pivot_table(index="intent_gold", columns="run", values="behave_ok", aggfunc="mean")
    by_route = d.pivot_table(index="intent_gold", columns="run", values="route_ok", aggfunc="mean")
    table.to_csv(runs / "noisy_table.csv", index=False)
    pd.concat({"behave_ok": by_intent, "route_ok": by_route}, axis=1).to_csv(runs / "noisy_by_intent.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(3).to_string(index=False))
        print("\nHành vi đúng theo loại câu:\n", by_intent.round(2).to_string())
        print("\nĐịnh tuyến đúng theo loại câu:\n", by_route.round(2).to_string())
        bad = d[~d.behave_ok & d.run.str.contains("guard")]
        if len(bad):
            print("\nCâu sai (lần chạy có guard):")
            print(bad[["run", "qid", "intent_gold", "intent", "variant", "abstained", "hit"]].to_string(index=False))


if __name__ == "__main__":
    main()
