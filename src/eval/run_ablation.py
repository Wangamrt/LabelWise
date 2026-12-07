"""Ablation trên nền B5 (đề cương 5.2): mỗi lần đổi một biến.

    python -m src.eval.run_ablation            # chạy mọi ablation chưa có trong results/runs/
    python -m src.eval.run_ablation --only A3 A7
    python -m src.eval.run_ablation --sweep    # A10: quét ngưỡng từ chối trên lần chạy A10_base

A3–A6 chỉ đo retrieval nên chạy với retrieval_only=True (không gọi LLM, nhanh).
A1 (đổi bộ OCR cho cả kho) cần OCR lại toàn kho: ở đây so "không OCR" với EasyOCR; CER từng bộ xem
results/ocr_cer.csv. A13 (chất lượng ảnh) là phân tích theo nhóm trên lần chạy B5, không chạy lại.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.run_eval import RUNS, run, summarize
from src.pipeline.registry import REGISTRY

ROOT = Path(__file__).resolve().parents[2]
R = dict(retrieval_only=True)

ABLATIONS = {
    "A1": {"A1_no_ocr": dict(use_ocr=False)},
    "A2": {"A2_images_only": dict(use_metadata=False),
           "A2_metadata_only": dict(use_ocr=False, use_caption=False, use_vqa=False)},
    "A3": {"A3_clip_only": dict(use_text=False, w_clip=1.0, w_text=0.0, **R),
           "A3_text_only": dict(use_clip=False, w_clip=0.0, w_text=1.0, **R),
           "A3_hybrid": dict(**R)},
    "A4": {f"A4_topn{n}": dict(top_n=n, **R) for n in (10, 20, 50)},
    "A5": {f"A5_ret{a}_itm{b}": dict(w_ret=a, w_itm=b, use_ce=False, **R)
           for a, b in ((1.0, 0.0), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7))},
    "A6": {"A6_no_ce": dict(use_ce=False, **R), "A6_ce": dict(**R)},
    "A7": {f"A7_k{k}": dict(top_k=k) for k in (1, 3, 5)},
    "A8": {"A8_plain_prompt": dict(strict_prompt=False)},
    "A9": {"A9_no_postcheck": dict(postcheck=False)},
    "A10": {"A10_base": dict(abstain_threshold=0.0)},
    "A11": {"A11_flan_t5_base": dict(llm="flan-t5-base"), "A11_flan_t5_large": dict(llm="flan-t5-large"),
            "A11_qwen2.5_3b": dict(llm="qwen2.5-3b")},
    "A12": {"A12_no_translate": dict(translate=False)},
    # bổ sung ngoài đề cương: bước trích sẵn giá trị đúng chất được hỏi
    "A14": {"A14_no_key_facts": dict(key_facts=False)},
    "A15": {"A15_no_name_match": dict(use_name=False)},
    # các bước thêm sau phân tích lỗi trên dev (01/12): tắt từng bước để đo đóng góp trên bộ chính thức
    "A16": {"A16_no_fact_answer": dict(fact_answer=False)},
    "A17": {"A17_no_name_cands": dict(name_cands=0)},
    "A18": {"A18_no_name_rescue": dict(name_rescue=False)},
    "A19": {"A19_no_guard": dict(guard=False)},
}


def sweep() -> pd.DataFrame:
    """A10: từ lần chạy ngưỡng 0, mô phỏng từ chối khi conf top-1 < t (các lý do từ chối khác giữ nguyên)."""
    import src.eval.run_eval as E
    d = pd.read_json(RUNS / "A10_base.jsonl", lines=True)
    qm = {q["qid"]: q for q in E._read_questions()}
    d = d[d.qid.isin(qm)].copy()
    d["hit"] = [E.score_row(r, qm[r["qid"]])["hit"] for r in d.to_dict("records")]  # chấm lại bằng bộ chấm hiện tại
    rows = []
    for t in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
        low = d.conf.fillna(1.0) < t
        abst = d.abstained | low
        ans = ~d.should_abstain
        hit = d.hit.where(~low, 0.0)
        rows.append({"threshold": t,
                     "answer_hit": float(hit[ans].mean()),
                     "abst_acc": float((abst == d.should_abstain).mean()),
                     "abst_P": float((abst & d.should_abstain).sum() / max(1, abst.sum())),
                     "abst_R": float((abst & d.should_abstain).sum() / max(1, d.should_abstain.sum())),
                     "answered": float((~abst).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "a10_threshold.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--force", action="store_true", help="chạy lại cả ablation đã có")
    a = ap.parse_args()
    if not a.sweep:
        for aid, runs in ABLATIONS.items():
            if a.only and aid not in a.only:
                continue
            for tag, kw in runs.items():
                if (RUNS / f"{tag}.jsonl").exists() and not a.force:
                    continue
                print(f"== {tag} {kw}", flush=True)
                REGISTRY.unload()  # giải phóng VRAM trước mỗi cấu hình (Qwen 3B cần ~6 GB)
                # Qwen 3B (~6,5 GB) + mô hình phụ (~2,5 GB) vượt 8 GB VRAM -> chạy mô hình phụ trên CPU
                # trong lần này, giữ GPU cho LLM (latency của lần chạy này vì thế không so trực tiếp được)
                aux = ("clip", "e5", "translator", "blip_itm", "blip_vqa", "cross_encoder")
                big = kw.get("llm") == "qwen2.5-3b"
                for n in aux:
                    if big:
                        REGISTRY.specs[n]["device"] = "cpu"
                    else:
                        REGISTRY.specs[n].pop("device", None)
                run("B5", kw, tag, None)
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(summarize().round(3).to_string(index=False))
    if a.sweep or (RUNS / "A10_base.jsonl").exists():
        print(sweep().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
