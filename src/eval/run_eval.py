"""Chạy bộ câu hỏi qua các cấu hình và tính metric (đề cương mục 4–5).

    python -m src.eval.run_eval B0 B1 B2 B3 B4 B5 Oracle      # bảng kết quả chính
    python -m src.eval.run_eval B5 --set llm=flan-t5-large --tag A11_flan_large   # ablation: đổi 1 biến
    python -m src.eval.run_eval --summarize                   # gộp results/runs/*.jsonl -> results/main_table.csv

Câu hỏi: eval/questions.jsonl (bản đã duyệt); chưa có thì dùng eval/questions_draft.jsonl và bỏ câu review=drop.
Mỗi lần chạy ghi results/runs/<tag>.jsonl (mỗi dòng một câu: dự đoán + metric) để chấm tay / phân tích lỗi.

Metric:
  Recall@1/5/10, MRR theo sản phẩm (product_id của evidence_ids), trước (pre) và sau rerank
  EM, token F1 (chuẩn hóa: chữ thường, bỏ dấu câu), numeric accuracy (mọi số trong đáp án có trong câu trả
  lời, sai số tương đối <= 1%), answer_hit (đáp án/alias nằm trong câu trả lời — hợp với câu trả lời dài)
  citation precision/recall so với evidence_ids; abstention accuracy, precision, recall
  latency p50/p95 toàn pipeline và từng bước; VRAM đỉnh
"""
from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
QFILE = ROOT / "eval" / "questions.jsonl"
QDRAFT = ROOT / "eval" / "questions_draft.jsonl"
RUNS = ROOT / "results" / "runs"


_QCACHE: list[dict] | None = None
QOVERRIDE: Path | None = None  # đặt bởi --questions


def load_questions() -> list[dict]:
    """Đọc một lần cho cả lần chạy: mọi cấu hình dùng đúng cùng một bộ câu hỏi dù file bị sửa giữa chừng."""
    global _QCACHE
    if _QCACHE is None:
        _QCACHE = _read_questions()
    return _QCACHE


QEXTRAS = [ROOT / "eval" / f for f in ("questions_extra.jsonl", "questions_extra2.jsonl")]  # đợt bổ sung đã duyệt


def _read_questions() -> list[dict]:
    files = [QOVERRIDE] if QOVERRIDE else [QFILE if QFILE.exists() else QDRAFT] + [f for f in QEXTRAS if f.exists()]
    qs = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [q for q in qs if q.get("review") != "drop"]


# ---------- chuẩn hóa & so khớp ----------

def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFC", (s or "").lower())
    s = re.sub(r"\[?img-\d{4}\]?", " ", s)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)  # 4,4 -> 4.4
    s = re.sub(r"[^\w\s.%]", " ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokens(s: str) -> list[str]:
    return norm_text(s).split()


def f1(pred: str, gold: str) -> float:
    p, g = tokens(pred), tokens(gold)
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def numbers(s: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", norm_text(s))]


def numeric_ok(pred: str, gold: str) -> bool | None:
    g = numbers(gold)
    if not g:
        return None
    p = numbers(pred)
    return all(any(abs(x - y) <= 0.01 * max(abs(y), 1e-9) for x in p) for y in g)


NEG = [r"^(no|không)\b", r"\bkhông (chứa|có|bao gồm|dùng)\b", r"\b(does not|doesn't|do not|don't|is not|isn't)\b",
       r"\bnot contain", r"\bfree (of|from)\b", r"\b\w+-free\b", r"\bwithout\b", r"\bchưa thấy\b"]
POS = [r"^(yes|có|đúng)\b", r"\b(contains?|chứa|có chứa|includes?)\b"]


def polarity(pred: str) -> int | None:
    """+1 khẳng định, -1 phủ định, None không rõ. Phủ định xét trước: "không chứa" có chữ "chứa"."""
    t = unicodedata.normalize("NFC", (pred or "").lower()).strip()
    t = re.sub(r"\[?img-\d{4}\]?", " ", t)
    if any(re.search(x, t) for x in NEG):
        return -1
    if any(re.search(x, t) for x in POS):
        return 1
    return None


def yesno_gold(gold: str) -> int | None:
    g = norm_text(gold)
    if g in ("yes", "có"):
        return 1
    if re.match(r"^(no|không)\b", g):
        return -1
    return None


SYN = [(r"\bviet ?nam\b|\bvietnam\b", "việt nam"), (r"\bcty\b", "công ty"), (r"\bcp\b", "cổ phần"),
       (r"\bctcp\b", "công ty cổ phần")]


def canon(s: str) -> str:
    """Chuẩn hóa để so khớp: từ đồng nghĩa hay gặp trong đáp án (Vietnam = Việt Nam, Cty = công ty, CP = cổ phần)."""
    s = norm_text(s)
    for pat, rep in SYN:
        s = re.sub(pat, rep, s)
    return s


def fold(s: str) -> str:
    """Bỏ dấu tiếng Việt (đ -> d)."""
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def answer_hit(pred: str, gold: str, aliases: list[str]) -> bool:
    # "đóng gói" là động từ (to package), không phải đáp án "gói": "được đóng gói trong chai" không khớp "gói"
    p = re.sub(r"đóng gói", " ", canon(pred))
    for a in [gold, *aliases]:
        a = canon(a)
        if a and re.search(rf"(?<![\w.]){re.escape(a)}(?!\w|\.\d)", p):
            return True
        # đáp án dài không có số (tên công ty): bỏ qua sai dấu của LLM ("Orion Vinà" = "Orion Vina");
        # chỉ áp cho >= 3 từ để không nhập nhằng từ ngắn khác dấu (gói / gối)
        if a and len(a.split()) >= 3 and not re.search(r"\d", a) and re.search(
                rf"(?<![\w.]){re.escape(fold(a))}(?!\w|\.\d)", fold(p)):
            return True
    # đáp án rất dài (nhà sản xuất kèm địa chỉ, nhiều công ty ghép lại): đúng khi nêu đúng thực thể đầu tiên
    if len(tokens(gold)) >= 10 and not re.search(r"\d", gold.split(",")[0]):
        head = canon(gold.split(",")[0])
        if len(head.split()) >= 2 and re.search(rf"(?<![\w.]){re.escape(head)}(?!\w|\.\d)", p):
            return True
    # đáp án dạng danh sách ("Bột mì, tôm, cá, sữa."): đúng khi có đủ mọi mục, không phụ thuộc dấu phẩy / "và" / gạch
    # đầu dòng; áp cho cả alias (vd bản tiếng Việt của đáp án tiếng Anh)
    for a in [gold, *aliases]:
        items = [x for x in (canon(x) for x in re.split(r"[,;]", a)) if x]
        if len(items) >= 2 and not re.search(r"\d", a) and all(
                re.search(rf"(?<![\w.]){re.escape(x)}(?!\w|\.\d)", p) for x in items):
            return True
    return False


# ---------- chạy ----------

def run(cfg_name: str, overrides: dict, tag: str, limit: int | None) -> Path:
    import torch

    from src.pipeline.rag import Pipeline, preset
    from src.pipeline.registry import REGISTRY
    pipe = Pipeline()
    qs = load_questions()[:limit] if limit else load_questions()
    meta = pipe.meta
    out = RUNS / f"{tag}.jsonl"
    RUNS.mkdir(parents=True, exist_ok=True)
    # khởi động (warm-up): nạp mô hình trước để latency không tính thời gian nạp
    pipe.answer("Coca-Cola có bao nhiêu đường trên 100 ml?",
                preset("B5" if cfg_name == "Oracle" else cfg_name, **overrides))
    pipe.answer("How much sugar is in Coca-Cola per 100 ml?",
                preset("B5" if cfg_name == "Oracle" else cfg_name, **overrides))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with out.open("w", encoding="utf-8") as f:
        for q in qs:
            kw = dict(overrides)
            if cfg_name == "Oracle":
                kw["oracle_ids"] = tuple(q["evidence_ids"])
            if q.get("no_metadata"):  # nhóm câu chỉ trả lời được từ ảnh nhãn
                kw["blind_pids"] = tuple(dict.fromkeys(meta.loc[q["evidence_ids"]].product_id))
            cfg = preset("B5" if cfg_name == "Oracle" and not q["evidence_ids"] else cfg_name, **kw)
            t = time.time()
            r = pipe.answer(q["question"], cfg, context=q.get("context_product"))
            ms = (time.time() - t) * 1000
            gold_pids = list(dict.fromkeys(meta.loc[q["evidence_ids"]].product_id)) if q["evidence_ids"] else []
            ranked = [p["product_id"] for p in r.products]
            row = {
                "qid": q["qid"], "config": tag, "type": q["type"], "lang": q["lang"], "source": q["source"],
                "question": q["question"], "gold": q["answer"], "gold_ids": q["evidence_ids"],
                "should_abstain": q["should_abstain"], "answer": r.answer, "raw_answer": r.raw_answer,
                "citations": r.citations, "llm_citations": r.llm_citations, "abstained": r.abstained,
                "reason": r.reason, "qtype_pred": r.qtype, "ranked": ranked[:10], "ranked_pre": r.products_pre[:10],
                "gold_pids": gold_pids, "evidence_ids": [e["img_id"] for e in r.evidence],
                "conflicts": r.conflicts, "ms": round(ms, 1),
                "conf": r.products[0].get("conf") if r.products else None, "intent": r.intent,
                "intent_gold": q.get("intent_gold"),
                "trace": [{k: v for k, v in s.items() if k in ("step", "ms")} for s in r.trace],
            }
            row.update(score_row(row, q))
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            f.flush()
            print(f"{q['qid']} {tag:>10} {ms:7.0f}ms abst={int(r.abstained)} hit={int(row['hit'])} | {r.answer[:70]!r}",
                  flush=True)
    peak = REGISTRY.vram_peak_mb()
    (RUNS / f"{tag}.vram").write_text(f"{peak:.0f}", encoding="utf-8")
    return out


_NAMEKEY: dict | None = None


def name_twins(pids: list[str]) -> set[str]:
    """SP trùng tên + hãng (sau chuẩn hóa) với các SP vàng — kho có 29 nhóm trùng (ViFoodLabel chụp cùng SP nhiều lần).
    Chỉ dùng cho chỉ số phụ R@1_name; R@1 chính vẫn so đúng product_id."""
    global _NAMEKEY
    if _NAMEKEY is None:
        m = pd.read_parquet(ROOT / "data" / "processed" / "metadata.parquet",
                            columns=["product_id", "product_name", "brand"]).drop_duplicates("product_id")

        def key(n, b):
            f = unicodedata.normalize("NFD", str(n or "").lower().replace("đ", "d"))
            f = re.sub(r"[^a-z0-9]+", " ", "".join(c for c in f if unicodedata.category(c) != "Mn")).strip()
            return f + "|" + str(b or "").split(",")[0].strip().lower() if f else None
        m["k"] = [key(n, b) for n, b in zip(m.product_name, m.brand)]
        _NAMEKEY = {"pid2k": dict(zip(m.product_id, m.k)),
                    "k2pids": m.dropna(subset=["k"]).groupby("k").product_id.apply(set).to_dict()}
    out = set(pids)
    for pid in pids:
        k = _NAMEKEY["pid2k"].get(pid)
        if k:
            out |= _NAMEKEY["k2pids"].get(k, set())
    return out


def rank_of(ranked: list[str], gold: list[str]) -> int | None:
    for i, p in enumerate(ranked):
        if p in gold:
            return i + 1
    return None


BASIS = re.compile(r"(?i)\b(trong|trên|tren|per|cho|for|in|mỗi|moi)\s+(mỗi\s+)?100\s*(g|gram|grams|ml)\b|/\s*100\s*(g|ml)\b")
PACK = {"can": ["lon", "can"], "bottle": ["chai", "bottle"], "box": ["hộp", "box", "carton"],
        "bag": ["gói", "túi", "bịch", "bag", "packet", "pack"], "jar": ["hũ", "jar"], "cup": ["ly", "cốc", "cup"]}


def pack_kinds(pred: str, question: str = "") -> set[str]:
    """Các loại bao bì được nhắc trong câu trả lời. Bỏ "đóng gói" (động từ) và các cụm 2 từ lấy từ tên SP trong câu
    hỏi (ngoài ngoặc liệt kê lựa chọn), vd "Ngũ cốc dinh dưỡng" không phải bao bì dạng cốc."""
    t = re.sub(r"đóng gói|packaged|packaging", " ", unicodedata.normalize("NFC", pred.lower()))
    qw = re.findall(r"\w+", re.sub(r"\(.*?\)", " ", unicodedata.normalize("NFC", question.lower())))
    for a, b in zip(qw, qw[1:]):
        t = re.sub(rf"(?<!\w){re.escape(a)}\s+{re.escape(b)}(?!\w)", " ", t)
    return {k for k, ws in PACK.items()
            if any(re.search(rf"(?<!\w){w}(?:e?s)?(?!\w)" if w.isascii() else rf"(?<!\w){w}(?!\w)", t) for w in ws)}


def score_row(row: dict, q: dict) -> dict:
    s = {}
    gold, ans = q["answer"], row["answer"]
    answerable = not q["should_abstain"]
    rk, rk_pre = rank_of(row["ranked"], row["gold_pids"]), rank_of(row["ranked_pre"], row["gold_pids"])
    s["rank"], s["rank_pre"] = rk, rk_pre
    s["rank_name"] = rank_of(row["ranked"], sorted(name_twins(row["gold_pids"]))) if row["gold_pids"] else None
    s["em"] = float(answerable and not row["abstained"] and norm_text(ans) == norm_text(gold))
    s["f1"] = f1(ans, gold) if answerable and not row["abstained"] else 0.0
    # bỏ cụm khẩu phần ("trong 100 g", "per 100 ml"): không phải giá trị được hỏi, tránh chấm đúng oan khi đáp án
    # trùng số khẩu phần (vd đáp án "100 g" chất béo / 100 g)
    ans_v = BASIS.sub(" ", ans)
    nk = numeric_ok(ans_v, gold) if answerable else None
    s["num_ok"] = None if nk is None else float(nk and not row["abstained"])
    yn = yesno_gold(gold)
    if q["type"] == "noisy_false_premise":
        # đúng khi bác bỏ giả định: mở đầu bằng "không/no", hoặc khẳng định là CÓ chứa chất đó
        t = unicodedata.normalize("NFC", ans.lower()).strip()
        ok = bool(re.match(r"^(no|không)\b", t)) or polarity(ans) == 1
    elif yn is not None:  # câu có/không: chấm theo chiều khẳng định/phủ định của câu trả lời
        ok = polarity(ans) == yn
    else:
        ok = answer_hit(ans_v, gold, q.get("answer_aliases", [])) or bool(nk)
        if q["type"] == "answerable_visual":
            pk, gk = pack_kinds(ans, q.get("question", "")), pack_kinds(gold)
            if len(gk) == 1 and pk == gk:
                ok = True  # cùng loại bao bì, khác ngôn ngữ / số nhiều ("chai nhựa" = "bottle", "bottles")
            if len(pk) >= 2:
                ok = False  # trả lời nước đôi giữa nhiều loại bao bì ("túi hoặc hộp") không tính là đúng
    s["hit"] = float(answerable and not row["abstained"] and ok)
    cited, gids = set(row["citations"]), set(q["evidence_ids"])
    s["cit_p"] = len(cited & gids) / len(cited) if cited and answerable else None
    s["cit_r"] = len(cited & gids) / len(gids) if gids and answerable else None
    # trích dẫn đúng sản phẩm (ảnh khác cùng sản phẩm vẫn là bằng chứng hợp lệ)
    return s


def summarize() -> pd.DataFrame:
    rows = []
    for f in sorted(RUNS.glob("*.jsonl")):
        d = pd.read_json(f, lines=True)
        if d.empty:
            continue
        qmap = {q["qid"]: q for q in _read_questions()}
        d = d[d.qid.isin(qmap)].copy()
        rescored = pd.DataFrame([score_row(r, qmap[r["qid"]]) for r in d.to_dict("records")], index=d.index)
        for c in rescored.columns:
            d[c] = rescored[c]
        ans = d[~d.should_abstain]
        has_gold = ans[ans.gold_pids.map(len) > 0]
        rr = lambda col, k: float(has_gold[col].map(lambda x: x is not None and not pd.isna(x) and x <= k).mean())
        mrr = lambda col: float(has_gold[col].map(lambda x: 0 if x is None or pd.isna(x) else 1 / x).mean())
        ab_t, ab_p = d.should_abstain.astype(bool), d.abstained.astype(bool)
        vram = (RUNS / f"{f.stem}.vram")
        rows.append({
            "config": f.stem, "n": len(d),
            "R@1": rr("rank", 1), "R@1_name": rr("rank_name", 1), "R@5": rr("rank", 5), "R@10": rr("rank", 10), "MRR": mrr("rank"),
            "R@5_pre": rr("rank_pre", 5), "MRR_pre": mrr("rank_pre"),
            "EM": ans.em.mean(), "F1": ans.f1.mean(), "num_acc": ans.num_ok.dropna().mean(),
            "answer_hit": ans.hit.mean(),
            "cit_P": ans.cit_p.dropna().mean() if ans.cit_p.notna().any() else np.nan,
            "cit_R": ans.cit_r.dropna().mean() if ans.cit_r.notna().any() else np.nan,
            "abst_acc": float((ab_t == ab_p).mean()),
            "abst_P": float((ab_t & ab_p).sum() / max(1, ab_p.sum())),
            "abst_R": float((ab_t & ab_p).sum() / max(1, ab_t.sum())),
            "lat_p50_ms": d.ms.quantile(0.5), "lat_p95_ms": d.ms.quantile(0.95),
            "vram_peak_mb": float(vram.read_text()) if vram.exists() else np.nan,
        })
    df = pd.DataFrame(rows)
    default = (ROOT / "results" / "runs").resolve()
    out = ROOT / "results" / "main_table.csv" if RUNS.resolve() == default else RUNS / "table.csv"
    df.to_csv(out, index=False)
    return df


def _parse_set(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        if v in ("true", "false", "True", "False"):
            v = v.lower() == "true"
        out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--set", nargs="*", help="ghi đè trường Config, vd llm=flan-t5-large top_k=1")
    ap.add_argument("--tag", default=None, help="tên lần chạy (mặc định = tên cấu hình)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--questions", default=None, help="file câu hỏi khác, vd eval/questions_dev.jsonl")
    ap.add_argument("--runs-dir", default=None, help="thư mục kết quả, vd results/dev_runs")
    ap.add_argument("--aux-cpu", action="store_true",
                    help="đặt mô hình phụ (CLIP, e5, dịch, BLIP, cross-encoder) lên CPU, nhường GPU cho LLM lớn")
    a = ap.parse_args()
    if a.aux_cpu:
        from src.pipeline.registry import REGISTRY
        for n in ("clip", "e5", "translator", "blip_itm", "blip_vqa", "cross_encoder"):
            REGISTRY.specs[n]["device"] = "cpu"
    global QOVERRIDE, RUNS
    if a.questions:
        QOVERRIDE = (ROOT / a.questions).resolve()
    if a.runs_dir:
        RUNS = (ROOT / a.runs_dir).resolve()
    for c in a.configs:
        run(c, _parse_set(a.set), a.tag or c, a.limit)
    if a.summarize or a.configs:
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(summarize().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
