"""Tổng hợp kết quả thành bảng + biểu đồ cho báo cáo.

    python -m src.eval.report      # -> results/summary.md, results/figures/*.png, results/error_cases.csv

Đọc: results/ocr_cer.csv, results/runs/*.jsonl, results/a10_threshold.csv, results/tune_retrieval.csv.
Phân loại lỗi tự động theo Oracle (đề cương 5.3): Oracle đúng mà B5 sai -> lỗi retrieval; cả hai sai ->
lỗi đọc/sinh (OCR, VQA, LLM); kèm từ chối nhầm / không từ chối khi cần. Phân loại thủ công >= 30 ca vẫn
cần người làm trên results/error_cases.csv.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import src.eval.run_eval as E  # noqa: E402
from src.eval.run_eval import RUNS, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FIG = RES / "figures"
# bảng màu tham chiếu (dataviz, nền sáng): slot 1 xanh, slot 2 cam; chữ dùng màu chữ, không dùng màu series
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MAIN = ["B0", "B1", "B2", "B3", "B4", "B5", "Oracle"]


def _style(ax, title: str, ylabel: str = ""):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(labels, values, title, path, ylabel="", fmt="{:.0%}", ymax=1.0, highlight=None):
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=160)
    colors = [BLUE if (highlight is None or l in highlight) else "#9dc8f7" for l in labels]
    b = ax.bar(labels, values, color=colors, width=0.6, edgecolor="white", linewidth=2)
    for rect, v in zip(b, values):
        if pd.notna(v):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + ymax * 0.015, fmt.format(v),
                    ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_ylim(0, ymax * 1.12)
    if "%" in fmt:
        from matplotlib.ticker import PercentFormatter
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if len(labels) > 7:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _style(ax, title, ylabel)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def lines(x, series: dict, title, path, xlabel=""):
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=160)
    for (name, y), c in zip(series.items(), (BLUE, ORANGE)):
        ax.plot(x, y, color=c, linewidth=2, marker="o", markersize=4, label=name)
        ax.annotate(name, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    _style(ax, title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def md(df: pd.DataFrame, cols=None, nd=3) -> str:
    d = df[cols] if cols else df
    return d.round(nd).to_markdown(index=False)


def load(tag: str) -> pd.DataFrame | None:
    """Một lần chạy, CHẤM LẠI bằng hàm chấm hiện tại (cột hit lưu trong file là của lúc chạy)."""
    f = RUNS / f"{tag}.jsonl"
    if not f.exists():
        return None
    d = pd.read_json(f, lines=True)
    qm = {q["qid"]: q for q in E._read_questions()}
    d = d[d.qid.isin(qm)].copy()
    s = pd.DataFrame([E.score_row(r, qm[r["qid"]]) for r in d.to_dict("records")], index=d.index)
    for c in s.columns:
        d[c] = s[c]
    return d


def other_table(qfile: str, runs: str) -> pd.DataFrame | None:
    """summarize() cho bộ câu hỏi / thư mục kết quả khác (dev, nhóm không-metadata), rồi trả lại như cũ."""
    p = ROOT / runs
    if not p.exists() or not any(p.glob("*.jsonl")):
        return None
    old = (E.QOVERRIDE, E.RUNS)
    E.QOVERRIDE, E.RUNS = (ROOT / qfile).resolve(), p.resolve()
    try:
        return E.summarize()
    finally:
        E.QOVERRIDE, E.RUNS = old


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Khoảng tin cậy 95% của trung bình theo bootstrap trên câu hỏi."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(base: pd.DataFrame, other: pd.DataFrame, col: str, n: int = 2000, seed: int = 0) -> dict:
    """So sánh ghép cặp trên CÙNG các câu: chênh lệch trung bình (other − base), CI 95% bootstrap, và tỉ lệ mẫu
    bootstrap có chênh lệch cùng dấu (≈ 1 − p một phía). Chênh lệch có CI không chứa 0 mới nên coi là thật."""
    j = base[["qid", col]].merge(other[["qid", col]], on="qid", suffixes=("_b", "_o")).dropna()
    d = (j[f"{col}_o"].astype(float) - j[f"{col}_b"].astype(float)).to_numpy()
    if len(d) == 0:
        return {}
    lo, hi = boot_ci(d, n, seed)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"n": len(d), "diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi,
            "chac_chan": float((m > 0).mean() if d.mean() >= 0 else (m < 0).mean()),
            "co_y_nghia": bool(lo > 0 or hi < 0)}


def error_cases(b5: pd.DataFrame, orc: pd.DataFrame) -> pd.DataFrame:
    o = orc.set_index("qid")
    rows = []
    for r in b5.itertuples():
        oh = o.hit.get(r.qid, np.nan)
        if r.should_abstain:
            cat = None if r.abstained else "không từ chối khi cần"
        elif r.abstained:
            cat = "từ chối nhầm" + (f" ({r.reason.split(':')[0]})" if isinstance(r.reason, str) else "")
        elif r.hit:
            cat = None
        elif oh == 1:
            cat = "lỗi retrieval (Oracle đúng)"
        else:
            cat = "lỗi đọc/sinh (Oracle cũng sai)"
        if cat:
            rows.append({"qid": r.qid, "type": r.type, "lang": r.lang, "source": r.source, "category": cat,
                         "question": r.question, "gold": r.gold, "answer": r.answer, "reason": r.reason,
                         "rank": r.rank, "oracle_hit": oh, "manual_category": ""})
    return pd.DataFrame(rows)


def performance(b5: pd.DataFrame | None) -> list[str]:
    """Đề cương mục 4 (hiệu năng): latency p50/p95 TỪNG BƯỚC và toàn pipeline (từ trace của lần chạy B5), kích thước
    index, bộ nhớ đỉnh (VRAM từ lần chạy; RAM từ results/memory.json nếu đã đo bằng src.eval.measure_memory)."""
    out = ["\n\n### 2b. Hiệu năng (B5, RTX 5060 Laptop 8 GB, sau warm-up)\n"]
    if b5 is not None and "trace" in b5:
        rows = [{"bước": st["step"], "ms": st["ms"]} for tr in b5.trace if isinstance(tr, list) for st in tr
                if isinstance(st, dict) and "ms" in st]
        t = pd.DataFrame(rows)
        if len(t):
            g = t.groupby("bước", sort=False).ms
            per = pd.DataFrame({"số câu chạy bước này": g.size(), "p50_ms": g.median(), "p95_ms": g.quantile(0.95)})
            per.loc["TOÀN PIPELINE"] = [len(b5), b5.ms.median(), b5.ms.quantile(0.95)]
            out += ["Latency từng bước (bước chỉ chạy khi cần, vd VQA cho câu hình thức, LLM khi không bị từ chối sớm):\n",
                    per.round(1).reset_index().to_markdown(index=False)]
    cache = ROOT / "cache"
    idx = []
    for name in ("clip", "text"):
        f = cache / f"{name}.faiss"
        if f.exists():
            n = len(pd.read_csv(cache / "index_ids.csv"))
            idx.append({"index": name, "số vector": n, "chiều": int(np.load(cache / f"{name}.npy", mmap_mode="r").shape[1]),
                        "MB": round(f.stat().st_size / 2**20, 1)})
    meta = ROOT / "data" / "processed" / "metadata.parquet"
    if idx:
        out += ["\n\nKích thước index (FAISS IndexFlatIP, tìm chính xác) và metadata "
                f"({meta.stat().st_size / 2**20:.1f} MB):\n", pd.DataFrame(idx).to_markdown(index=False)]
    mem = RES / "memory.json"
    if mem.exists():
        import json
        m = json.loads(mem.read_text(encoding="utf-8"))
        out += ["\n\nBộ nhớ đỉnh khi chạy app/pipeline B5 "
                f"({m.get('n_questions', '?')} câu, `python -m src.eval.measure_memory`): "
                f"RAM tiến trình {m['ram_peak_mb'] / 1024:.2f} GB, VRAM {m['vram_peak_mb'] / 1024:.2f} GB.\n"]
    return out


def quality_analysis(b5: pd.DataFrame) -> list[str]:
    """A13 (đề cương 5.2): phân tích theo chất lượng ảnh (tốt / trung bình / kém), không chạy lại.
    (a) B5 theo chất lượng KÉM NHẤT trong các ảnh bằng chứng đúng của câu; (b) CER OCR theo chất lượng ảnh trên
    split test ViFoodLabel."""
    meta = pd.read_parquet(ROOT / "data" / "processed" / "metadata.parquet", columns=["img_id", "file", "source", "quality"])
    qual = meta.set_index("img_id").quality
    rank = {"good": 0, "medium": 1, "poor": 2}
    qm = {q["qid"]: q for q in E._read_questions()}
    ans = b5[~b5.should_abstain].copy()

    def worst(qid):
        qs = [qual.get(i) for i in qm[qid]["evidence_ids"] if i in qual.index]
        qs = [x for x in qs if x in rank]
        return max(qs, key=rank.get) if qs else None
    ans["chat_luong"] = ans.qid.map(worst)
    t = (ans.dropna(subset=["chat_luong"]).groupby("chat_luong")
         .agg(n=("qid", "size"), answer_hit=("hit", "mean"), num_acc=("num_ok", "mean"),
              tu_choi=("abstained", "mean")).reindex([k for k in rank if k in set(ans.chat_luong)]).reset_index())
    out = ["\n\n### 4b. A13 – theo chất lượng ảnh (không chạy lại)\n",
           "Nhãn chất lượng gán ở bước offline (độ nét Laplacian, độ sáng, độ phân giải, độ tin cậy OCR). "
           f"Kho: {(meta.quality == 'good').sum()} tốt, {(meta.quality == 'medium').sum()} trung bình, "
           f"{(meta.quality == 'poor').sum()} kém. (a) B5 trên câu có đáp án, theo ảnh bằng chứng kém nhất của câu:\n",
           md(t)]
    try:
        from src.eval.ocr_cer import CACHE, load_gt, page_metrics, reading_order
        gt = load_gt("test")
        gt_text = {f: reading_order(w) for f, w in gt.items()}
        fq = meta[meta.source == "ViFoodLabel"].set_index("file").quality
        rows = []
        for sysname in ("easyocr", "easyocr_vietocr"):
            p = CACHE / f"e2e_{sysname}.parquet"
            if not p.exists():
                continue
            pr = pd.read_parquet(p)
            pr = pr[pr.file.isin(gt)]
            m = pd.DataFrame([{**page_metrics(gt_text[r.file], r.text), "q": fq.get(r.file)} for r in pr.itertuples()])
            for q, g in m.groupby("q"):
                rows.append({"OCR": sysname, "chat_luong": q, "so_anh": len(g), "CER": g.edits.sum() / g.gt_chars.sum(),
                             "word_R": g.match.sum() / g.gt_words.sum()})
        if rows:
            out += ["\n\n(b) OCR theo chất lượng ảnh (ViFoodLabel split test, 55 ảnh):\n", md(pd.DataFrame(rows))]
    except Exception as ex:  # thiếu dữ liệu chuẩn OCR thì bỏ phần (b)
        out += [f"\n\n(b) bỏ qua: {ex!r}"]
    return out


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    out = ["# Kết quả LabelWise (tự sinh bởi src/eval/report.py)\n"]

    # --- OCR ---
    ocr = pd.read_csv(RES / "ocr_cer.csv")
    e2e, rec = ocr[ocr["mode"] == "e2e"], ocr[ocr["mode"] == "rec"]
    out += ["## 1. So sánh OCR trên ViFoodLabel (split test, 55 ảnh, 16.155 từ)\n",
            "**Cả dây chuyền** (tự tìm chữ + đọc):\n",
            md(e2e, [c for c in ["system", "CER", "CER_nocase", "WER", "word_R", "word_P", "word_R_nd", "sec_per_img"]
                     if c in e2e]),
            "\n\n**Chỉ nhận dạng** (cắt theo khung chuẩn):\n",
            md(rec, [c for c in ["system", "CER", "CER_nocase", "WER", "word_acc", "word_acc_nocase", "word_acc_nd",
                                 "ms_per_word"] if c in rec]),
            "\n\n`_nd` = bỏ dấu tiếng Việt; chênh lệch với cột có dấu là phần lỗi chỉ do dấu. WER cả dây chuyền tính "
            "theo chuỗi từ nên phụ thuộc thứ tự đọc (bảng nhiều cột); word_R không phụ thuộc thứ tự.\n"]
    bars(e2e.system.tolist(), e2e.word_R.tolist(), "OCR cả dây chuyền: tỷ lệ từ của nhãn chuẩn đọc được",
         FIG / "ocr_word_recall.png")
    bars(rec.system.tolist(), rec.CER.tolist(), "OCR chỉ nhận dạng: CER (thấp hơn là tốt hơn)",
         FIG / "ocr_rec_cer.png", fmt="{:.1%}", ymax=max(0.2, rec.CER.max()))
    pf = RES / "ocr_postfix.csv"
    if pf.exists():
        t = pd.read_csv(pf)
        t = t[t.split == "test"]
        out += ["\n### 1b. O1 – hậu xử lý OCR theo từ điển miền (chọn biến thể trên split dev, báo cáo split test)\n",
                md(t, ["system", "variant", "CER", "word_R", "word_P"])]
    vx = RES / "vlm_extract.csv"
    if vx.exists():
        t = pd.read_csv(vx)
        out += ["\n\n### 1c. Trích đúng giá trị dinh dưỡng (284 trường KIE, split test) — OCR + dò dòng vs VLM đọc ra JSON (O2)\n",
                md(t)]
        bars(t.system.str.replace(" + dò dòng", "").str.replace("OCR ", "").tolist(), t.field_acc.tolist(),
             "Trích đúng giá trị dinh dưỡng trên nhãn (split test)", FIG / "field_extraction.png",
             highlight={t.system.iloc[-1].replace(" + dò dòng", "").replace("OCR ", "")})

    # --- bảng chính ---
    s = summarize()
    main_t = s[s.config.isin(MAIN)].set_index("config").reindex([c for c in MAIN if c in set(s.config)]).reset_index()
    cols = ["config", "n", "R@1", "R@1_name", "R@5", "R@10", "MRR", "R@5_pre", "MRR_pre", "EM", "F1", "num_acc", "answer_hit",
            "cit_P", "cit_R", "abst_acc", "abst_P", "abst_R", "lat_p50_ms", "lat_p95_ms", "vram_peak_mb"]
    out += ["\n## 2. Bảng kết quả chính (B0–B5, Oracle)\n", md(main_t, cols),
            "\n\n`answer_hit` = đáp án (hoặc alias / mọi con số, sai số ≤1%) nằm trong câu trả lời; EM thấp là bình "
            "thường vì câu trả lời là câu hoàn chỉnh. cit_P/R so với evidence_ids (ảnh); R@K theo product_id.\n"]
    # độ chắc chắn: CI 95% bootstrap theo câu hỏi + so sánh ghép cặp với B5
    runs = {c: load(c) for c in list(main_t.config) + list(s.config[s.config.str.match(r"^A\d")])}
    runs = {k: v for k, v in runs.items() if v is not None}
    if "B5" in runs:
        ci = []
        for c in main_t.config:
            if c not in runs:
                continue
            d = runs[c]
            a = d[~d.should_abstain]
            lo, hi = boot_ci(a.hit)
            alo, ahi = boot_ci((d.abstained == d.should_abstain).astype(float))
            ci.append({"config": c, "answer_hit": a.hit.mean(), "CI95_answer_hit": f"[{lo:.3f}, {hi:.3f}]",
                       "abst_acc": (d.abstained == d.should_abstain).mean(), "CI95_abst_acc": f"[{alo:.3f}, {ahi:.3f}]"})
        b5r_ = runs["B5"].assign(ok=lambda x: (x.abstained == x.should_abstain).astype(float))
        b5a = b5r_[~b5r_.should_abstain]
        pr = []
        for c, d in runs.items():
            if c == "B5" or re.match(r"^A[3-6]_", c):  # A3–A6 chỉ chạy retrieval, không sinh câu trả lời
                continue
            d = d.assign(ok=(d.abstained == d.should_abstain).astype(float))
            r1 = paired(b5a, d[~d.should_abstain], "hit")
            r2 = paired(b5r_, d, "ok")
            if r1:
                pr.append({"so_với_B5": c, "Δ answer_hit": r1["diff"], "CI95": f"[{r1['ci_lo']:+.3f}, {r1['ci_hi']:+.3f}]",
                           "có ý nghĩa": "có" if r1["co_y_nghia"] else "không",
                           "Δ abst_acc": r2.get("diff", np.nan),
                           "có ý nghĩa ": "có" if r2.get("co_y_nghia") else "không"})
        out += ["\n\n**Độ chắc chắn** (bootstrap 2.000 lần theo câu hỏi; bộ chính 199 câu có đáp án nên mỗi câu ≈ 0,5 "
                "điểm %):\n", md(pd.DataFrame(ci)),
                "\n\n**So sánh ghép cặp với B5** (Δ = cấu hình − B5 trên cùng các câu; \"có ý nghĩa\" = CI 95% không chứa 0). "
                "Chênh lệch không có ý nghĩa nên viết là \"không khác biệt rõ\", không kết luận hơn/kém:\n",
                md(pd.DataFrame(pr))]
    if len(main_t):
        bars(main_t.config.tolist(), main_t.answer_hit.tolist(), "Tỷ lệ trả lời đúng theo cấu hình",
             FIG / "main_answer_hit.png", highlight={"B5", "Oracle"})
        bars(main_t.config.tolist(), main_t.abst_acc.tolist(), "Độ chính xác của quyết định từ chối",
             FIG / "main_abstention.png", highlight={"B5", "Oracle"})

    out += performance(runs.get("B5") if "B5" in runs else load("B5"))

    # --- ablation ---
    abl = s[s.config.str.match(r"^A\d")].copy()
    if len(abl):
        abl["id"] = abl.config.str.extract(r"^(A\d+)")[0]
        abl["_n"] = abl.id.str[1:].astype(int)  # A2 < A10 (sắp theo số, không theo chuỗi)
        abl = abl.sort_values(["_n", "config"]).drop(columns="_n")
        b5 = s[s.config == "B5"]
        out += ["\n## 3. Ablation (đổi một biến trên nền B5)\n",
                "Hàng B5 để so sánh. A3–A6 chạy retrieval-only (không LLM) nên chỉ xem cột retrieval.\n\n",
                md(pd.concat([b5, abl.drop(columns="id")]),
                   ["config", "R@1", "R@5", "R@10", "MRR", "answer_hit", "num_acc", "cit_P", "cit_R", "abst_acc",
                    "lat_p50_ms", "vram_peak_mb"])]
        # A3 tách theo ngôn ngữ câu hỏi (đề cương 5.2: "tách theo phần vi và en")
        a3 = []
        for tag in ("A3_clip_only", "A3_text_only", "A3_hybrid"):
            d = load(tag)
            if d is None:
                continue
            d = d[d.gold_pids.map(lambda x: isinstance(x, list) and len(x) > 0)]
            for lang, g in d.groupby("lang"):
                rk = g["rank"]
                a3.append({"config": tag, "lang": lang, "n": len(g), "R@1": (rk == 1).mean(), "R@5": (rk <= 5).mean(),
                           "MRR": (1 / rk).fillna(0).mean()})
        if a3:
            out += ["\n\n**A3 tách theo ngôn ngữ câu hỏi** (câu có sản phẩm đáp án):\n", md(pd.DataFrame(a3))]
        ret = abl[abl.id.isin(["A3", "A4", "A5", "A6"])]
        if len(ret):
            bars(ret.config.str.replace(r"^A\d+_", "", regex=True).tolist(), ret.MRR.tolist(),
                 "Ablation retrieval: MRR theo sản phẩm", FIG / "ablation_retrieval_mrr.png", fmt="{:.2f}")
        gen = pd.concat([b5, abl[~abl.id.isin(["A3", "A4", "A5", "A6", "A10"])]])
        if len(gen):
            bars(gen.config.str.replace(r"^A\d+_", "", regex=True).tolist(), gen.answer_hit.tolist(),
                 "Ablation sinh câu trả lời: tỷ lệ trả lời đúng", FIG / "ablation_answer_hit.png", highlight={"B5"})

    a10 = RES / "a10_threshold.csv"
    if a10.exists():
        t = pd.read_csv(a10)
        out += ["\n\n### A10. Quét ngưỡng từ chối (mô phỏng trên lần chạy ngưỡng 0)\n", md(t)]
        lines(t.threshold.tolist(), {"trả lời đúng (câu có đáp án)": t.answer_hit.tolist(),
                                      "từ chối đúng (mọi câu)": t.abst_acc.tolist()},
              "A10: đánh đổi giữa trả lời và từ chối theo ngưỡng", FIG / "a10_threshold.png",
              xlabel="ngưỡng xác suất cross-encoder của sản phẩm top-1")

    tune = RES / "tune_retrieval.csv"
    if tune.exists():
        out += ["\n\n### Chọn trọng số retrieval trên tập dev riêng (200 câu, không trùng bộ đánh giá)\n",
                md(pd.read_csv(tune).head(8))]

    # --- tách theo nguồn / ngôn ngữ / loại câu ---
    b5r, orc = load("B5"), load("Oracle")
    if b5r is not None:
        ans = b5r[~b5r.should_abstain]
        by = lambda k: ans.groupby(k).agg(n=("qid", "size"), answer_hit=("hit", "mean"),  # noqa: E731
                                          R1=("rank", lambda x: (x == 1).mean()),
                                          abstained=("abstained", "mean")).reset_index()
        out += ["\n\n## 4. B5 tách theo nguồn, ngôn ngữ, loại câu (câu có đáp án)\n",
                md(by("source")), "\n\n", md(by("lang")), "\n\n", md(by("type")),
                "\n\nCâu nên từ chối:\n",
                md(b5r[b5r.should_abstain].groupby("type").agg(n=("qid", "size"),
                                                                tu_choi_dung=("abstained", "mean")).reset_index())]
        out += quality_analysis(b5r)
        if orc is not None:
            err = error_cases(b5r, orc)
            err.to_csv(RES / "error_cases.csv", index=False, encoding="utf-8-sig")
            out += ["\n\n## 5. Phân tích lỗi B5 (tự động theo Oracle)\n",
                    md(err.groupby("category").size().rename("so_ca").reset_index().sort_values("so_ca",
                                                                                              ascending=False)),
                    "\n\nTheo nguồn:\n", md(pd.crosstab(err.category, err.source).reset_index()),
                    f"\n\nChi tiết {len(err)} ca: `results/error_cases.csv` (cột manual_category để phân loại tay).\n"]
    # --- chọn cấu hình trên dev ---
    dev = other_table("eval/questions_dev.jsonl", "results/dev_runs")
    if dev is not None:
        keep = ["dev_B4_v4", "dev_B5_v4", "dev_B5_v4_thr0", "dev_B5_v4_thr0_fact", "dev_B5_v4_thr0_names",
                "dev_B5_v4_thr0_rescue", "dev_B5_v4_thr0_guard", "dev_B5_v4_thr0_notr", "dev_B5_v4_qwen3b",
                "dev_B5_v5", "dev_B5_final_novlm", "dev_B5_final_vlm", "dev_B5_final_vlmfb"]
        t = dev.set_index("config").reindex([k for k in keep if k in set(dev.config)]).reset_index()
        out += ["\n\n## 6. Chọn cấu hình trên bộ DEV (99 câu, không trùng SP với bộ đánh giá)\n",
                "Mọi lựa chọn (ngưỡng, bước thêm, VLM) đều quyết trên dev; bộ chính chỉ chạy một lần với cấu hình cuối.\n\n",
                md(t, ["config", "R@1", "answer_hit", "num_acc", "cit_P", "cit_R", "abst_acc", "abst_R", "lat_p50_ms"])]

    # --- so bộ OCR trên dev bằng cấu hình cuối (scripts/ocr_dev.sh) ---
    od = [t for t in (other_table("eval/questions_dev.jsonl", "results/ocr_dev_runs"),
                      other_table("eval/questions_nometa_dev.jsonl", "results/ocr_dev_runs")) if t is not None]
    if od:
        t = pd.concat([x[x.n > 0] for x in od])
        out += ["\n\n### 6b. Chọn bộ OCR trên dev (cấu hình cuối, 02/12)\n",
                "`cur` = kho hiện hành (VietOCR cho ảnh tự chụp, EasyOCR cho phần còn lại); `easyocr` = EasyOCR mọi ảnh; "
                "`vnocr` = hiện hành + VietOCR cho ảnh OFF-VN. `dev_*` = dev 99 câu, `nm_*` = dev không-metadata 62 câu.\n\n",
                md(t, ["config", "n", "R@1", "answer_hit", "num_acc", "cit_R", "abst_acc", "lat_p50_ms"])]

    # --- nhóm không metadata ---
    nm = other_table("eval/questions_nometa_all.jsonl" if (ROOT / "eval" / "questions_nometa_all.jsonl").exists()
                     else "eval/questions_nometa.jsonl", "results/nometa_final")
    if nm is not None:
        out += ["\n\n## 7. Nhóm câu không có metadata (chỉ được đọc ảnh nhãn)\n",
                "Đo giá trị thật của OCR / VLM khi sản phẩm chưa có dữ liệu cấu trúc. *Lưu ý: nhóm này đã được dùng "
                "để tìm lỗi code (không chỉnh tham số) nên không còn hoàn toàn \"chưa nhìn thấy\".*\n\n",
                md(nm, ["config", "R@1", "answer_hit", "num_acc", "cit_R", "abst_acc", "lat_p50_ms"])]
        bars(nm.config.tolist(), nm.answer_hit.tolist(), "Nhóm không metadata: tỷ lệ trả lời đúng",
             FIG / "nometa_answer_hit.png", highlight={"B5_vlm"})

    # --- câu hỏi thực tế ---
    nz = RES / "noisy_final" / "noisy_table.csv"
    if nz.exists():
        out += ["\n\n## 8. Câu hỏi thực tế (88 câu test: nhiễu, lạc đề, chèn lệnh, giá, sức khỏe, thiếu tên SP, nhiều ý)\n",
                md(pd.read_csv(nz)), "\n\nTheo loại câu (hành vi đúng / định tuyến đúng):\n",
                pd.read_csv(RES / "noisy_final" / "noisy_by_intent.csv", header=[0, 1], index_col=0).round(2)
                .to_markdown()]
    # --- vòng 2 ---
    r2f = RES / "runs_r2" / "B5_r2.jsonl"
    e2 = other_table("eval/questions_eval2.jsonl", "results/eval2_runs")
    if r2f.exists() or e2 is not None:
        out += ["\n\n## 9. Vòng 2 (làm SAU khi đã thấy kết quả vòng 1 — kết quả chính vẫn là vòng 1)\n",
                "Cấu hình vòng 2 chọn trên dev/dev2 (không trên bộ chính thức): cuối vòng 1 + VLM dự phòng "
                "(dòng VLM chỉ dùng cho SP thiếu dữ liệu cấu trúc) + VLM đọc dạng bao bì từ ảnh mặt trước. Đã thử và bỏ "
                "vì không thắng trên dev: kiểm tra nhất quán số liệu, reranker bge-reranker-v2-m3, mâu thuẫn theo số VLM, "
                "Qwen3-1.7B. Vì bộ chính thức đã được nhìn kết quả ở vòng 1, phép so **sạch** của vòng 2 là trên "
                "**eval2** (68 câu mới, duyệt tay, không ai xem kết quả trước).\n"]
        if r2f.exists() and (RUNS / "B5.jsonl").exists():
            qm = {q["qid"]: q for q in E._read_questions()}

            def sc(path):
                d = pd.read_json(path, lines=True)
                d = d[d.qid.isin(qm)].copy()
                s2 = pd.DataFrame([E.score_row(r, qm[r["qid"]]) for r in d.to_dict("records")], index=d.index)
                for c in s2.columns:
                    d[c] = s2[c]
                d["ok"] = (d.abstained == d.should_abstain).astype(float)
                return d
            v1, v2 = sc(RUNS / "B5.jsonl"), sc(r2f)
            a1, a2 = v1[~v1.should_abstain], v2[~v2.should_abstain]
            p1, p2 = paired(a1, a2, "hit"), paired(v1, v2, "ok")
            rows = [{"cấu hình": "B5 vòng 1", "answer_hit": a1.hit.mean(), "abst_acc": v1.ok.mean()},
                    {"cấu hình": "B5 vòng 2", "answer_hit": a2.hit.mean(), "abst_acc": v2.ok.mean()}]
            out += ["\n**Bộ chính 232 câu** (đã được nhìn kết quả ở vòng 1 — số vòng 2 ở đây có thể lạc quan):\n",
                    md(pd.DataFrame(rows)),
                    f"\n\nΔ answer_hit = {p1.get('diff', np.nan):+.3f}, CI95 [{p1.get('ci_lo', np.nan):+.3f}, "
                    f"{p1.get('ci_hi', np.nan):+.3f}]; Δ abst_acc = {p2.get('diff', np.nan):+.3f}. "
                    "Theo loại câu (vòng 1 → vòng 2):\n\n",
                    md(pd.DataFrame({"vòng 1": a1.groupby("type").hit.mean(), "vòng 2": a2.groupby("type").hit.mean()})
                       .reset_index())]
        if e2 is not None:
            out += ["\n\n**eval2 – 68 câu MỚI** (phép so sạch):\n",
                    md(e2, ["config", "n", "R@1", "answer_hit", "num_acc", "cit_P", "cit_R", "abst_acc", "lat_p50_ms"])]
            bars(e2.config.tolist(), e2.answer_hit.tolist(), "eval2 (câu mới): tỷ lệ trả lời đúng",
                 FIG / "eval2_answer_hit.png", highlight={"B5_r2"})
    (RES / "summary.md").write_text("\n".join(out), encoding="utf-8")
    print(f"-> {(RES / 'summary.md').relative_to(ROOT)}, {len(list(FIG.glob('*.png')))} biểu đồ")


if __name__ == "__main__":
    main()
