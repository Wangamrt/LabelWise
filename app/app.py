"""Giao diện Gradio (đề cương mục 6): hỏi đáp có citation, evidence gallery, panel trace, chọn cấu hình.

    python -m app.app            # http://127.0.0.1:7860
    python -m app.app --no-warmup
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# cấu hình dữ liệu cuối (configs/final.env, vd LABELWISE_VLM=fallback) — nạp TRƯỚC khi tạo Pipeline
import os  # noqa: E402
_ENV = ROOT / "configs" / "final.env"
if _ENV.exists():
    for _ln in _ENV.read_text(encoding="utf-8").splitlines():
        if "=" in _ln and not _ln.strip().startswith("#"):
            _k, _v = _ln.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

from src.pipeline.rag import Pipeline, preset  # noqa: E402
from src.pipeline.registry import REGISTRY  # noqa: E402

CONFIGS = ["B5", "B4", "B3", "B2", "B1", "B0"]
LLMS = ["qwen2.5-1.5b", "flan-t5-large", "flan-t5-base"]
EXAMPLES = [
    "Coca-Cola có bao nhiêu năng lượng trên 100 ml?",
    "Mì Hảo Hảo hương vị Sườn heo tỏi phi có chứa gluten không?",
    "How much sugar is in Monster Energy Ultra per 100 ml?",
    "Hộp sữa này giá bao nhiêu?",
    "Ai sản xuất kẹo dẻo Boom vị nho?",
    "coca cola co bao nhieu duong",
    "Còn chất béo thì sao?",
    "Coca-Cola có bao nhiêu đường và năng lượng trên 100 ml?",
    "Tôi bị tiểu đường có nên uống Coca-Cola không?",
    "Cái này có chứa sữa không?",
]
INTENT_VI = {"chitchat": "chào hỏi", "injection": "chèn lệnh / đổi vai", "off_topic": "lạc đề",
             "price_buy": "hỏi giá / nơi mua", "health_advice": "xin lời khuyên sức khỏe",
             "health_fact": "sức khỏe + số liệu nhãn", "missing_product": "thiếu tên sản phẩm",
             "not_in_kb": "sản phẩm không có trong kho", "multi": "nhiều ý", "invalid": "không hợp lệ"}
FOOTER = ("Dữ liệu: Open Food Facts (ODbL, ảnh CC BY-SA), ViFoodLabel (CC BY-NC 4.0, Huynh Thi Cam Dung et al.), "
          "ảnh tự chụp của nhóm. Hệ thống chỉ cung cấp thông tin in trên nhãn, **không phải tư vấn y tế**.")

PIPE: Pipeline | None = None


def pipe() -> Pipeline:
    global PIPE
    if PIPE is None:
        PIPE = Pipeline()
    return PIPE


def warmup() -> str:
    p = pipe()
    for name in ("clip", "e5", "translator", "blip_itm", "cross_encoder", "qwen2.5-1.5b"):
        REGISTRY.get(name)
    _ = p.indexes
    return f"Đã nạp sẵn {len(REGISTRY.loaded)} mô hình."


def ask(question, cfg_name, top_k, threshold, llm, use_guard, history, ctx):
    history = history or []
    cfg = preset(cfg_name, top_k=int(top_k), abstain_threshold=float(threshold), llm=llm, guard=bool(use_guard),
                 ctx_only=True)
    # ngữ cảnh hội thoại: sản phẩm của lượt trước, dùng khi câu nối tiếp không nêu tên ("Còn chất béo thì sao?")
    res = pipe().answer(question, cfg, context=ctx if use_guard else None)
    if res.products and not res.abstained:
        ctx = res.products[0].get("product_name") or ctx

    answer = res.answer
    if res.intent != "label":
        answer = f"_🔎 Nhận diện: {INTENT_VI.get(res.intent, res.intent)}_\n\n" + answer
    if res.abstained and res.reason:
        answer += f"\n\n_Lý do từ chối: {res.reason}_"
    if res.conflicts:
        answer += "\n\n⚠️ Mâu thuẫn: " + "; ".join(res.conflicts)
    history = history + [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]

    cited = set(res.citations)
    gallery = []
    for e in res.evidence:
        mark = "★ " if e["img_id"] in cited else ""
        cap = f"{mark}[{e['img_id']}] {e['image_type']} · score {e['score']} · {e['source']}"
        gallery.append((str(ROOT / e["image_path"]), cap))
    gallery.sort(key=lambda g: not g[1].startswith("★"))

    ev = pd.DataFrame([{
        "ID": ("★ " if e["img_id"] in cited else "") + e["img_id"], "loại": e["image_type"], "score": e["score"],
        "caption / VQA": " | ".join(x for x in (e["caption"], e["vqa"]) if x),
        "OCR (trích)": e["ocr"][:200], "metadata": e["metadata"][:200], "nguồn": e["source"]}
        for e in res.evidence]) if res.evidence else pd.DataFrame(columns=["ID"])
    tr = pd.DataFrame([{"bước": s["step"], "ms": s["ms"],
                        "chi tiết": json.dumps({k: v for k, v in s.items() if k not in ("step", "ms")},
                                               ensure_ascii=False, default=str)[:300]} for s in res.trace])
    prods = pd.DataFrame(res.products)[[c for c in ("product_id", "product_name", "source", "ret", "itm", "ce", "final")
                                        if res.products and c in res.products[0]]] if res.products else pd.DataFrame()
    return history, gallery, ev, tr, prods, res.prompt or "(không gọi LLM)", "", ctx, ctx_text(ctx)


def ctx_text(ctx) -> str:
    return f"Đang nói về: **{ctx}** (câu hỏi nối tiếp sẽ dùng sản phẩm này)" if ctx else "Đang nói về: _(chưa có)_"


def build() -> gr.Blocks:
    with gr.Blocks(title="LabelWise – Trợ lý đọc nhãn thực phẩm") as demo:
        gr.Markdown("## LabelWise – Trợ lý đọc nhãn thực phẩm có dẫn chứng\n"
                    "Hỏi về dinh dưỡng, thành phần, dị ứng hoặc thông tin in trên nhãn (tiếng Việt hoặc tiếng Anh). "
                    "Mỗi câu trả lời trích dẫn ảnh nhãn `[IMG-xxxx]`.")
        with gr.Row():
            with gr.Column(scale=5):
                chat = gr.Chatbot(height=380, label="Hỏi đáp")
                q = gr.Textbox(placeholder="Ví dụ: Coca-Cola có bao nhiêu đường trên 100 ml?", label="Câu hỏi")
                with gr.Row():
                    send = gr.Button("Hỏi", variant="primary")
                    clear = gr.Button("Xóa")
                gr.Examples(EXAMPLES, inputs=q)
            with gr.Column(scale=3):
                cfg = gr.Dropdown(CONFIGS, value="B5", label="Cấu hình (B0 no-RAG … B5 full grounded RAG)")
                top_k = gr.Slider(1, 5, value=3, step=1, label="Top-K sản phẩm")
                thr = gr.Slider(0.0, 0.9, value=0.0, step=0.01, label="Ngưỡng từ chối (độ tin cậy top-1)")
                llm = gr.Dropdown(LLMS, value=LLMS[0], label="LLM")
                use_guard = gr.Checkbox(value=True, label="Lọc câu hỏi thực tế (lạc đề, chèn lệnh, giá, sức khỏe, "
                                                          "thiếu tên SP, nhiều ý, không dấu, viết tắt)")
                ctx_md = gr.Markdown(ctx_text(None))
                status = gr.Markdown("")
        gr.Markdown("### Bằng chứng (★ = được trích dẫn)")
        gallery = gr.Gallery(columns=6, height=260, label="Evidence gallery")
        ev = gr.Dataframe(label="Evidence table", wrap=True)
        with gr.Accordion("Trace: từng bước, thời gian, Top-N", open=False):
            tr = gr.Dataframe(label="Trace")
            prods = gr.Dataframe(label="Sản phẩm ứng viên sau rerank")
            prompt = gr.Textbox(label="Prompt gửi LLM", lines=8)
        gr.Markdown(FOOTER)

        ctx = gr.State(None)  # sản phẩm đang nói tới trong hội thoại
        outs = [chat, gallery, ev, tr, prods, prompt, q, ctx, ctx_md]
        ins = [q, cfg, top_k, thr, llm, use_guard, chat, ctx]
        send.click(ask, ins, outs)
        q.submit(ask, ins, outs)
        clear.click(lambda: ([], [], None, None, None, "", "", None, ctx_text(None)), None, outs)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if not a.no_warmup:
        print(warmup(), flush=True)
    build().queue(max_size=16).launch(server_port=a.port, allowed_paths=[str(ROOT / "data" / "raw")])


if __name__ == "__main__":
    main()
