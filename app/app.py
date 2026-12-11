"""Giao diện Gradio (đề cương mục 6): hỏi đáp có citation, evidence gallery, panel trace, chọn cấu hình.

    python -m app.app            # http://127.0.0.1:7860
    python -m app.app --no-warmup
"""
from __future__ import annotations

import argparse
import html
import os
import re
import sys
import time
from pathlib import Path


def _hf_models_cached() -> bool:
    """Mọi checkpoint Hugging Face trong configs/models.yaml đã có trong cache máy này chưa."""
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or Path.home() / ".cache" /
                                                    "huggingface") / "hub")
    yml = Path(__file__).resolve().parents[1] / "configs" / "models.yaml"
    ckpts = re.findall(r"^\s*checkpoint:\s*(\S+)", yml.read_text(encoding="utf-8"), re.MULTILINE)
    hub_ids = [c for c in ckpts if "/" in c and not c.startswith("models/")]  # bỏ mô hình tải về thư mục models/
    return all(any((hub / f"models--{c.replace('/', '--')}" / "snapshots").glob("*")) for c in hub_ids)


# đã có đủ mô hình trong cache thì chạy offline: không hỏi Hub mỗi lần khởi động (mất mạng thì đỡ ~7 s thử lại).
# Máy mới clone về chưa có mô hình thì để online cho lần chạy đầu tự tải. Phải đặt TRƯỚC khi import gradio.
if _hf_models_cached():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import gradio as gr
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# cấu hình dữ liệu cuối (configs/final.env, vd LABELWISE_VLM=fallback) — nạp TRƯỚC khi tạo Pipeline
# .env (không đưa lên git): khóa API cho lựa chọn phụ Gemini, vd GEMINI_API_KEY=..., GEMINI_MODEL=gemini-2.5-flash
for _ENV in (ROOT / "configs" / "final.env", ROOT / ".env"):
    if _ENV.exists():
        for _ln in _ENV.read_text(encoding="utf-8").splitlines():
            if "=" in _ln and not _ln.strip().startswith("#"):
                _k, _v = _ln.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

from app import flow_view as FV
from src.pipeline.rag import Pipeline, preset
from src.pipeline.registry import REGISTRY

CONFIGS = ["B5", "B4", "B3", "B2", "B1", "B0"]
LLMS = ["qwen2.5-1.5b", "flan-t5-large", "flan-t5-base"]
# lựa chọn phụ: Gemini qua API (cần mạng + GEMINI_API_KEY); số liệu báo cáo đều đo trên Qwen2.5-1.5B chạy máy
LLM_CHOICES = [(x, x) for x in LLMS] + [("gemini (API, cần mạng)", "gemini")]
EXAMPLES = [
    "Coca-Cola có bao nhiêu năng lượng trên 100 ml?",
    "Mì Hảo Hảo hương vị Sườn heo tỏi phi có chứa gluten không?",
    "How much sugar is in Monster Energy Ultra per 100 ml?",
    "Ai sản xuất kẹo dẻo Boom vị nho?",
    "coca cola co bao nhieu duong",
    "Còn chất béo thì sao?",
    "Hộp sữa này giá bao nhiêu?",
    "Tôi bị tiểu đường có nên uống Coca-Cola không?",
]
INTENT_VI = {"chitchat": "chào hỏi", "injection": "chèn lệnh / đổi vai", "off_topic": "lạc đề",
             "price_buy": "hỏi giá / nơi mua", "health_advice": "xin lời khuyên sức khỏe",
             "health_fact": "sức khỏe + số liệu nhãn", "missing_product": "thiếu tên sản phẩm",
             "not_in_kb": "sản phẩm không có trong kho", "multi": "nhiều ý", "invalid": "không hợp lệ",
             "ambiguous": "nhiều sản phẩm khớp tên"}
# lý do hiển thị theo loại câu (lý do nội bộ của bước khớp tên, vd "độ phủ tên 0.00", không hợp với câu lạc đề);
# chào hỏi và câu hỏi lại "SP nào?" không phải từ chối nên không hiện khung từ chối
REASON_VI = {"off_topic": "câu hỏi không liên quan đến thông tin in trên nhãn thực phẩm",
             "missing_product": "câu hỏi chưa nêu tên sản phẩm"}
NO_REFUSE_BOX = {"chitchat", "ambiguous"}
FOOTER = ("Dữ liệu: Open Food Facts (ODbL, ảnh CC BY-SA), ViFoodLabel (CC BY-NC 4.0, Huynh Thi Cam Dung et al.), "
          "ảnh do tác giả tự chụp. Hệ thống chỉ cung cấp thông tin in trên nhãn, <b>không phải tư vấn y tế</b>.")
CITE = re.compile(r"\[?(IMG-\d{4})\]?")

# ---------------------------------------------------------------- giao diện: theme + CSS
THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.emerald,
    secondary_hue=gr.themes.colors.orange,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Be Vietnam Pro"), "Segoe UI", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#F3FAF7",
    block_border_color="#DCEFE7",
    block_shadow="none",
    button_primary_background_fill="#059669",
    button_primary_background_fill_hover="#047857",
    button_primary_text_color="#FFFFFF",
)

CSS = """
.gradio-container { max-width: 1320px !important; margin: 0 auto !important; }
footer { display: none !important; }
#lw-header { display: flex; align-items: center; gap: 16px; padding: 18px 22px; margin-bottom: 4px;
  background: #FFFFFF; border: 1px solid #DCEFE7; border-radius: 16px; }
#lw-header .logo { width: 44px; height: 44px; flex: none; border-radius: 12px; background: #059669;
  display: flex; align-items: center; justify-content: center; }
#lw-header .title { flex: 1; min-width: 0; }
#lw-header h1 { margin: 0; font-size: 1.45rem; font-weight: 700; color: #0F172A; letter-spacing: -0.01em; }
#lw-header p { margin: 2px 0 0; color: #475569; font-size: 0.92rem; }
#lw-header .badges { margin-left: auto; display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end;
  max-width: 46%; }
.lw-badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
  font-size: 0.78rem; font-weight: 600; background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0;
  white-space: nowrap; }
.lw-badge.gray { background: #F1F5F9; color: #334155; border-color: #E2E8F0; }
.lw-dot { width: 7px; height: 7px; border-radius: 50%; background: #10B981; }

#lw-chat { border-radius: 16px !important; }
.lw-cite { display: inline-block; margin: 0 2px; padding: 0 8px; border-radius: 999px; font-size: 0.8em;
  font-weight: 600; line-height: 1.7; background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0;
  font-family: "JetBrains Mono", Consolas, monospace; white-space: nowrap; }
.lw-intent { display: inline-block; margin-bottom: 6px; padding: 1px 9px; border-radius: 999px; font-size: 0.78em;
  font-weight: 600; background: #FFF7ED; color: #C2410C; border: 1px solid #FED7AA; }
.lw-refuse { margin-top: 8px; padding: 8px 12px; border-radius: 10px; background: #FFF7ED;
  border-left: 3px solid #EA580C; color: #7C2D12; font-size: 0.9em; }
.lw-conflict { margin-top: 8px; padding: 8px 12px; border-radius: 10px; background: #FEF2F2;
  border-left: 3px solid #DC2626; color: #7F1D1D; font-size: 0.9em; }
.lw-meta { margin-top: 8px; color: #64748B; font-size: 0.78em; }

#lw-input textarea { font-size: 1rem !important; }
#lw-send { min-width: 110px; }

.lw-card { background: #FFFFFF; border: 1px solid #DCEFE7; border-radius: 16px; padding: 16px 18px; }
.lw-card h3 { margin: 0 0 10px; font-size: 0.8rem; font-weight: 700; color: #64748B; text-transform: uppercase;
  letter-spacing: 0.06em; }
.lw-ctx-name { font-size: 1.02rem; font-weight: 600; color: #0F172A; }
.lw-ctx-empty { color: #94A3B8; font-style: italic; }
.lw-ctx-hint { margin-top: 4px; color: #64748B; font-size: 0.82rem; }
.lw-stats { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.lw-stat { background: #F8FCFA; border: 1px solid #E6F4EE; border-radius: 12px; padding: 10px 12px; }
.lw-stat b { display: block; font-size: 1.25rem; color: #047857; font-weight: 700; }
.lw-stat span { font-size: 0.76rem; color: #64748B; line-height: 1.3; display: block; }

#lw-tabs { border-radius: 16px; }
.lw-acc { background: #FFFFFF !important; border: 1px solid #DCEFE7 !important; border-radius: 16px !important; }
.lw-footer { margin-top: 6px; padding: 10px 4px; color: #64748B; font-size: 0.82rem; text-align: center; }
@media (max-width: 900px) { #lw-header .badges { display: none; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
"""

# giao diện được thiết kế cho nền sáng: bỏ chế độ tối tự động của Gradio
JS_LIGHT = "() => { document.body.classList.remove('dark'); }"

LOGO = ('<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M20.59 13.41 13.42 20.58a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/>'
        '<circle cx="7" cy="7" r="1.5"/><path d="M11 13l2 2 4-4"/></svg>')
HEADER = f"""
<div id="lw-header">
  <div class="logo">{LOGO}</div>
  <div class="title">
    <h1>LabelWise</h1>
    <p>Trợ lý đọc nhãn thực phẩm có dẫn chứng</p>
  </div>
  <div class="badges">
    <span class="lw-badge"><span class="lw-dot"></span>Multimodal RAG</span>
    <span class="lw-badge gray">Qwen2.5-1.5B + Qwen3-VL-2B</span>
    <span class="lw-badge gray">3.539 ảnh · 1.451 sản phẩm</span>
  </div>
</div>
"""
STATS = """
<div class="lw-card">
  <h3>Kết quả đánh giá</h3>
  <div class="lw-stats">
    <div class="lw-stat"><b>88,7%</b><span>trả lời đúng trên hai bộ đánh giá mới</span></div>
    <div class="lw-stat"><b>89,7%</b><span>quyết định từ chối đúng (bộ chính)</span></div>
    <div class="lw-stat"><b>0,84 / 0,81</b><span>precision / recall trích dẫn</span></div>
    <div class="lw-stat"><b>~2,6 s</b><span>thời gian trả lời trung vị (GPU)</span></div>
  </div>
</div>
"""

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
    # chạy thử một câu: lần gọi đầu của bộ dịch, CUDA kernel, bảng tên SP (khớp tên) tốn ~10–20 s nếu để người dùng chờ
    t0 = time.perf_counter()
    p.answer("Coca-Cola có bao nhiêu đường trên 100 ml?", preset("B5", app_fixes=True, ctx_only=True))
    return f"Đã nạp sẵn {len(REGISTRY.loaded)} mô hình, chạy thử 1 câu mất {time.perf_counter() - t0:.1f} s."


def chip(img_id: str) -> str:
    return f'<span class="lw-cite">{img_id}</span>'


def render_answer(res, cfg_name: str, secs: float) -> str:
    """Câu trả lời dạng HTML: nhãn ý định, trích dẫn thành chip, khung từ chối / mâu thuẫn, dòng thời gian."""
    parts = []
    if res.intent != "label":
        parts.append(f'<span class="lw-intent">Nhận diện: {html.escape(INTENT_VI.get(res.intent, res.intent))}</span>')
    body = html.escape(res.answer).replace("\n", "<br>")
    body = CITE.sub(lambda m: chip(m.group(1)), body)
    parts.append(f"<div>{body}</div>")
    missing = [c for c in res.citations if c not in res.answer]
    if missing and not res.abstained:
        parts.append('<div class="lw-meta">Nguồn: ' + " ".join(chip(c) for c in missing) + "</div>")
    if res.abstained and res.reason and res.intent not in NO_REFUSE_BOX:
        reason = REASON_VI.get(res.intent) or re.sub(r"^\[[a-z_]+\]\s*", "", res.reason)  # bỏ mã nội bộ "[injection]"
        if res.conflicts and "mâu thuẫn" in reason:  # chi tiết đã nằm trong hộp mâu thuẫn bên dưới, không lặp lại
            reason = "nhãn và dữ liệu sản phẩm mâu thuẫn nhau"
        parts.append(f'<div class="lw-refuse"><b>Từ chối trả lời.</b> Lý do: {html.escape(reason)}</div>')
    if res.conflicts:
        parts.append('<div class="lw-conflict"><b>Mâu thuẫn giữa nhãn và dữ liệu:</b> '
                     + html.escape("; ".join(res.conflicts)) + "</div>")
    fb = next((s["llm_fallback"] for s in res.trace if s.get("llm_fallback")), None)
    if fb:  # chọn Gemini nhưng không gọi được (hết lượt, mất mạng, thiếu khóa) -> đã trả lời bằng Qwen
        parts.append(f'<div class="lw-meta">Gemini không dùng được ({html.escape(fb)}), '
                     f'câu này được trả lời bằng Qwen2.5-1.5B chạy máy.</div>')
    n = len(res.citations)
    parts.append(f'<div class="lw-meta">{cfg_name} · {f"{secs:.1f}".replace(".", ",")} s · {n} ảnh được trích dẫn</div>')
    return "".join(parts)


def ctx_html(ctx) -> str:
    name = (f'<div class="lw-ctx-name">{html.escape(ctx)}</div>' if ctx
            else '<div class="lw-ctx-empty">Chưa có sản phẩm nào</div>')
    return ('<div class="lw-card"><h3>Đang nói về</h3>' + name
            + '<div class="lw-ctx-hint">Câu hỏi nối tiếp như "Còn chất béo thì sao?" sẽ dùng sản phẩm này.</div></div>')


def ask(question, cfg_name, top_k, threshold, llm, use_guard, history, ctx):
    history = history or []
    question = (question or "").strip()
    if not question:
        return (history, gr.skip(), gr.skip(), "", ctx, ctx_html(ctx), gr.skip())
    cfg = preset(cfg_name, top_k=int(top_k), abstain_threshold=float(threshold), llm=llm, guard=bool(use_guard),
                 ctx_only=True, app_fixes=True)
    # ngữ cảnh hội thoại: sản phẩm của lượt trước, dùng khi câu nối tiếp không nêu tên ("Còn chất béo thì sao?")
    t0 = time.perf_counter()
    ctx_in = ctx if use_guard else None
    res = pipe().answer(question, cfg, context=ctx_in)
    secs = time.perf_counter() - t0
    flow = FV.render(FV.result_dict(pipe(), res, secs, cfg.llm, cfg.top_k, cfg.guard, ctx_in), *n_kb())
    if res.products and not res.abstained:
        ctx = res.products[0].get("product_name") or ctx

    # sanitize_html=False để hiện chip trích dẫn: mọi văn bản người dùng và mô hình đều được escape trước
    history = history + [{"role": "user", "content": html.escape(question)},
                         {"role": "assistant", "content": render_answer(res, cfg_name, secs)}]

    cited = set(res.citations)
    gallery = []
    for e in res.evidence:
        mark = "★ " if e["img_id"] in cited else ""
        gallery.append((str(ROOT / e["image_path"]), f"{mark}{e['img_id']} · {e['image_type']} · {e['score']}"))
    gallery.sort(key=lambda g: not g[1].startswith("★"))

    ev = pd.DataFrame([{
        "ID": ("★ " if e["img_id"] in cited else "") + e["img_id"], "loại": e["image_type"], "score": e["score"],
        "caption / VQA": " | ".join(x for x in (e["caption"], e["vqa"]) if x),
        "OCR (trích)": e["ocr"][:200], "metadata": e["metadata"][:200], "nguồn": e["source"]}
        for e in res.evidence]) if res.evidence else pd.DataFrame(columns=["ID"])
    return (history, gr.update(value=gallery, visible=bool(gallery)), ev, "", ctx, ctx_html(ctx), flow)


def n_kb() -> tuple[int, int]:
    m = pipe().meta
    return len(m), int(m.product_id.nunique())


FLOW_EXAMPLES = FV.load_examples()


def show_example(label):
    d = next((x["result"] for x in FLOW_EXAMPLES if f'{x["id"]} · {x["label"]}' == label), None)
    return FV.render(d, *n_kb())


def build() -> gr.Blocks:
    with gr.Blocks(title="LabelWise – Trợ lý đọc nhãn thực phẩm") as demo:
        gr.HTML(HEADER)
        with gr.Row(equal_height=False):
            with gr.Column(scale=7):
                chat = gr.Chatbot(height=460, label="Hỏi đáp", elem_id="lw-chat", sanitize_html=False,
                                  placeholder="<b>Hỏi về dinh dưỡng, thành phần, dị ứng hoặc thông tin in trên nhãn.</b>"
                                              "<br>Mỗi câu trả lời đều trích dẫn ảnh nhãn làm bằng chứng.")
                with gr.Row(equal_height=True):
                    q = gr.Textbox(placeholder="Ví dụ: Coca-Cola có bao nhiêu đường trên 100 ml?", show_label=False,
                                   container=False, scale=6, elem_id="lw-input", lines=1, max_lines=4, autofocus=True)
                    send = gr.Button("Hỏi", variant="primary", scale=1, elem_id="lw-send")
                    clear = gr.Button("Xóa", variant="secondary", scale=1)
                gr.Examples(EXAMPLES, inputs=q, label="Câu hỏi mẫu", examples_per_page=8)
            with gr.Column(scale=3, min_width=300):
                ctx_md = gr.HTML(ctx_html(None))
                gr.HTML(STATS)
                with gr.Accordion("Cài đặt hệ thống", open=False, elem_classes="lw-acc"):
                    cfg = gr.Dropdown(CONFIGS, value="B5", label="Cấu hình",
                                      info="B0 không dùng RAG … B5 hệ thống đầy đủ")
                    top_k = gr.Slider(1, 5, value=3, step=1, label="Số sản phẩm đưa vào ngữ cảnh (Top-K)")
                    thr = gr.Slider(0.0, 0.9, value=0.0, step=0.01, label="Ngưỡng từ chối",
                                    info="Độ tin cậy tối thiểu của sản phẩm top-1")
                    llm = gr.Dropdown(LLM_CHOICES, value=LLMS[0], label="Mô hình sinh câu trả lời",
                                      info="Gemini là lựa chọn phụ: gửi câu hỏi và bằng chứng tới Google, cần "
                                           "GEMINI_API_KEY trong file .env; mọi số liệu đánh giá đo trên Qwen2.5-1.5B")
                    use_guard = gr.Checkbox(value=True, label="Lọc câu hỏi thực tế",
                                            info="Lạc đề, chèn lệnh, hỏi giá, sức khỏe, thiếu tên, không dấu")
        with gr.Tabs(elem_id="lw-tabs"):
            with gr.Tab("Bằng chứng"):
                gr.Markdown("Ảnh có dấu ★ là ảnh được trích dẫn trong câu trả lời.")
                gallery = gr.Gallery(columns=6, height=250, show_label=False, object_fit="cover", preview=False,
                                     visible=False)
                ev = gr.Dataframe(label="Bảng bằng chứng", wrap=True)
            with gr.Tab("Luồng xử lý"):
                gr.Markdown("Dữ liệu chảy qua pipeline cho **câu vừa hỏi** ở khung chat. Muốn xem nhanh các tình huống "
                            "khác (từ chối, hỏi lại, hỏi nối tiếp…), chọn một ví dụ chạy sẵn.")
                ex = gr.Dropdown([f'{x["id"]} · {x["label"]}' for x in FLOW_EXAMPLES], value=None,
                                 label="Ví dụ chạy sẵn", container=True, elem_id="lw-flow-ex")
                flow = gr.HTML(FV.render(None), elem_id="lw-flow")
        gr.HTML(f'<div class="lw-footer">{FOOTER}</div>')

        ctx = gr.State(None)  # sản phẩm đang nói tới trong hội thoại
        outs = [chat, gallery, ev, q, ctx, ctx_md, flow]
        ex.change(show_example, ex, flow)
        ins = [q, cfg, top_k, thr, llm, use_guard, chat, ctx]
        send.click(ask, ins, outs)
        q.submit(ask, ins, outs)
        clear.click(lambda: ([], gr.update(value=[], visible=False), None, "", None, ctx_html(None), FV.render(None)),
                    None, outs)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if not a.no_warmup:
        print(warmup(), flush=True)
    build().queue(max_size=16).launch(server_port=a.port, allowed_paths=[str(ROOT / "data" / "raw")],
                                      theme=THEME, css=CSS + FV.CSS, js=JS_LIGHT)


if __name__ == "__main__":
    main()
