"""Vẽ sơ đồ kiến trúc (Hình 1 của báo cáo) ra results/figures/kien_truc.png.

    python docs/ve_kien_truc.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "kien_truc.png"
plt.rcParams["font.family"] = "Arial"
OFF, ON, STORE, RES = "#E8F0FB", "#FFF4E0", "#E6F4EA", "#FCE8E6"
EDGE = {OFF: "#2F5597", ON: "#B26A00", STORE: "#2E7D32", RES: "#B3261E"}

fig, ax = plt.subplots(figsize=(16, 9.6), dpi=150)
ax.set_xlim(0, 160)
ax.set_ylim(0, 96)
ax.axis("off")


def box(x, y, w, h, title, sub="", fc=OFF):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=EDGE[fc], lw=1.6))
    ax.text(x + w / 2, y + h / 2 + (2.3 if sub else 0), title, ha="center", va="center", fontsize=11.5, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 2.4, sub, ha="center", va="center", fontsize=8.6, color="#333",
                linespacing=1.3)
    return (x, y, w, h)


def arrow(p1, p2, color="#444", ls="-", rad=0.0, lw=1.6):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=16,
                                                      connectionstyle=f"arc3,rad={rad}"))


def right(a, b):
    arrow((a[0] + a[2] + 0.5, a[1] + a[3] / 2), (b[0] - 0.5, b[1] + b[3] / 2))


def left(a, b):
    arrow((a[0] - 0.5, a[1] + a[3] / 2), (b[0] + b[2] + 0.5, b[1] + b[3] / 2))


def lane(y, h, label, color):
    ax.add_patch(FancyBboxPatch((1, y), 158, h, boxstyle="round,pad=0,rounding_size=2", fc="none", ec=color, lw=1.2,
                                ls="--"))
    ax.text(3, y + h - 2.2, label, fontsize=13, weight="bold", color=color, va="top")


# luồng offline
lane(66, 27, "LUỒNG OFFLINE (chạy một lần)", EDGE[OFF])
w, h, y = 19.5, 13, 69
xs = [4 + i * 22.3 for i in range(7)]
off = [box(xs[0], y, w, h, "Dữ liệu", "OFF quốc tế, OFF VN,\nViFoodLabel, tự chụp"),
       box(xs[1], y, w, h, "Kiểm tra ảnh", "độ nét, độ sáng,\nđộ phân giải → quality"),
       box(xs[2], y, w, h, "OCR", "EasyOCR; VietOCR\ncho ảnh tự chụp"),
       box(xs[3], y, w, h, "Caption", "BLIP captioning"),
       box(xs[4], y, w, h, "VLM đọc nhãn", "Qwen3-VL-2B → JSON\n(vòng 2)"),
       box(xs[5], y, w, h, "Embedding", "CLIP ViT-B/32 (ảnh)\ne5-base (văn bản)"),
       box(xs[6], y, w, h, "Lưu trữ", "FAISS clip + text,\nmetadata, cache", fc=STORE)]
for a, b in zip(off, off[1:]):
    right(a, b)

# luồng online: hàng trên đi sang phải, hàng dưới đi sang trái
lane(2, 61, "LUỒNG ONLINE (mỗi câu hỏi)", EDGE[ON])
w2, h2, r1, r2 = 22, 14, 41, 9
c = [4.5 + i * 25.4 for i in range(6)]
q = box(c[0], r1, w2, h2, "Câu hỏi", "tiếng Việt hoặc tiếng Anh,\nngữ cảnh hội thoại", fc=ON)
g = box(c[1], r1, w2, h2, "Guard", "chuẩn hóa, định tuyến ý định;\nchặn lạc đề, chèn lệnh, giá", fc=ON)
cl = box(c[2], r1, w2, h2, "Phân loại + dịch", "loại câu hỏi;\nopus-mt vi→en cho CLIP", fc=ON)
rt = box(c[3], r1, w2, h2, "Tìm kiếm lai", "CLIP + e5 Top-20 theo\nproduct_id; ứng viên theo tên", fc=ON)
rr = box(c[4], r1, w2, h2, "Rerank", "0,5 tìm kiếm + 0,1 BLIP-ITM\n+ 0,4 cross-encoder + tên", fc=ON)
nc = box(c[5], r1, w2, h2, "Độ phủ tên", "dưới 0,6: name_rescue\nhoặc từ chối", fc=ON)
ev = box(c[5], r2, w2, h2, "Bằng chứng", "mở rộng theo product_id;\nOCR, caption, VQA, metadata", fc=ON)
kf = box(c[4], r2, w2, h2, "Key facts, mâu thuẫn", "trích giá trị được hỏi;\nso metadata với nhãn", fc=ON)
llm = box(c[3], r2, w2, h2, "LLM", "Qwen2.5-1.5B-Instruct,\nchỉ dùng bằng chứng", fc=ON)
pc = box(c[2], r2, w2, h2, "Hậu kiểm", "số liệu và trích dẫn;\nfact_answer", fc=ON)
out = box(c[1], r2, w2, h2, "Trả lời [IMG-xxxx]", "hoặc từ chối có lý do", fc=RES)
ui = box(c[0], r2, w2, h2, "Gradio", "chat, gallery, bảng\nbằng chứng, trace", fc=RES)
for a, b in [(q, g), (g, cl), (cl, rt), (rt, rr), (rr, nc)]:
    right(a, b)
arrow((nc[0] + w2 / 2, r1 - 0.5), (ev[0] + w2 / 2, r2 + h2 + 0.5))
for a, b in [(ev, kf), (kf, llm), (llm, pc), (pc, out), (out, ui)]:
    left(a, b)

# guard trả lời ngay câu ngoài phạm vi
arrow((g[0] + w2 / 2, r1 - 0.5), (out[0] + w2 / 2, r2 + h2 + 0.5), color=EDGE[RES], ls="--", lw=1.4)
ax.text(g[0] + w2 / 2 + 1, (r1 + r2 + h2) / 2, "ngoài phạm vi:\ntrả lời ngay", fontsize=9, color=EDGE[RES],
        va="center")
# lưu trữ offline cấp cho tìm kiếm và bảng bằng chứng
arrow((xs[6] + 4, y - 0.5), (rt[0] + w2 / 2 + 4, r1 + h2 + 0.5), color=EDGE[STORE], ls="--", rad=-0.1, lw=1.4)
arrow((xs[6] + w - 3, y - 0.5), (ev[0] + w2 / 2 + 3, r2 + h2 + 0.5), color=EDGE[STORE], ls="--", rad=-0.25, lw=1.4)
ax.text(122, 55.5, "index, OCR, VLM, cache", fontsize=9, color=EDGE[STORE], ha="left")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
