"""Vẽ sơ đồ pipeline chi tiết (25 bước, mô hình, dữ liệu ra, các lối từ chối) ra results/figures/pipeline_chi_tiet.png.

    python docs/ve_pipeline_chi_tiet.py

Danh mục bước khớp với tab "Luồng xử lý" của app (app/flow_view.py); thời gian là p50 trên bộ chính (báo cáo, Bảng 16).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "pipeline_chi_tiet.png"
plt.rcParams["font.family"] = "Arial"
INK, MUTE, LINE = "#0F172A", "#475569", "#CBD5E1"
OFF_FC, OFF_EC = "#EEF4FB", "#2F5597"
STORE_FC, STORE_EC = "#E6F4EA", "#2E7D32"
RED_FC, RED_EC = "#FFF1EC", "#C2410C"

fig, ax = plt.subplots(figsize=(20, 12.6), dpi=150)
ax.set_xlim(0, 200)
ax.set_ylim(0, 126)
ax.axis("off")


def rbox(x, y, w, h, fc, ec, lw=1.4, ls="-", r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))


def arrow(p1, p2, color="#334155", ls="-", rad=0.0, lw=1.5):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=15,
                                                      connectionstyle=f"arc3,rad={rad}"))


ax.text(3, 123.5, "LabelWise: pipeline chi tiết", fontsize=19, weight="bold", color=INK, va="center")
ax.text(66, 123.4, "offline chuẩn bị kho một lần · online 25 bước cho mỗi câu hỏi · ≈ thời gian trung vị (p50) "
        "của từng giai đoạn trên bộ chính", fontsize=10.5, color=MUTE, va="center")

# ------------------------------------------------------------------ offline
rbox(1, 95, 198, 25, "none", OFF_EC, lw=1.2, ls="--", r=2)
ax.text(3, 118, "LUỒNG OFFLINE  (chạy một lần, tốn hàng giờ GPU)", fontsize=12, weight="bold", color=OFF_EC, va="top")
off = [
    ("Dữ liệu", "4 nguồn · 3.539 ảnh\n1.451 sản phẩm\nOFF quốc tế, OFF VN,\nViFoodLabel, tự chụp"),
    ("Kiểm tra ảnh", "độ nét, độ sáng,\nđộ phân giải\n→ điểm quality"),
    ("Đọc chữ (OCR)", "EasyOCR\nVietOCR cho ảnh tự chụp\n(chọn theo CER trên dev)"),
    ("Mô tả & đọc nhãn", "BLIP caption: 1 câu / ảnh\nQwen3-VL-2B (VLM):\nbảng dinh dưỡng → JSON"),
    ("Văn bản đại diện", "tên + metadata + OCR\n+ caption + VLM\n→ 1 đoạn văn / ảnh"),
    ("Embedding", "CLIP ViT-B/32: ảnh → 512 số\nmultilingual-e5-base:\nvăn bản → 768 số"),
]
ow, oh, oy = 24.5, 16, 97.5
oxs = [3 + i * 27.3 for i in range(7)]
for i, (t, sub) in enumerate(off):
    rbox(oxs[i], oy, ow, oh, OFF_FC, OFF_EC)
    ax.text(oxs[i] + ow / 2, oy + oh - 2.6, t, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(oxs[i] + ow / 2, oy + oh / 2 - 2.2, sub, ha="center", va="center", fontsize=8.3, color=MUTE,
            linespacing=1.35)
    arrow((oxs[i] + ow + 0.3, oy + oh / 2), (oxs[i + 1] - 0.3, oy + oh / 2))
sx = oxs[6]
rbox(sx, oy, ow + 2.2, oh, STORE_FC, STORE_EC)
ax.text(sx + (ow + 2.2) / 2, oy + oh - 2.6, "Lưu trữ", ha="center", va="center", fontsize=10.5, weight="bold",
        color=INK)
ax.text(sx + (ow + 2.2) / 2, oy + oh / 2 - 2.2, "clip.faiss 6,9 MB\ntext.faiss 10,4 MB\nmetadata + cache OCR,\n"
        "caption, VLM", ha="center", va="center", fontsize=8.3, color=MUTE, linespacing=1.35)

# ------------------------------------------------------------------ online
rbox(1, 2, 198, 90, "none", "#B26A00", lw=1.2, ls="--", r=2)
ax.text(3, 90, "LUỒNG ONLINE  (mỗi câu hỏi, p50 2,6 s · p95 4,9 s)", fontsize=12, weight="bold", color="#B26A00",
        va="top")
# đầu vào
rbox(3, 80.6, 52, 6.4, "#FFFFFF", INK, lw=1.3)
ax.text(29, 83.8, "Câu hỏi (vi / en, có thể không dấu) + SP lượt trước", ha="center", va="center", fontsize=9.4,
        weight="bold", color=INK)

STAGES = [
    ("1 · Tiếp nhận", "≈ 0,13 s", "#059669", [
        ("1", "Lọc & định tuyến (guard)", "luật, regex; chuẩn hóa viết tắt,\nemoji, câu không dấu", False),
        ("2", "Kiểm tra hợp lệ", "câu rỗng hoặc dài > 500 ký tự", True),
        ("3", "Ngôn ngữ & loại câu", "vi / en; dinh dưỡng, thành phần,\nthông tin chung", False),
        ("4", "Dịch vi → en", "opus-mt-vi-en (cho CLIP, BLIP)", False)]),
    ("2 · Truy hồi", "≈ 0,02 s", "#0D9488", [
        ("5", "Tìm ảnh", "CLIP ViT-B/32 + FAISS", False),
        ("6", "Tìm văn bản nhãn", "multilingual-e5-base + FAISS", False),
        ("7", "Khớp tên sản phẩm", "rapidfuzz, thêm 5 SP khớp nhất", False)]),
    ("3 · Xếp hạng lại", "≈ 0,7 s", "#0891B2", [
        ("8", "Gộp điểm theo sản phẩm", "0,2 CLIP + 0,8 e5", False),
        ("9", "Rerank ảnh ↔ câu", "BLIP-ITM base", False),
        ("10", "Cross-encoder, trộn điểm", "mMiniLMv2 · 0,5 tìm + 0,1 ITM\n+ 0,4 CE + 0,5 khớp tên", False),
        ("11", "Ngữ cảnh hội thoại", "câu nối tiếp → SP lượt trước", True)]),
    ("4 · Kiểm tra tên", "≈ 0 ms", "#0284C7", [
        ("12", "Độ phủ tên", "rapidfuzz ≥ 85 · ngưỡng 0,6", False),
        ("13", "Khớp đủ tên", "đưa ứng viên đủ tên lên đầu", True),
        ("14", "name_rescue", "SP khác trong top-3 khớp ≥ 0,8", True),
        ("15", "Tên ngắn, duy nhất", "chỉ 1 SP có đủ các từ", True),
        ("16", "Nhiều SP khớp", "→ hỏi lại người dùng", True)]),
    ("5 · Bằng chứng", "≈ 0,02 s", "#D97706", [
        ("17", "Dựng bảng bằng chứng", "ảnh top-K + ảnh thành phần /\ndinh dưỡng · OCR, caption, VLM", False),
        ("18", "VQA có mục tiêu", "BLIP-VQA, câu về bao bì (0,44 s)", True),
        ("19", "Dò mâu thuẫn", "số trên nhãn ↔ metadata", False),
        ("20", "Key facts", "trích sẵn giá trị được hỏi", False)]),
    ("6 · Sinh câu trả lời", "≈ 1,5 s", "#EA580C", [
        ("21", "LLM", "Qwen2.5-1.5B (hoặc Gemini)\nsai ngôn ngữ → sinh lại / dịch", False),
        ("22", "Câu từ dữ kiện", "fact_answer: khi LLM trái key fact", True),
        ("23", "Câu nhà sản xuất", "tên công ty từ metadata", True)]),
    ("7 · Hậu kiểm", "≤ 6 ms", "#475569", [
        ("24", "Hậu kiểm", "mọi số phải có trong bằng chứng;\nmã [IMG-xxxx] phải là\nảnh bằng chứng thật", False),
        ("25", "Trả về giao diện", "câu trả lời, trích dẫn, trace", False)]),
]
OUTS = ["câu chuẩn hóa, ngôn ngữ,\nloại câu, bản tiếng Anh", "~20 sản phẩm ứng viên\n(từ 3.539 ảnh)",
        "top-3 sản phẩm\n+ điểm từng thành phần", "sản phẩm được chọn", "6–10 ảnh bằng chứng\n+ key facts → prompt",
        "câu trả lời nháp\ncó [IMG-xxxx]", "câu trả lời cuối\n+ 1–2 ảnh trích dẫn"]
REFUSE = {0: "Từ chối ngay, không gọi mô hình:\nlạc đề, chèn lệnh, hỏi giá,\nxin tư vấn y tế, câu rỗng",
          3: "Độ phủ < 0,6 → không có trong kho\nNhiều SP khớp → hỏi lại",
          4: "Mâu thuẫn chưa giải quyết\n→ không đưa con số",
          5: "LLM không tìm thấy trong\nbằng chứng → từ chối",
          6: "Số không có trong\nbằng chứng → từ chối"}

cw, gap, cy, ch = 25.4, 2.4, 37, 43
cxs = [3 + i * (cw + gap) for i in range(7)]
arrow((cxs[0] + cw / 2, 80.4), (cxs[0] + cw / 2, cy + ch + 0.3), color=INK)
for i, (name, t, col, steps) in enumerate(STAGES):
    x = cxs[i]
    rbox(x, cy, cw, ch, "#FFFFFF", col, lw=1.6)
    ax.add_patch(FancyBboxPatch((x, cy + ch - 6.2), cw, 6.2, boxstyle="round,pad=0,rounding_size=1.2", fc=col,
                                ec=col, lw=1.6))
    ax.text(x + 1.3, cy + ch - 3.1, name, ha="left", va="center", fontsize=10.5, weight="bold", color="white")
    ax.text(x + cw - 1.2, cy + ch - 3.1, t, ha="right", va="center", fontsize=8.5, color="white")
    yy = cy + ch - 8.6
    for num, title, sub, opt in steps:
        ax.add_patch(plt.Circle((x + 2.4, yy), 1.45, fc="white" if opt else col, ec=col, lw=1.2))
        ax.text(x + 2.4, yy, num, ha="center", va="center", fontsize=7.2, weight="bold",
                color=col if opt else "white")
        ax.text(x + 4.6, yy, title, ha="left", va="center", fontsize=8.6,
                weight="bold", color=INK)
        ax.text(x + 4.6, yy - 2.3, sub, ha="left", va="top", fontsize=7.4, color=MUTE, linespacing=1.3)
        yy -= 7.4 + 2.6 * sub.count("\n")
    if i < 6:
        arrow((x + cw + 0.2, cy + ch / 2), (cxs[i + 1] - 0.2, cy + ch / 2), color=INK, lw=1.7)
    # đầu ra từng giai đoạn
    rbox(x, 28.2, cw - 4.6, 7.2, "#F8FAFC", LINE, lw=1)
    ax.text(x + 1.2, 31.8, "ra:", ha="left", va="center", fontsize=7.6, weight="bold", color=col)
    ax.text(x + 4.4, 31.8, OUTS[i], ha="left", va="center", fontsize=7.8, color=INK, linespacing=1.25)
    # lối từ chối
    if i in REFUSE:
        rx, rw = (x + 6.5, cw - 6.5) if i == 6 else (x, cw)  # cột cuối chừa chỗ cho mũi tên kết quả
        rbox(rx, 16.3, rw, 9.6, RED_FC, RED_EC, lw=1.1)
        ax.text(rx + rw / 2 - 1.2, 21.1, REFUSE[i], ha="center", va="center", fontsize=7.6, color="#9A3412",
                linespacing=1.3)
        arrow((x + cw - 2.2, cy - 0.2), (x + cw - 2.2, 26.1), color=RED_EC, ls="--", lw=1.2)
        arrow((x + cw - 2.2, 16.1), (x + cw - 2.2, 12.9), color=RED_EC, ls="--", lw=1.2)

# kết quả
rbox(3, 4.5, 194, 8.2, "#ECFDF5", "#059669", lw=1.5)
ax.text(100, 8.6, "Gradio:  câu trả lời có trích dẫn [IMG-xxxx]  hoặc  từ chối / hỏi lại có lý do  ·  gallery ảnh trích dẫn, "
        "bảng bằng chứng  ·  tab Luồng xử lý (trace từng bước)", ha="center", va="center", fontsize=10.5,
        weight="bold", color="#065F46")
arrow((cxs[6] + 3.5, 28.0), (cxs[6] + 3.5, 12.9), color="#059669", lw=1.7)

# dữ liệu offline cấp cho online
arrow((sx + 6, oy - 0.3), (cxs[1] + cw - 3, cy + ch + 0.3), color=STORE_EC, ls="--", rad=-0.08, lw=1.3)
arrow((sx + 16, oy - 0.3), (cxs[4] + cw / 2 + 3, cy + ch + 0.3), color=STORE_EC, ls="--", rad=-0.12, lw=1.3)
ax.text(96, 84.6, "index FAISS", fontsize=8.8, color=STORE_EC, ha="center", style="italic")
ax.text(186, 87.0, "OCR, caption,\nVLM, metadata", fontsize=8.8, color=STORE_EC, ha="left", style="italic")

# chú thích
ax.add_patch(plt.Circle((150, 117), 1.3, fc="#64748B", ec="#64748B"))
ax.text(152.2, 117, "bước luôn chạy", fontsize=8.5, va="center", color=MUTE)
ax.add_patch(plt.Circle((170, 117), 1.3, fc="white", ec="#64748B", lw=1.2))
ax.text(172.2, 117, "bước chỉ chạy khi cần", fontsize=8.5, va="center", color=MUTE)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
