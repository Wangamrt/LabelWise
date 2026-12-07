"""Áp cấu hình cuối (chọn trên DEV, 01/12/2026 — xem docs/ghi_chu_thuc_nghiem.md mục 30–37) trước lần chạy chính thức.

    python scripts/apply_final_config.py --vlm      # nếu dev_B5_v4_vlm thắng dev_B5_v4 -> bật VLM
    python scripts/apply_final_config.py --no-vlm

Chỉ chạy SAU KHI các lần đo VLM trong after_vlm.sh xong (chúng so với mốc dùng mặc định cũ). Chạy lại nhiều lần
vẫn an toàn (idempotent).

Phân bổ theo bước của pipeline để bảng B0–B5 vẫn cho thấy đóng góp từng bước:
  - mặc định mọi cấu hình: ngưỡng từ chối cross-encoder 0 (dev: 76,0% -> 82,7%, vẫn từ chối đủ 24/24)
  - B3, B4, B5 (bước retrieval/rerank): name_cands=5 (ứng viên theo tên)
  - B5 (trả lời + từ chối): fact_answer, name_rescue, guard   |   Oracle: fact_answer, guard
  - B0, B1, B2 giữ nguyên làm đường cơ sở
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sub(s: str, a: str, b: str) -> str:
    if b in s:
        return s  # đã áp
    assert s.count(a) == 1, f"không tìm thấy đúng 1 chỗ: {a[:70]!r}"
    return s.replace(a, b)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--vlm", action="store_true")
    g.add_argument("--no-vlm", action="store_true")
    a = ap.parse_args()

    p = ROOT / "src" / "pipeline" / "rag.py"
    s = p.read_text(encoding="utf-8")
    s = sub(s, "    abstain_threshold: float = 0.01  # xác suất cross-encoder top-1; giữ 95% câu đúng trên tập dev (A10 quét đủ)",
            "    abstain_threshold: float = 0.0   # cross-encoder top-1 gần 0 cả với SP đúng; dev: 0,01 chặn nhầm 5 câu (A10)")
    s = sub(s, '''        "B3": Config(name="B3", strict_prompt=False,
                     **{**off, "use_itm": True, "use_ce": True, "use_name": True}),
        "B4": Config(name="B4", strict_prompt=False, check_conflict=False, postcheck=False, abstain=False),
        "B5": Config(name="B5"),
        "Oracle": Config(name="Oracle"),''',
            '''        "B3": Config(name="B3", strict_prompt=False, name_cands=5,
                     **{**off, "use_itm": True, "use_ce": True, "use_name": True}),
        "B4": Config(name="B4", strict_prompt=False, check_conflict=False, postcheck=False, abstain=False,
                     name_cands=5),
        # cấu hình cuối, chọn trên dev (ghi chú mục 30–37): dev answer_hit 96,0%, từ chối đúng 98,0%
        "B5": Config(name="B5", name_cands=5, fact_answer=True, name_rescue=True, guard=True),
        "Oracle": Config(name="Oracle", fact_answer=True, guard=True),''')
    p.write_text(s, encoding="utf-8")

    p = ROOT / "app" / "app.py"
    s = p.read_text(encoding="utf-8")
    s = sub(s, 'thr = gr.Slider(0.0, 0.9, value=0.01,', 'thr = gr.Slider(0.0, 0.9, value=0.0,')
    p.write_text(s, encoding="utf-8")

    env = ROOT / "configs" / "final.env"
    env.write_text("# cấu hình dữ liệu cuối cho scripts/official.sh (chọn trên dev, 01/12/2026)\n"
                   f"LABELWISE_VLM={'1' if a.vlm else '0'}\n", encoding="utf-8")
    print(f"đã áp cấu hình cuối; {env.relative_to(ROOT)}: LABELWISE_VLM={'1' if a.vlm else '0'}")


if __name__ == "__main__":
    main()
