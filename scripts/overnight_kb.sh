#!/usr/bin/env bash
# Sau lần chạy chính thức (01/12). Dev cho thấy VLM giúp khi THIẾU metadata (+17,7 điểm) nhưng hại khi CÓ metadata
# (−6,7 điểm) -> đánh giá chế độ VLM dự phòng (LABELWISE_VLM=fallback: chỉ dùng VLM cho SP thiếu dữ liệu cấu trúc).
# VLM toàn kho chỉ chạy khi cấu hình cuối bật VLM luôn (=1); ở chế độ dự phòng chỉ cần SP thiếu dữ liệu (run gaps). Log: results/log_kb.txt
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
# lưới an toàn: nếu canh chừng bộ nhớ đã dừng tiến trình ablation, chạy nốt các ablation còn thiếu (bỏ qua cái đã có;
# không thử lại A11/Qwen 3B), rồi cập nhật báo cáo
echo "[$(date +%H:%M:%S)] kiểm tra ablation còn thiếu (chạy nốt nếu có)"
python -m src.eval.run_ablation --only A1 A2 A3 A4 A5 A6 A7 A8 A9 A10 A12 A14 A15 A16 A17 A18 A19
python -m src.eval.report
echo "[$(date +%H:%M:%S)] VLM dự phòng: dev / dev không-metadata / nhóm không-metadata chính thức"
LABELWISE_VLM=fallback python -m src.eval.run_eval B5 --questions eval/questions_dev.jsonl --runs-dir results/dev_runs --tag dev_B5_final_vlmfb
LABELWISE_VLM=fallback python -m src.eval.run_eval B5 --questions eval/questions_nometa_dev.jsonl --runs-dir results/nometa_dev_runs --tag nmd_final_vlmfb
LABELWISE_VLM=fallback python -m src.eval.run_eval B5 --questions eval/questions_nometa_all.jsonl --runs-dir results/nometa_final --tag B5_vlmfb
python -m src.eval.report
echo "[$(date +%H:%M:%S)] VLM dự phòng xong"
echo "[$(date +%H:%M:%S)] VLM cho SP thiếu dữ liệu cấu trúc (~90 ảnh, ~45 phút) — đủ cho app ở chế độ dự phòng"
python -m src.offline.vlm_extract run gaps
if ! grep -q "^LABELWISE_VLM=1" configs/final.env 2>/dev/null; then
  echo "[$(date +%H:%M:%S)] Cấu hình cuối KHÔNG bật VLM luôn -> bỏ qua VLM toàn kho (tiết kiệm ~20 giờ GPU)"
  exit 0
fi
echo "[$(date +%H:%M:%S)] VLM toàn kho"
python -m src.offline.vlm_extract run kb
echo "[$(date +%H:%M:%S)] XONG KB"
