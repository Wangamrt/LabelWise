#!/usr/bin/env bash
# VLM toàn kho (qua đêm, ~16–17 giờ; chỉ phục vụ app demo, không ảnh hưởng số liệu đánh giá).
# Bỏ qua ảnh đã đọc; dừng lúc nào cũng được, chạy lại sẽ tiếp tục. Không chạy cùng lúc với việc GPU khác.
# Chạy: bash scripts/overnight_kb.sh > results/log_kb.txt 2>&1
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
echo "[$(date +%H:%M:%S)] VLM toàn kho"
python -m src.offline.vlm_extract run kb
echo "[$(date +%H:%M:%S)] XONG KB"
