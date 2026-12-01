#!/usr/bin/env bash
# VLM toàn kho (qua đêm, ~19 giờ; chỉ phục vụ app demo, không ảnh hưởng số liệu đánh giá).
# Bỏ qua ảnh đã đọc; dừng lúc nào cũng được (lưu mỗi 10 ảnh), chạy lại sẽ tiếp tục. Không chạy cùng lúc với việc GPU khác.
# Thứ tự: ảnh tự chụp -> ViFoodLabel -> OFF-VN -> OFF-INTL, trong mỗi nguồn ảnh dinh dưỡng/thành phần trước
# (tới ~11 giờ sáng hôm sau đã xong toàn bộ nguồn tiếng Việt).
# Chạy: bash scripts/overnight_kb.sh > results/log_kb.txt 2>&1
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
if ! grep -q "^LABELWISE_VLM=1" configs/final.env 2>/dev/null; then
  echo "[$(date +%H:%M:%S)] Cấu hình cuối KHÔNG bật VLM (dev không cho thấy VLM giúp) -> bỏ qua VLM toàn kho"
  exit 0
fi
echo "[$(date +%H:%M:%S)] VLM toàn kho"
python -m src.offline.vlm_extract run kb
echo "[$(date +%H:%M:%S)] XONG KB"
