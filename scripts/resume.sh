#!/usr/bin/env bash
# Chạy tiếp sau khi máy khởi động lại (01/12 15:20): VLM phần cần cho quyết định -> chuỗi buổi tối.
# Mọi bước đều tiếp tục từ chỗ dừng (VLM bỏ qua ảnh đã đọc). Log: results/log_vlm.txt, results/log_evening.txt
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
echo "[$(date +%H:%M:%S)] 8'. (chạy lại) VLM cho SP nhóm không-metadata + dev (đủ để quyết định bật VLM)" >> results/log_vlm.txt
python -m src.offline.vlm_extract run dec >> results/log_vlm.txt 2>&1
echo "[$(date +%H:%M:%S)] XONG3 (bỏ bước 9 cũ: quyết định VLM nay dùng cấu hình cuối trong evening.sh)" >> results/log_vlm.txt
bash scripts/evening.sh > results/log_evening.txt 2>&1
