#!/usr/bin/env bash
# Chuỗi thử cải tiến trên bộ DEV sau khi ablation lần 1 xong (01/12/2026). Chạy từ gốc repo:
#   bash scripts/after_ablation.sh
# Kết quả dev: results/dev_runs/*.jsonl + results/dev_runs/table.csv; log: results/log_after.txt
set -u
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
DEV="--questions eval/questions_dev.jsonl --runs-dir results/dev_runs"
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "1. Thử cấu hình trên dev (OCR EasyOCR hiện tại)"
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v3
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v3_top1 --set facts_top1=true
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v3_noname --set use_name=false name_abstain=0
python -m src.eval.run_eval B4 $DEV --tag dev_B4_v3

log "2. OCR lại ảnh tự chụp bằng EasyOCR + VietOCR"
python -m src.offline.run_ocr_vietocr self
cp data/processed/metadata.parquet data/processed/metadata_easyocr.parquet
cp cache/text.npy cache/text_easyocr.npy; cp cache/text.faiss cache/text_easyocr.faiss
python -m src.data.build_metadata --ocr vietocr
python -m src.offline.embed text
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v3_vietocr
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v3_vietocr_top1 --set facts_top1=true

log "3. CER Qwen3-VL-2B"
python -m src.eval.ocr_cer e2e qwen3vl
python -m src.eval.ocr_cer report
python -m src.eval.run_eval $DEV --summarize
log "XONG"
