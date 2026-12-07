#!/usr/bin/env bash
# So bộ OCR trên DEV với cấu hình cuối (vòng 2). Không đụng kho chính thức (biến thể ghi ra file riêng).
#   hiện hành  : VietOCR cho ảnh tự chụp, EasyOCR cho phần còn lại (kho đang dùng cho mọi kết quả chính thức)
#   easyocr    : EasyOCR cho mọi ảnh (data/processed/metadata_easyocr.parquet, tạo ngày 01/12)
#   vnocr      : hiện hành + VietOCR cho ảnh OFF-VN
# Bộ dev: questions_dev (99 câu, có metadata) và questions_nometa_dev (62 câu, che metadata).
# Log: results/log_ocr_dev.txt
set -u
export PATH="$PWD/.venv/Scripts:$PATH"
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
set -a; . configs/final.env; set +a
R=results/ocr_dev_runs
DEV="--questions eval/questions_dev.jsonl --runs-dir $R"
NM="--questions eval/questions_nometa_dev.jsonl --runs-dir $R"
log "1. Dev: OCR hiện hành và EasyOCR"
python -m src.eval.run_eval B5 $DEV --tag dev_cur
LABELWISE_VARIANT=easyocr python -m src.eval.run_eval B5 $DEV --tag dev_easyocr
python -m src.eval.run_eval B5 $NM --tag nm_cur
LABELWISE_VARIANT=easyocr python -m src.eval.run_eval B5 $NM --tag nm_easyocr
log "2. VietOCR cho ảnh OFF-VN (~252 ảnh)"
python -m src.offline.run_ocr_vietocr off --vn-only
python -m src.offline.make_ocr_variant vnocr cache/ocr/off_vn_vietocr.parquet --sources OFF-VN
log "3. Dev: biến thể vnocr"
LABELWISE_VARIANT=vnocr python -m src.eval.run_eval B5 $DEV --tag dev_vnocr
LABELWISE_VARIANT=vnocr python -m src.eval.run_eval B5 $NM --tag nm_vnocr
log "XONG"
