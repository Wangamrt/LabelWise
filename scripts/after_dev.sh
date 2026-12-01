#!/usr/bin/env bash
# Thử LLM lớn hơn (Qwen2.5-3B) trên bộ DEV; mô hình phụ chạy CPU để vừa 8 GB VRAM. Log: results/log_after.txt
set -u
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
DEV="--questions eval/questions_dev.jsonl --runs-dir results/dev_runs"
echo "[$(date +%H:%M:%S)] 4. Mốc mới v4 (code sau các sửa 18–21, metadata VietOCR) rồi các biến thể"
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4
python -m src.eval.run_eval B4 $DEV --tag dev_B4_v4
echo "[$(date +%H:%M:%S)] 4. Qwen2.5-3B trên dev"
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_qwen3b --set llm=qwen2.5-3b --aux-cpu
echo "[$(date +%H:%M:%S)] 5. Ngưỡng từ chối 0 và bỏ dịch (A10/A12 gợi ý) trên dev"
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_thr0 --set abstain_threshold=0
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_notr --set translate=false
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_nolang --set lang_guard=false
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_ocrfb --set ocr_mode=fallback
LABELWISE_OCRFIX=1 python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_ocrfix
python -m src.eval.run_eval $DEV --summarize
echo "[$(date +%H:%M:%S)] 6. Nhóm câu không có metadata (bản nháp, chưa duyệt): VietOCR / EasyOCR / không OCR"
NM="--questions eval/questions_nometa_draft.jsonl --runs-dir results/nometa_runs"
python -m src.eval.run_eval B5 $NM --tag nm_B5_vietocr
LABELWISE_VARIANT=easyocr python -m src.eval.run_eval B5 $NM --tag nm_B5_easyocr
python -m src.eval.run_eval B5 $NM --tag nm_B5_noocr --set use_ocr=false
python -m src.eval.run_eval B4 $NM --tag nm_B4_vietocr
LABELWISE_OCRFIX=1 python -m src.eval.run_eval B5 $NM --tag nm_B5_vietocr_ocrfix
LABELWISE_OCRFIX=1 LABELWISE_VARIANT=easyocr python -m src.eval.run_eval B5 $NM --tag nm_B5_easyocr_ocrfix
python -m src.eval.run_eval $NM --summarize
echo "[$(date +%H:%M:%S)] XONG2"
