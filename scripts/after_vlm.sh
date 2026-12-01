#!/usr/bin/env bash
# O2: VLM đọc nhãn ra JSON (offline) rồi đo trên trường dinh dưỡng, dev và nhóm không-metadata. Log: results/log_vlm.txt
set -u
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
DEV="--questions eval/questions_dev.jsonl --runs-dir results/dev_runs"
NM="--questions eval/./././questions_nometa.jsonl --runs-dir results/nometa_runs"
echo "[$(date +%H:%M:%S)] 7. VLM trích JSON: split test ViFoodLabel + đánh giá trường"
python -m src.offline.vlm_extract run vfl-test
python -m src.offline.vlm_extract eval
# móc: việc GPU chen vào giữa (vd đánh giá câu hỏi thực tế); file viết sau, chỉ chạy nếu có
[ -f scripts/hook_noisy.sh ] && bash scripts/hook_noisy.sh
echo "[$(date +%H:%M:%S)] 8. VLM trích JSON: ảnh của SP trong các bộ câu hỏi (~478 ảnh)"
python -m src.offline.vlm_extract run qa
echo "[$(date +%H:%M:%S)] 9. Đo trên câu trả lời"
LABELWISE_VLM=1 python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_vlm
LABELWISE_VLM=1 python -m src.eval.run_eval B5 $NM --tag nm_B5_vietocr_vlm
LABELWISE_VLM=1 LABELWISE_OCRFIX=1 python -m src.eval.run_eval B5 $NM --tag nm_B5_vietocr_vlm_ocrfix
python -m src.eval.run_eval $DEV --summarize
python -m src.eval.run_eval $NM --summarize
echo "[$(date +%H:%M:%S)] XONG3"
