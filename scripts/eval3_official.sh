#!/usr/bin/env bash
# eval3: bộ đánh giá MỚI thứ hai, làm sau khi đã chốt cấu hình cuối (vòng 2). Chạy MỘT lần sau khi đã duyệt tay và
# import eval/questions_eval3.jsonl; báo cáo kết quả dù cao hay thấp, không chỉnh hệ thống theo eval3.
# Cấu hình giống hệt scripts/round2_official.sh. Log: results/log_eval3_official.txt (~25 phút GPU).
set -u
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
[ -f eval/questions_eval3.jsonl ] || { log "THIẾU eval/questions_eval3.jsonl — duyệt eval3 trước"; exit 1; }
R2="vlm_pack=true"
E3="--questions eval/questions_eval3.jsonl --runs-dir results/eval3_runs"
log "0. VLM: ảnh nhãn + bao bì của SP eval3 (bỏ qua ảnh đã đọc)"
python -m src.offline.vlm_extract run eval3
python -m src.offline.vlm_extract pack
log "1. B1 và B5 vòng 1 (không VLM)"
LABELWISE_VLM=0 python -m src.eval.run_eval B1 $E3
LABELWISE_VLM=0 python -m src.eval.run_eval B5 $E3 --tag B5_v1
log "2. B5 vòng 2 (cấu hình cuối) và Oracle vòng 2"
LABELWISE_VLM=fallback python -m src.eval.run_eval B5 $E3 --tag B5_r2 --set $R2
LABELWISE_VLM=fallback python -m src.eval.run_eval Oracle $E3 --tag Oracle_r2 --set $R2
python -m src.eval.run_eval --summarize $E3
python -m src.eval.eval23_combined
log "XONG eval3"
