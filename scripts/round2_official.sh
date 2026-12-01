#!/usr/bin/env bash
# VÒNG 2 chính thức (báo cáo cách A: vòng 1 là kết quả chính; vòng 2 làm SAU khi đã thấy kết quả vòng 1, kèm bộ
# đánh giá MỚI eval2 chưa ai nhìn kết quả). Cấu hình vòng 2 chọn trên dev/dev2: cấu hình cuối vòng 1
# + VLM dự phòng (LABELWISE_VLM=fallback) + VLM đọc bao bì (vlm_pack). Bỏ: fact_num, bge, vlm_conflict, Qwen3.
# Điều kiện: đã import eval/questions_eval2.jsonl. Log: results/log_round2_official.txt (~40 phút GPU).
set -u
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
[ -f eval/questions_eval2.jsonl ] || { log "THIẾU eval/questions_eval2.jsonl — duyệt eval2 trước"; exit 1; }
R2="vlm_pack=true"
log "0. VLM: ảnh nhãn + bao bì cho SP của eval2 đã duyệt (bỏ qua ảnh đã đọc)"
python -m src.offline.vlm_extract run round2
python -m src.offline.vlm_extract pack
log "1. Bộ chính 232 câu: B5 vòng 2"
LABELWISE_VLM=fallback python -m src.eval.run_eval B5 --runs-dir results/runs_r2 --tag B5_r2 --set $R2
log "2. eval2 (75 câu MỚI): bảng B1, B4, B5 vòng 1, B5 vòng 2, Oracle vòng 2"
E2="--questions eval/questions_eval2.jsonl --runs-dir results/eval2_runs"
LABELWISE_VLM=0 python -m src.eval.run_eval B1 B4 $E2
LABELWISE_VLM=0 python -m src.eval.run_eval B5 $E2 --tag B5_v1
LABELWISE_VLM=fallback python -m src.eval.run_eval B5 $E2 --tag B5_r2 --set $R2
LABELWISE_VLM=fallback python -m src.eval.run_eval Oracle $E2 --tag Oracle_r2 --set $R2
log "3. Nhóm không-metadata + câu hỏi thực tế (test): B5 vòng 2"
LABELWISE_VLM=fallback python -m src.eval.run_eval B5 --questions eval/questions_nometa_all.jsonl --runs-dir results/nometa_final --tag B5_r2 --set $R2
LABELWISE_VLM=fallback python -m src.eval.run_eval B5 --questions eval/questions_noisy_test.jsonl --runs-dir results/noisy_final --tag test_r2 --set $R2
python -m src.eval.noisy_report --runs-dir results/noisy_final
python -m src.eval.report
log "XONG VÒNG 2 CHÍNH THỨC"
