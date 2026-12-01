#!/usr/bin/env bash
# Thử trên DEV (gọi từ after_vlm.sh giữa hai bước VLM; ~40 phút GPU). Mốc = ngưỡng từ chối 0 (thắng ở dev_B5_v4_thr0).
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
DEV="--questions eval/questions_dev.jsonl --runs-dir results/dev_runs"
T0="abstain_threshold=0"
echo "[$(date +%H:%M:%S)] 7b. Dev: từng cải tiến trên nền ngưỡng 0"
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_thr0_fact --set $T0 fact_answer=true
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_thr0_names --set $T0 name_cands=5
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_thr0_notr --set $T0 translate=false
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_thr0_rescue --set $T0 name_rescue=true
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v4_thr0_guard --set $T0 guard=true
echo "[$(date +%H:%M:%S)] 7c. Dev: kết hợp (ứng viên cấu hình cuối)"
python -m src.eval.run_eval B5 $DEV --tag dev_B5_v5 --set $T0 fact_answer=true name_cands=5 name_rescue=true guard=true
echo "[$(date +%H:%M:%S)] 7d. Câu hỏi thực tế (dev): không lọc / có lọc, cùng nền v5"
NZ="--questions eval/questions_noisy_dev.jsonl --runs-dir results/noisy_runs"
python -m src.eval.run_eval B5 $NZ --tag dev_noguard --set $T0 fact_answer=true name_cands=5 name_rescue=true guard=false
python -m src.eval.run_eval B5 $NZ --tag dev_guard --set $T0 fact_answer=true name_cands=5 name_rescue=true guard=true
python -m src.eval.noisy_report --runs-dir results/noisy_runs
python -m src.eval.run_eval $DEV --summarize
echo "[$(date +%H:%M:%S)] 7b–d xong"
