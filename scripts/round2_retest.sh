#!/usr/bin/env bash
# Thử lại #4 (mâu thuẫn theo số VLM) sau khi sửa lỗi kJ/kcal (tìm trên dev). Chạy sau round2_dev.sh.
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
set -a; . configs/final.env; set +a
echo "[$(date +%H:%M:%S)] thử lại #4 sau sửa kJ/kcal + bge kết hợp"
python -m src.eval.run_eval B5 --questions eval/questions_dev.jsonl --runs-dir results/dev_runs --tag dev_r2_vlmconf2 --set vlm_conflict=true
python -m src.eval.run_eval B5 --questions eval/questions_dev2.jsonl --runs-dir results/dev2_runs --tag dev2_vlmconf2 --set vlm_conflict=true
python -m src.eval.run_eval B5 --questions eval/questions_dev2.jsonl --runs-dir results/dev2_runs --tag dev2_bge --set ce_model=bge_reranker
echo "[$(date +%H:%M:%S)] XONG thử lại"
