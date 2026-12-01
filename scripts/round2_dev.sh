#!/usr/bin/env bash
# VÒNG 2 – thử 5 hướng cải thiện trên DEV (sau khi đã thấy kết quả chính thức vòng 1; báo cáo theo cách A).
# Tự chạy sau chuỗi đêm (overnight_kb.sh). Log: results/log_round2.txt. Mỗi bước là một tiến trình riêng.
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
set -a; . configs/final.env; set +a
log "1. VLM: ảnh nhãn của SP dev2/eval2 (~137 ảnh) + đọc bao bì ảnh mặt trước (~37 ảnh)"
python -m src.offline.vlm_extract run round2
python -m src.offline.vlm_extract pack
DEV="--questions eval/questions_dev.jsonl --runs-dir results/dev_runs"
log "2. Dev (99 câu): mốc vòng 1 và từng hướng (#1 số liệu, #2 reranker bge, #4 mâu thuẫn VLM, #5 Qwen3-1.7B)"
python -m src.eval.run_eval B5 $DEV --tag dev_r2_base
python -m src.eval.run_eval B5 $DEV --tag dev_r2_factnum --set fact_num=true
python -m src.eval.run_eval B5 $DEV --tag dev_r2_bge --set ce_model=bge_reranker
python -m src.eval.run_eval B5 $DEV --tag dev_r2_vlmconf --set vlm_conflict=true
python -m src.eval.run_eval B5 $DEV --tag dev_r2_qwen3 --set llm=qwen3-1.7b
if [ -f eval/questions_dev2.jsonl ]; then
  D2="--questions eval/questions_dev2.jsonl --runs-dir results/dev2_runs"
  log "3. Dev2 (bao bì + mâu thuẫn, đã duyệt): mốc, #3 VLM bao bì, #4 mâu thuẫn VLM"
  python -m src.eval.run_eval B5 $D2 --tag dev2_base
  python -m src.eval.run_eval B5 $D2 --tag dev2_pack --set vlm_pack=true
  python -m src.eval.run_eval B5 $D2 --tag dev2_vlmconf --set vlm_conflict=true
else
  log "3. CHƯA có eval/questions_dev2.jsonl (chưa duyệt dev2) -> bỏ qua phần dev2, chạy khi đã duyệt"
fi
python -m src.eval.run_eval $DEV --summarize
log "XONG VÒNG 2 DEV"
