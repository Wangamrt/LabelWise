#!/usr/bin/env bash
# Chuỗi buổi tối 01/12: đợi VLM xong -> quyết định VLM theo DEV -> áp cấu hình cuối -> test -> chính thức -> VLM toàn kho.
# Log: results/log_evening.txt (bước), results/log_official.txt, results/log_kb.txt
set -u
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
until grep -aq "XONG3" results/log_vlm.txt 2>/dev/null; do sleep 60; done
log "chuỗi VLM xong"
FLAG=$(python - <<'PY'
import src.eval.run_eval as E
from pathlib import Path
E.QOVERRIDE = Path("eval/questions_dev.jsonl").resolve(); E.RUNS = Path("results/dev_runs").resolve()
d = E.summarize().set_index("config")
b, v = d.loc["dev_B5_v4"], d.loc["dev_B5_v4_vlm"]
ok = v.answer_hit >= b.answer_hit + 1 / 75 - 1e-9 and v.abst_acc >= b.abst_acc - 1 / 99 - 1e-9
print("--vlm" if ok else "--no-vlm")
import sys; print(f"dev answer_hit {b.answer_hit:.3f} -> VLM {v.answer_hit:.3f}; abst_acc {b.abst_acc:.3f} -> {v.abst_acc:.3f}", file=sys.stderr)
PY
)
log "quyết định VLM theo dev: $FLAG"
python scripts/apply_final_config.py $FLAG || { log "LỖI áp cấu hình"; exit 1; }
python -m pytest -q tests || { log "LỖI test — dừng, không chạy chính thức"; exit 1; }
set -a; . configs/final.env; set +a
log "cổng kiểm tra: cấu hình cuối trên DEV (+ câu hỏi thực tế dev)"
python -m src.eval.run_eval B5 --questions eval/questions_dev.jsonl --runs-dir results/dev_runs --tag dev_B5_final
python -m src.eval.run_eval B5 --questions eval/questions_noisy_dev.jsonl --runs-dir results/noisy_runs --tag dev_final
python -m src.eval.noisy_report --runs-dir results/noisy_runs
python - <<'PY' || { log "DỪNG: cấu hình cuối kém v5 trên dev — cần xem lại, KHÔNG chạy chính thức"; exit 2; }
import sys, src.eval.run_eval as E
from pathlib import Path
E.QOVERRIDE = Path("eval/questions_dev.jsonl").resolve(); E.RUNS = Path("results/dev_runs").resolve()
d = E.summarize().set_index("config")
v5, f = d.loc["dev_B5_v5"], d.loc["dev_B5_final"]
print(f"dev v5 {v5.answer_hit:.3f}/{v5.abst_acc:.3f} -> final {f.answer_hit:.3f}/{f.abst_acc:.3f}", file=sys.stderr)
sys.exit(0 if f.answer_hit >= v5.answer_hit - 1 / 75 - 1e-9 and f.abst_acc >= v5.abst_acc - 1 / 99 - 1e-9 else 1)
PY
log "bắt đầu chạy chính thức"
bash scripts/official.sh > results/log_official.txt 2>&1
log "chính thức xong (exit $?)"
bash scripts/overnight_kb.sh > results/log_kb.txt 2>&1
log "VLM toàn kho xong"
