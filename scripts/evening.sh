#!/usr/bin/env bash
# Chuỗi buổi tối 01/12 (một GPU — mọi việc nối tiếp):
#   đợi VLM xong -> áp cấu hình cuối -> pytest -> quyết định VLM theo DEV (dev có metadata + dev KHÔNG metadata)
#   -> cổng kiểm tra so với v5 -> câu hỏi thực tế dev -> chạy chính thức -> VLM toàn kho qua đêm.
# Log: results/log_evening.txt (bước), results/log_official.txt, results/log_kb.txt
set -u
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
until grep -aq "XONG3" results/log_vlm.txt 2>/dev/null; do sleep 60; done
log "chuỗi VLM xong"
python scripts/apply_final_config.py --no-vlm || { log "LỖI áp cấu hình"; exit 1; }
python -m pytest -q tests || { log "LỖI test — dừng, không chạy chính thức"; exit 1; }

log "quyết định VLM: cấu hình cuối có/không VLM trên dev và dev không-metadata"
DEV="--questions eval/questions_dev.jsonl --runs-dir results/dev_runs"
NMD="--questions eval/questions_nometa_dev.jsonl --runs-dir results/nometa_dev_runs"
LABELWISE_VLM=0 python -m src.eval.run_eval B5 $DEV --tag dev_B5_final_novlm
LABELWISE_VLM=1 python -m src.eval.run_eval B5 $DEV --tag dev_B5_final_vlm
LABELWISE_VLM=0 python -m src.eval.run_eval B5 $NMD --tag nmd_final_novlm
LABELWISE_VLM=1 python -m src.eval.run_eval B5 $NMD --tag nmd_final_vlm
FLAG=$(python - <<'PY'
import sys
from pathlib import Path
import src.eval.run_eval as E
def table(q, runs):
    E.QOVERRIDE, E.RUNS = Path(q).resolve(), Path(runs).resolve()
    return E.summarize().set_index("config")
d = table("eval/questions_dev.jsonl", "results/dev_runs")
n = table("eval/questions_nometa_dev.jsonl", "results/nometa_dev_runs")
dn, dv = d.loc["dev_B5_final_novlm"], d.loc["dev_B5_final_vlm"]
nn, nv = n.loc["nmd_final_novlm"], n.loc["nmd_final_vlm"]
gain = nv.answer_hit >= nn.answer_hit + 1 / 62 - 1e-9
safe = dv.answer_hit >= dn.answer_hit - 1 / 75 - 1e-9 and dv.abst_acc >= dn.abst_acc - 1 / 99 - 1e-9
print(f"dev có metadata: {dn.answer_hit:.3f} -> VLM {dv.answer_hit:.3f} (từ chối đúng {dn.abst_acc:.3f} -> {dv.abst_acc:.3f}); "
      f"dev không metadata: {nn.answer_hit:.3f} -> VLM {nv.answer_hit:.3f}", file=sys.stderr)
print("--vlm" if gain and safe else "--no-vlm")
PY
)
log "quyết định VLM theo dev: $FLAG"
python scripts/apply_final_config.py $FLAG || { log "LỖI áp cấu hình"; exit 1; }
set -a; . configs/final.env; set +a
if [ "$FLAG" = "--vlm" ] && [ -f eval/questions_extra.jsonl ]; then
  log "VLM bật + có đợt câu bổ sung: đọc bù VLM cho SP mới (~200 ảnh, ~2 giờ)"
  python -m src.offline.vlm_extract run qa
fi
[ -f eval/questions_extra.jsonl ] && log "đợt câu bổ sung đã duyệt: $(wc -l < eval/questions_extra.jsonl) câu sẽ gộp vào bộ chính"   || log "CHƯA có eval/questions_extra.jsonl -> chạy chính thức chỉ với bộ chính"

log "cổng kiểm tra: cấu hình cuối so với dev_B5_v5"
python - <<'PY' || { log "DỪNG: cấu hình cuối kém v5 trên dev — cần xem lại, KHÔNG chạy chính thức"; exit 2; }
import os, sys
from pathlib import Path
import src.eval.run_eval as E
E.QOVERRIDE, E.RUNS = Path("eval/questions_dev.jsonl").resolve(), Path("results/dev_runs").resolve()
d = E.summarize().set_index("config")
v5 = d.loc["dev_B5_v5"]
f = d.loc["dev_B5_final_vlm" if os.environ.get("LABELWISE_VLM") == "1" else "dev_B5_final_novlm"]
print(f"dev v5 {v5.answer_hit:.3f}/{v5.abst_acc:.3f} -> cuối {f.answer_hit:.3f}/{f.abst_acc:.3f}", file=sys.stderr)
sys.exit(0 if f.answer_hit >= v5.answer_hit - 1 / 75 - 1e-9 and f.abst_acc >= v5.abst_acc - 1 / 99 - 1e-9 else 1)
PY
python -m src.eval.run_eval B5 --questions eval/questions_noisy_dev.jsonl --runs-dir results/noisy_runs --tag dev_final
python -m src.eval.noisy_report --runs-dir results/noisy_runs

log "bắt đầu chạy chính thức"
bash scripts/official.sh > results/log_official.txt 2>&1
log "chính thức xong (exit $?)"
bash scripts/overnight_kb.sh > results/log_kb.txt 2>&1
log "VLM toàn kho xong"
