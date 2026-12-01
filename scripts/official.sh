#!/usr/bin/env bash
# Lần chạy CHÍNH THỨC (~3 giờ GPU). Điều kiện trước khi chạy:
#   1. đã duyệt + import: eval/questions.jsonl và eval/questions_nometa.jsonl tồn tại
#   2. cấu hình cuối đã chốt trên dev và ghi vào configs/final.env (vd LABELWISE_OCRFIX=1, LABELWISE_VLM=1)
#      + mặc định của Config trong src/pipeline/rag.py
#   3. không có tiến trình GPU nào khác (VLM toàn kho phải dừng trước)
# Chạy: bash scripts/official.sh > results/log_official.txt 2>&1
set -u  # không dừng cả chuỗi khi một bước lỗi / bị canh chừng dừng (ghi log rồi chạy tiếp)
export PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
for f in eval/questions.jsonl eval/questions_nometa.jsonl configs/final.env; do
  [ -f "$f" ] || { echo "THIẾU $f — chưa đủ điều kiện chạy chính thức"; exit 1; }
done
set -a; . configs/final.env; set +a
echo "[$(date +%H:%M:%S)] cấu hình: $(grep -v '^#' configs/final.env | tr '\n' ' ')"
mkdir -p results/runs_draft && mv results/runs/*.jsonl results/runs/*.vram results/runs_draft/ 2>/dev/null || true
echo "[$(date +%H:%M:%S)] 1. Bảng chính B0–B5 + Oracle (bộ chính + đợt bổ sung nếu đã duyệt)"
python -m src.eval.run_eval B0 B1 B2 B3 B4 B5 Oracle
echo "[$(date +%H:%M:%S)] 2. Nhóm không có metadata"
cat eval/questions_nometa.jsonl $( [ -f eval/questions_nometa_extra.jsonl ] && echo eval/questions_nometa_extra.jsonl ) > eval/questions_nometa_all.jsonl
echo "[$(date +%H:%M:%S)]    nhóm không-metadata: $(wc -l < eval/questions_nometa_all.jsonl) câu; đọc bù VLM cho SP của nhóm (bỏ qua ảnh đã đọc)"
python -m src.offline.vlm_extract run nometa
NM="--questions eval/questions_nometa_all.jsonl --runs-dir results/nometa_final"
python -m src.eval.run_eval B4 B5 $NM
# luôn có cả hai: VLM bật / tắt (đo O2 trên nhóm không-metadata bất kể cấu hình chính chọn gì)
LABELWISE_VLM=1 python -m src.eval.run_eval B5 $NM --tag B5_vlm
LABELWISE_VLM=0 python -m src.eval.run_eval B5 $NM --tag B5_novlm
LABELWISE_VLM=0 python -m src.eval.run_eval B5 $NM --tag B5_noocr --set use_ocr=false
echo "[$(date +%H:%M:%S)] 3. Câu hỏi thực tế (test): có / không lọc guard"
NZ="--questions eval/questions_noisy_test.jsonl --runs-dir results/noisy_final"
python -m src.eval.run_eval B5 $NZ --tag test_guard --set guard=true
python -m src.eval.run_eval B5 $NZ --tag test_noguard --set guard=false
python -m src.eval.noisy_report --runs-dir results/noisy_final
python -m src.eval.report
echo "[$(date +%H:%M:%S)] BÁO CÁO TẠM: bảng chính + không-metadata + câu hỏi thực tế đã có (results/summary.md)"
echo "[$(date +%H:%M:%S)] 4. Ablation (trừ A11) + quét ngưỡng A10"
python -m src.eval.run_ablation --force --only A1 A2 A3 A4 A5 A6 A7 A8 A9 A10 A12 A14 A15 A16 A17 A18 A19
python -m src.eval.report
echo "[$(date +%H:%M:%S)] 5. A11 so LLM (Qwen 3B rất chậm, mô hình phụ chạy CPU) — chạy sau cùng"
python -m src.eval.run_ablation --force --only A11 || echo "[$(date +%H:%M:%S)] A11 bị dừng (canh chừng bộ nhớ hoặc lỗi) — báo cáo dùng kết quả Qwen 3B trên dev"
python -m src.eval.report
echo "[$(date +%H:%M:%S)] XONG CHÍNH THỨC"
