# LabelWise
Multimodal RAG for food-label question answering with grounded citations (CLIP, BLIP, OCR, FLAN-T5) — Vietnamese &amp; English.

## Cài đặt

Mọi thứ cài trong môi trường ảo `.venv/` của dự án; muốn gỡ sạch thì chỉ cần xóa thư mục này.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Git Bash: source .venv/Scripts/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU RTX 50xx; máy không GPU: bỏ --index-url
pip install -r requirements.txt
```

## Tái tạo dữ liệu

Ảnh và dữ liệu không đưa lên git (khác giấy phép); chạy các lệnh sau từ thư mục gốc repo.

| Bước | Lệnh | Kết quả |
|---|---|---|
| 1. ViFoodLabel (~2 GB) | `python -m src.data.download_vifoodlabel` | `data/raw/vifoodlabel/` |
| 2. Chuẩn hóa ViFoodLabel | `python -m src.data.load_vifoodlabel` | `data/processed/vifoodlabel.parquet` |
| 3. Open Food Facts dump (~7.7 GB) | `python -m src.data.download_off` | `data/raw/off/food.parquet` (ghim commit trong `data/raw/off/REVISION`) |
| 4. Lọc OFF | `python -m src.data.filter_off` | `data/processed/off_products.parquet` (đúng tập SP ghim trong `data/off_selection.csv`) |
| 5. Tải ảnh OFF | `python -m src.data.download_off_images` | `data/raw/off/images/` |
| 6. OCR (GPU) | `python -m src.offline.run_ocr {vifoodlabel,off,self}` | `cache/ocr/*.parquet` |
| 7. Kiểm tra chất lượng ảnh | `python -m src.data.quality_check {vifoodlabel,off,self}` | `data/processed/quality_*.csv` |
| 8. Kiểm chứng + làm sạch OFF | `python -m src.data.clean_off` | `data/processed/off_clean.parquet` |

| 9. Gộp 4 nguồn | `python -m src.data.build_metadata` | `data/processed/metadata.parquet` (img_id cố định qua `data/img_ids.csv`) |
| 10. Caption BLIP, CLIP + e5 + FAISS | `python -m src.offline.embed all` | `cache/captions/blip.parquet`, `cache/{clip,text}.{npy,faiss}`, `cache/index_ids.csv` |

### So sánh OCR (CER trên ViFoodLabel, split test)

```bash
python -m src.eval.ocr_cer e2e easyocr            # và easyocr_vietocr, qwen3vl
python -m src.eval.ocr_cer rec easyocr            # và vietocr
python -m src.eval.ocr_cer report                 # -> results/ocr_cer.{csv,md}
```
PaddleOCR xung đột numpy/opencv với môi trường chính nên chạy trong môi trường riêng:
```bash
python -m venv .venv-paddle
.venv-paddle\Scripts\pip install paddlepaddle==3.2.0 paddleocr pandas pyarrow rapidfuzz tqdm
.venv-paddle\Scripts\python -m src.eval.ocr_cer e2e paddle
.venv-paddle\Scripts\python -m src.eval.ocr_cer rec paddle
```

### Hệ thống hỏi đáp và đánh giá

| Việc | Lệnh |
|---|---|
| App Gradio | `python -m app.app` (http://127.0.0.1:7860) |
| Sinh nháp câu hỏi | `python -m src.eval.make_questions` → `eval/questions_draft.jsonl` |
| Duyệt câu hỏi bằng Excel | `python -m src.eval.review_questions export` → sửa `eval/questions_review.xlsx` → `... import` → `eval/questions.jsonl` |
| Bảng kết quả chính | `python -m src.eval.run_eval B0 B1 B2 B3 B4 B5 Oracle` → `results/main_table.csv`, chi tiết từng câu `results/runs/*.jsonl` |
| Ablation (đổi 1 biến trên B5) | `python -m src.eval.run_eval B5 --set llm=flan-t5-large --tag A11_flan_large` |
| Bộ ablation A1–A19 + quét ngưỡng A10 | `python -m src.eval.run_ablation` (`--only A3 A7`, `--force`, `--sweep`) |
| Bộ dev (chọn tham số, không chạm bộ đánh giá) | `python -m src.eval.make_dev_questions`; chạy với `--questions eval/questions_dev.jsonl --runs-dir results/dev_runs` |
| Nhóm câu "không có metadata" | `python -m src.eval.make_nometa_questions`; duyệt: `review_questions export/import --set nometa`; chạy với `--questions eval/questions_nometa.jsonl --runs-dir results/nometa_runs` |
| LLM lớn (Qwen2.5-3B) trên 8 GB VRAM | thêm `--aux-cpu` (mô hình phụ chạy CPU) |
| Báo cáo + hình | `python -m src.eval.report` → `results/summary.md`, `results/figures/`, `results/error_cases.csv` |

Cải thiện OCR (chi tiết và số liệu: `docs/ghi_chu_thuc_nghiem.md`):

| Việc | Lệnh |
|---|---|
| OCR lại ảnh tự chụp bằng EasyOCR + VietOCR | `python -m src.offline.run_ocr_vietocr self` → `python -m src.data.build_metadata --ocr vietocr` → `python -m src.offline.embed text` |
| O1 hậu xử lý theo từ điển miền | `python -m src.offline.ocr_postfix build` / `eval dev` / `eval test` → `results/ocr_postfix.csv`; bật trong pipeline: `LABELWISE_OCRFIX=1` |
| O2 VLM đọc nhãn ra JSON (offline, GPU) | `python -m src.offline.vlm_extract run vfl-test` / `run qa` / `eval` → `results/vlm_extract.csv`; bật: `LABELWISE_VLM=1` |
| Chạy với dữ liệu EasyOCR cũ | `LABELWISE_VARIANT=easyocr` (dùng `metadata_easyocr.parquet`, `text_easyocr.*`) |

### Cấu hình cuối, vòng 2 và các bộ đánh giá bổ sung

Cấu hình cuối (chọn trên dev): B5 + VLM dự phòng (`configs/final.env`: `LABELWISE_VLM=fallback`, dòng VLM chỉ dùng
cho sản phẩm thiếu dữ liệu cấu trúc) + VLM đọc dạng bao bì (`vlm_pack`, bật sẵn trong preset B5). App tự nạp
`configs/final.env`. Muốn chạy lại đúng vòng 1: `LABELWISE_VLM=0 python -m src.eval.run_eval B5 --set vlm_pack=false`.

| Việc | Lệnh |
|---|---|
| VLM đọc nhãn cho SP thiếu dữ liệu (90 ảnh) / đọc bao bì mọi ảnh mặt trước | `python -m src.offline.vlm_extract run gaps` / `python -m src.offline.vlm_extract pack all` |
| Lọc câu hỏi thực tế (guard) | `src/pipeline/guard.py`, bật bằng cờ `guard` (có sẵn trong B5); bộ 88+88 câu: `python -m src.eval.make_noisy_questions`, báo cáo `python -m src.eval.noisy_report --runs-dir results/noisy_final` |
| Vòng 2: chọn trên dev/dev2, chạy chính thức | `bash scripts/round2_dev.sh`, `bash scripts/round2_official.sh` (bộ mới `eval/questions_eval2.jsonl`) |
| So bộ OCR trên dev (biến thể không đụng kho chính) | `bash scripts/ocr_dev.sh`; tạo biến thể: `python -m src.offline.make_ocr_variant <tên> <file OCR> --sources ...`, chạy với `LABELWISE_VARIANT=<tên>` |
| Đo RAM/VRAM đỉnh | `python -m src.eval.measure_memory` → `results/memory.json` |
| File chấm tay (groundedness 50 câu, phân loại lỗi) | `python -m src.eval.make_manual_sheets` → điền Excel → `python -m src.eval.make_manual_sheets summarize` → `results/manual_summary.md` |

Bộ câu hỏi: `questions.jsonl` + `questions_extra*.jsonl` (bộ chính 232 câu), `questions_dev.jsonl` (99) và
`questions_dev2.jsonl` (22) để chọn cấu hình, `questions_eval2.jsonl` (68, phép so sạch của vòng 2),
`questions_nometa_*.jsonl` (che metadata), `questions_noisy_{dev,test}.jsonl` (câu hỏi thực tế). Ghi chú phương pháp
và mọi quyết định kèm số liệu: `docs/ghi_chu_thuc_nghiem.md`.

Mô hình khai báo trong `configs/models.yaml`, nạp qua `ModelRegistry` (`src/pipeline/registry.py`); pipeline 9 bước
trong `src/pipeline/rag.py`, cấu hình B0–B5/Oracle là các bộ cờ của `Config`.

`off_clean.parquet` gắn cho mỗi sản phẩm: ảnh nào dùng được (`usable_*`, loại ảnh kém và ảnh sai loại),
số liệu metadata có khớp nhãn không (`nut_*`, `label_basis`, `ing_overlap`), và sản phẩm nào đủ tin cậy
làm đáp án câu hỏi đánh giá (`eval_nutrition`, `eval_ingredients`). Các ngưỡng được hiệu chỉnh bằng xem
ảnh mẫu; lý do ghi ngay trong code.

Test: `python -m pytest tests`

Ảnh tự chụp: chép ảnh gốc từ điện thoại vào `data/raw/self/inbox/<ngày>_<nơi>/` rồi chạy
`organize_self` (nhóm ảnh theo mã vạch, phân loại, đặt tên) → `quality_check self` → `extract_self`
(tra Open Food Facts + LLM đọc OCR → `products_self.csv` để duyệt tay). Hướng dẫn chụp và duyệt:
[data/raw/self/README.md](data/raw/self/README.md).

## Nguồn dữ liệu và giấy phép

- **ViFoodLabel**: Huynh Thi Cam Dung et al., Mendeley Data, [doi:10.17632/v97x4ys84h.1](https://doi.org/10.17632/v97x4ys84h.1). CC BY-NC 4.0, chỉ dùng phi thương mại.
- **Open Food Facts**: [openfoodfacts/product-database](https://huggingface.co/datasets/openfoodfacts/product-database). Dữ liệu ODbL, ảnh CC BY-SA 3.0.
- **Ảnh tự chụp**: của nhóm.

Hệ thống chỉ cung cấp thông tin in trên nhãn, không phải tư vấn y tế.
