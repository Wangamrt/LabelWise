# Đối chiếu LabelWise với đề bài, tiêu chí chấm và đề cương

Kiểm tra ngày 02/12/2026. Ba nguồn yêu cầu: đề bài Project 3 (`docs/BaitaplonChuyendeCNTT.docx`), tiêu chí chấm
(`docs/Tieuchidanhgia.txt`) và những gì đề cương đã cam kết (`docs/Đề cương BTL ...pdf`). Trạng thái: **đạt**, **đổi**
(làm khác đề cương, có lý do và số liệu) hoặc **chưa** (không làm, nêu trong báo cáo).

## 1. Đề bài Project 3

### Yêu cầu

| Yêu cầu | Trạng thái | Bằng chứng |
|---|---|---|
| Kho ≥ 1.000 ảnh, mỗi ảnh có metadata, mô tả, định danh nguồn | đạt | 3.539 ảnh, 1.451 SP; `img_id`, `source`, `source_url`, `license`, caption BLIP (`data/processed/metadata.parquet`) |
| CLIP/FAISS lấy Top-N, BLIP-ITM rerank | đạt | `rag.py` retrieve: CLIP + e5, FAISS, Top-N = 20; rerank BLIP-ITM + cross-encoder + khớp tên. A3–A6 đo từng phần |
| Caption hoặc VQA có mục tiêu; evidence table gồm ID, score, caption, answer, nguồn | đạt | caption offline, VQA theo loại câu (hình thức, bao bì); bảng bằng chứng trong app có đủ các cột ID, loại, score, caption/VQA, OCR, metadata, nguồn |
| Context giới hạn độ dài, prompt chỉ trả lời từ bằng chứng | đạt | `max_ctx_chars = 3500`, prompt nghiêm ngặt (A8 so prompt thường) |
| Citation `[IMG-xx]`, app hiển thị ảnh tương ứng | đạt | trích dẫn `[IMG-0412]`; gallery đánh dấu ★ ảnh được trích; cit P/R 0,84/0,81 |
| Từ chối khi score thấp, bằng chứng mâu thuẫn, thiếu thông tin | đạt | score thấp: độ phủ tên SP top-1 < 0,6 và ngưỡng xác suất cross-encoder (slider trong app; ngưỡng 0 chọn trên dev, A10 quét đủ đường đánh đổi); mâu thuẫn metadata–OCR; LLM báo thiếu thông tin; hậu kiểm số liệu và trích dẫn; ngoài phạm vi |
| ≥ 100 câu hỏi: có đáp án, không có đáp án, gây nhiễu | đạt | bộ chính 232 câu (199 có đáp án gồm 31 gây nhiễu, 33 nên từ chối), cộng eval2 68, không-metadata 69, câu hỏi thực tế 88 |
| Đánh giá Recall@K, correctness, citation, groundedness, abstention, latency | đạt | `results/summary.md` mục 2; groundedness chấm tay 50 câu (`results/manual_summary.md`) |

### Sản phẩm

| Sản phẩm | Trạng thái | Ở đâu |
|---|---|---|
| App hỏi đáp có giao diện, evidence gallery, citation | đạt | `python -m app.app` |
| Kho dữ liệu, metadata, embedding/index, hướng dẫn tái tạo | đạt | `data/processed/`, `cache/`, README mục "Tái tạo dữ liệu" (chỉ phân phối script, không phân phối lại ảnh vì giấy phép) |
| Bộ câu hỏi, đáp án, nguồn bằng chứng, script tính metric | đạt | `eval/*.jsonl` (có `evidence_ids`), `src/eval/run_eval.py`, `src/eval/report.py` |
| Bảng so sánh no-RAG, retrieval-only, full grounded RAG | đạt | B0 17,1% · B1 42,2% · B5 83,4% (`results/summary.md` mục 2) |

### Điểm cộng

| Điểm cộng | Trạng thái | Bằng chứng |
|---|---|---|
| OCR cho ảnh có chữ | đạt | EasyOCR + VietOCR trong kho; so 4 bộ OCR bằng CER/WER; VLM đọc nhãn (vòng 2) |
| Reranker cross-encoder cho bằng chứng văn bản | đạt | mmarco-mMiniLMv2 (A6); đã thử thêm bge-reranker-v2-m3 (bỏ vì kém trên dev) |
| Kiểm tra mâu thuẫn giữa các bằng chứng trước khi sinh | đạt | metadata so với OCR trên nhãn; hạn chế ghi ở phân tích lỗi (10/13 ca từ chối nhầm) |

## 2. Tiêu chí chấm

| Tiêu chí (điểm) | Đáp ứng bằng | Mục báo cáo |
|---|---|---|
| Báo cáo (1,5–2) | cấu trúc bài báo, dàn ý `docs/dan_y_bao_cao.md` | toàn bộ |
| Use case, kiến trúc offline/online, luồng dữ liệu (1) | use case nhãn thực phẩm; sơ đồ hai luồng; cache offline đọc ở online | 1, 3.1–3.3 |
| Search + caption/VQA + grounded RAG phối hợp đúng (2) | 9 bước online; bảng bằng chứng; trích dẫn; từ chối nhiều tầng; ablation chứng minh đóng góp từng bước | 3.3, 5.4 |
| Registry, lazy loading, cache, device, xử lý lỗi (1) | `ModelRegistry.get/unload`, nạp lười, hết VRAM thì chuyển CPU, fp16/bf16; cache OCR, caption, embedding, VLM, VQA (LRU 2.000), bản dịch; câu hỏi rỗng/quá dài, thiếu index, lỗi bất kỳ đều trả câu từ chối có lý do | 3.5 |
| Baseline, ablation, metric, latency, memory, phân tích lỗi (2) | B0–B5 + Oracle; A1–A19; CI bootstrap; latency p50/p95 từng bước; VRAM, RAM, kích thước index; lỗi theo Oracle + 48 ca phân loại tay | 4–6 |
| Gradio rõ ràng, ổn định, phản hồi tốt, có trace/citation (1,5) | gallery, bảng bằng chứng, trace từng bước có thời gian, prompt gửi LLM, chọn cấu hình B0–B5, Top-K, ngưỡng, LLM, guard; warm-up, hàng đợi, ví dụ mẫu, hội thoại nhiều lượt | 7 |

## 3. Cam kết trong đề cương

| Mục đề cương | Trạng thái | Ghi chú |
|---|---|---|
| 4 nguồn dữ liệu, 1.250–1.800 ảnh | đạt | 3.539 ảnh (vượt dự kiến) |
| Kiểm tra chất lượng ảnh, nhãn `quality` | đạt | 2.681 tốt, 757 trung bình, 101 kém |
| So EasyOCR / PaddleOCR / VietOCR bằng CER, WER | đạt | thêm WER ngày 02/12 (`results/ocr_cer.csv`); thêm Qwen3-VL |
| LLM mặc định FLAN-T5-large | đổi | Qwen2.5-1.5B: FLAN-T5 không viết được tiếng Việt (A11: 31,7% so với 83,4%) |
| Text retrieval so sánh bge-m3, multilingual CLIP | chưa | giữ e5 + CLIP; A3 cho thấy text-only đã đạt R@1 88,9% |
| Model registry, lazy loading, unload, cache, device, xử lý lỗi | đạt | xem mục 2 |
| Timeout từng bước | đổi | không đặt timeout theo thời gian; thay bằng giới hạn độ dài câu hỏi (500 ký tự), `max_new_tokens`, và bắt mọi lỗi thành câu từ chối |
| Bộ 100–120 câu, có cả vi/en và mọi nguồn | đạt | 232 câu, vi 101 / en 98 câu có đáp án, đủ 4 nguồn |
| Metric: Recall@1/5/10, MRR trước/sau rerank, EM, F1, numeric, citation, groundedness, abstention, CER/WER, latency từng bước, RAM/VRAM, kích thước index | đạt | R@10, WER, latency từng bước, kích thước index, A13 bổ sung ngày 02/12; RAM đo bằng `src.eval.measure_memory` |
| B0–B5 + Oracle | đạt | |
| A1 OCR: không OCR / EasyOCR / PaddleOCR / VietOCR / OCR của OFF | đổi | đo QA với không OCR / EasyOCR / VietOCR (bộ chính, dev, không-metadata); PaddleOCR chỉ so CER (kém nhất nên không đưa vào kho); OCR của OFF không dùng |
| A2–A11 | đạt | A11 Qwen2.5-3B bị dừng do hết bộ nhớ trên bộ chính; kết quả trên dev (66,7% so với 76,0% của 1.5B) |
| A12 câu tiếng Việt: hỏi tiếng Anh / vi + dịch / vi không dịch | đổi | đo vi + dịch và vi không dịch; không dịch thủ công sang tiếng Anh |
| A13 chất lượng ảnh | đạt | bổ sung ngày 02/12 (`summary.md` mục 4b) |
| A14–A19 | thêm | các bước thêm sau phân tích lỗi trên dev |
| Phân tích lỗi: Oracle, ≥ 30 ca thủ công, theo nguồn/ngôn ngữ, 10 ví dụ | đạt | 48 ca; 10 ví dụ gợi ý trong dàn ý |
| Gradio: 3 vùng, gallery, trace, prompt, dropdown, slider, warm-up, hàng đợi, chân trang | đạt | |
| `configs/experiments/*.yaml` | đạt | xuất từ code: `python -m src.eval.export_configs` |
| `eval/groundedness_rubric.md` | đạt | tạo ngày 02/12 |
| `notebooks/` | đổi | thay bằng script chạy được từ dòng lệnh (README); đề bài không bắt buộc notebook |
| Chạy trên Colab T4 | đổi | chạy trên RTX 5060 Laptop 8 GB |

## 4. Nguyên tắc phương pháp đã giữ

- Mọi lựa chọn (trọng số, ngưỡng, bước thêm, VLM, OCR) quyết trên dev; bộ chính chạy một lần với cấu hình cuối.
- Vòng 2 làm sau khi thấy kết quả vòng 1, nên được báo cáo riêng và có bộ đánh giá mới eval2.
- Bộ chấm được sửa một lần (02/12) sau khi chấm tay phát hiện 4 ca chấm sai, áp dụng cho mọi cấu hình.
- Ngoại lệ phải nêu: luật phân loại câu hỏi viết tay; bộ không-metadata từng được dùng để tìm lỗi code.

## 5. So OCR trên dev bằng cấu hình cuối (02/12)

Ảnh tự chụp đã dùng VietOCR từ 01/12 (436 ảnh có chữ), nhưng lần so trên dev hồi đó dùng cấu hình cũ (VietOCR thua
vì bộ dò mâu thuẫn bắt nhầm dòng thành phần, lỗi đã sửa sau đó). Ngày 02/12 so lại bằng cấu hình cuối
(`scripts/ocr_dev.sh`, `results/summary.md` mục 6b; biến thể ghi ra file riêng, không đụng kho chính):

| OCR | Dev 99 câu | Dev không-metadata 62 câu |
|---|---|---|
| Hiện hành (VietOCR cho ảnh tự chụp) | 96,0% | 62,9% |
| EasyOCR cho mọi ảnh | 93,3% | 61,3% |
| Hiện hành + VietOCR cho 252 ảnh OFF-VN | 94,7% | 64,5% |

Giữ kho hiện hành. VietOCR cho ảnh tự chụp thắng EasyOCR trên cả hai bộ dev (2 câu và 1 câu, đều nguồn tự chụp;
chênh lệch nhỏ, không có ý nghĩa thống kê). VietOCR cho OFF-VN không áp dụng: thua 1 câu trên dev, thắng 1 câu trên
dev không-metadata, và cả hai câu đổi kết quả đều không thuộc OFF-VN, tức là dao động do text index thay đổi chứ không
phải tác dụng của OCR. Kết quả chính thức không đổi.
