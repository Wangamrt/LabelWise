# Dàn ý báo cáo LabelWise

Báo cáo viết theo cấu trúc bài báo như đề cương đã hứa (mục 7): bài toán, phương pháp, thiết lập, kết quả, phân tích
lỗi, kết luận. Mỗi mục dưới đây ghi phần cần viết, số liệu cần đưa và file lấy số liệu. Số liệu lấy từ
`results/summary.md` (đã chấm lại bằng bộ chấm sau sửa ngày 02/12) và `results/manual_summary.md`.

Thang điểm có 6 tiêu chí, và mỗi tiêu chí nên có một mục rõ ràng để người chấm tìm thấy nhanh:

| Tiêu chí | Điểm | Mục trong báo cáo |
|---|---|---|
| Báo cáo | 1,5–2 | toàn bộ |
| Use case, kiến trúc offline/online, luồng dữ liệu | 1 | 1, 3.1–3.2 |
| Search + caption/VQA + grounded RAG phối hợp đúng | 2 | 3.2–3.4 |
| Model registry, lazy loading, cache, device, xử lý lỗi | 1 | 3.5 |
| Baseline, ablation, metric, latency, memory, phân tích lỗi | 2 | 4, 5, 6 |
| Gradio rõ ràng, ổn định, có trace/citation | 1,5 | 7 |

Độ dài gợi ý: 20–30 trang, phần lớn dành cho mục 3, 5 và 6.

---

## Tóm tắt (nửa trang)

- Bài toán: trả lời câu hỏi về nhãn thực phẩm đóng gói chỉ từ ảnh nhãn tìm được, có trích dẫn `[IMG-xxxx]`, và từ
  chối khi thiếu bằng chứng.
- Cách làm: tìm kiếm lai (CLIP + e5) theo sản phẩm, rerank, mở rộng sang ảnh thành phần/dinh dưỡng, OCR + caption/VQA,
  bảng bằng chứng, Qwen2.5-1.5B sinh câu trả lời, hậu kiểm và từ chối.
- Dữ liệu: 3.539 ảnh, 1.451 sản phẩm, 4 nguồn; bộ đánh giá chính 232 câu duyệt tay.
- Kết quả chính (vòng 1): B5 trả lời đúng 83,4% câu có đáp án (B1 retrieval-only 42,2%, B0 no-RAG 17,1%), từ chối
  đúng 89,7%, Oracle 90,5%. Groundedness chấm tay 1,46/2.
- Vòng 2 (VLM đọc nhãn): trên bộ eval2 mới 68 câu, 83,3% lên 90,0%; nhóm sản phẩm không có metadata 44,9% lên 73,9%.

## 1. Giới thiệu (1–2 trang)

- Bối cảnh: chữ trên nhãn nhỏ, nhiều ngôn ngữ; người dị ứng hoặc kiểm soát đường/muối cần câu trả lời kiểm chứng
  được. Câu trả lời bịa gây hại thật, vì vậy grounding và từ chối là trọng tâm.
- Use case: lấy 4 ví dụ trong đề cương (sữa không đường, bánh không đậu phộng, mì có bột ngọt, câu hỏi tiểu đường bị
  từ chối). Có thể thêm 1 câu nối tiếp trong hội thoại ("Còn năng lượng thì sao?").
- Phạm vi và ngoài phạm vi: giá, nơi bán, tư vấn y tế.
- Đóng góp của đề tài, viết thành danh sách ngắn:
  - pipeline tìm theo sản phẩm rồi mở rộng bằng chứng (vì CLIP không phân biệt được các bảng dinh dưỡng);
  - cơ chế từ chối nhiều tầng (luật phạm vi, guard câu hỏi thực tế, dò mâu thuẫn metadata–OCR, hậu kiểm số liệu và
    trích dẫn);
  - đánh giá đầy đủ: B0–B5, Oracle, 19 ablation, bộ không-metadata, 88 câu hỏi thực tế, chấm tay.

## 2. Dữ liệu (2–3 trang)

### 2.1 Kho tri thức

Bảng số lượng (từ `data/processed/metadata.parquet`):

| Nguồn | Ảnh | Sản phẩm | Giấy phép |
|---|---|---|---|
| Open Food Facts quốc tế | 2.100 | 700 | ODbL / CC BY-SA |
| Open Food Facts Việt Nam | 378 | 126 | ODbL / CC BY-SA |
| ViFoodLabel | 550 | 550 | CC BY-NC 4.0 |
| Tự chụp | 511 | 76 | của nhóm |
| Tổng | 3.539 | 1.451 | |

- Loại ảnh: 946 mặt trước, 906 dinh dưỡng, 894 thành phần, 687 nhãn ViFoodLabel, 100 mã vạch.
- Ngôn ngữ trên nhãn: 1.940 tiếng Anh, 1.204 tiếng Việt, còn lại tiếng Pháp, Tây Ban Nha, Đức...
- Cách lấy: OFF lọc từ file Parquet bằng DuckDB (không dùng API vì giới hạn 10 lượt/phút); tiêu chí lọc; quy trình tự
  chụp (mã vạch làm "vách ngăn", script kiểm tra chất lượng).
- Schema metadata: dùng lại bảng ở đề cương mục 2.
- So với đề cương: kho lớn hơn dự kiến (3.539 so với 1.250–1.800 ảnh).
- Giấy phép: chỉ phân phối script tái tạo, không phân phối lại ảnh.

### 2.2 Bộ câu hỏi

| Bộ | Số câu | Dùng để |
|---|---|---|
| Dev | 99 (+ dev2 22) | chọn cấu hình; không trùng sản phẩm với bộ chính |
| Dev retrieval | 200 | chọn trọng số tìm kiếm |
| Bộ chính | 232 | kết quả chính (vòng 1) |
| eval2 | 68 | phép so sạch cho vòng 2 |
| Không-metadata | 69 | sản phẩm bị che metadata, chỉ đọc ảnh |
| Câu hỏi thực tế | 88 dev + 88 test | lạc đề, chèn lệnh, giá, sức khỏe, nhiều ý, không dấu |

- Loại câu trong bộ chính: có đáp án (dinh dưỡng 70, thành phần/dị ứng 50, thông tin chung 34, hình thức 14), gây
  nhiễu (giả định sai 20, SP cùng hãng 11), nên từ chối 33 (ngoài phạm vi 12, không có trong kho 14, mâu thuẫn
  metadata 7).
- Cách tạo: sinh từ mẫu rồi duyệt tay 100% trên file Excel có ảnh; đáp án OFF chỉ nhận khi khớp OCR nhãn.
- Định dạng một câu: dùng lại ví dụ JSON ở đề cương mục 4.

## 3. Phương pháp và kiến trúc (5–7 trang)

### 3.1 Tổng quan offline / online

Dùng lại sơ đồ ở đề cương mục 3 nhưng cập nhật: thêm bước guard ở đầu luồng online, thêm VLM Qwen3-VL-2B ở luồng
offline (vòng 2).

### 3.2 Luồng offline

OCR (EasyOCR), caption BLIP, CLIP image embedding, e5 text embedding, FAISS, cache. Vòng 2 thêm: VLM đọc nhãn ra
JSON cho 90 ảnh của sản phẩm thiếu dữ liệu cấu trúc, và VLM đọc dạng bao bì cho 946 ảnh mặt trước.

### 3.3 Luồng online

Viết theo từng bước, mỗi bước một đoạn ngắn:

1. Guard: chuẩn hóa (viết tắt, emoji, ký tự lặp), nhận tiếng Việt không dấu, định tuyến 8 ý định (hợp lệ, chèn
   lệnh, xã giao, giá/mua, xin tư vấn sức khỏe, hỏi thông tin sức khỏe trên nhãn, nhiều ý, hỏi nhãn).
2. Phân loại câu hỏi và dịch vi→en cho CLIP.
3. Tìm kiếm lai CLIP + e5, gộp theo `product_id`, thêm ứng viên khớp tên.
4. Rerank: cross-encoder, BLIP-ITM, khớp tên. Trọng số chọn trên dev 200 câu.
5. Mở rộng bằng chứng sang ảnh thành phần/dinh dưỡng cùng sản phẩm.
6. Bảng bằng chứng: ID, loại ảnh, score, caption, VQA, đoạn OCR, metadata, nguồn. Thêm "key facts": trích sẵn giá
   trị đúng chất được hỏi.
7. Dò mâu thuẫn metadata–OCR (chỉ dòng có "100 g/ml", bỏ dòng thành phần, quy đổi kJ/kcal).
8. Qwen2.5-1.5B sinh câu trả lời với prompt nghiêm ngặt.
9. Hậu kiểm: trích dẫn phải có trong bảng bằng chứng, mọi con số phải có trong bằng chứng; fact_answer thay câu trả
   lời khi LLM mâu thuẫn với key fact; từ chối khi không khớp tên sản phẩm, mâu thuẫn hoặc hậu kiểm thất bại.

Minh họa bằng một ví dụ thật lấy từ trace của app: câu hỏi, bảng bằng chứng, câu trả lời có trích dẫn.

### 3.4 Các mô hình

| Vai trò | Mô hình | Ghi chú |
|---|---|---|
| Tìm ảnh–văn bản | CLIP ViT-B/32 | |
| Tìm văn bản | multilingual-e5-base | |
| Rerank văn bản | mmarco-mMiniLMv2 cross-encoder | |
| Rerank ảnh | BLIP-ITM base | |
| Caption / VQA | BLIP base | |
| OCR | EasyOCR | so với VietOCR, PaddleOCR, Qwen3-VL |
| Dịch | opus-mt-vi-en | |
| Sinh câu trả lời | Qwen2.5-1.5B-Instruct | đề cương dự kiến FLAN-T5-large |
| Đọc nhãn (vòng 2) | Qwen3-VL-2B | chỉ chạy offline |

Giải thích ngắn hai điểm khác đề cương: FLAN-T5 không viết được tiếng Việt (ablation A11: 31,7% so với 83,4%); kho
dùng EasyOCR vì OCR lại toàn kho bằng VietOCR mất khoảng 7 giờ GPU.

### 3.5 Kỹ thuật hệ thống

- Model registry: `configs/models.yaml` + `ModelRegistry.get()` là cửa duy nhất lấy mô hình (`src/pipeline/registry.py`).
- Lazy loading và `unload()` để đổi cấu hình trong 8 GB VRAM.
- Cache: embedding, OCR, caption, kết quả VLM tính sẵn; cache VQA và bản dịch.
- Device: tự chọn cuda/cpu, fp16 (bf16 cho T5 vì tràn số ở fp16).
- Xử lý lỗi: câu hỏi rỗng hoặc quá dài, thiếu index, lỗi trong pipeline trả về câu từ chối có lý do.
- Cấu hình bằng cờ (`Config`), preset B0–B5 và Oracle; mọi tính năng mới để mặc định tắt cho tới khi thắng trên dev.
- Chuyện thực tế đáng kể: watchdog bộ nhớ khi chạy Qwen 3B (dùng khoảng 25 GB RAM ảo), giải thích vì sao A11-3B
  không có kết quả.

## 4. Thiết lập thực nghiệm (2–3 trang)

### 4.1 Giao thức

- Mọi lựa chọn (trọng số, ngưỡng, bước thêm, VLM) quyết trên dev; bộ chính chạy một lần với cấu hình cuối.
- Báo cáo hai vòng: vòng 1 là kết quả chính. Vòng 2 làm sau khi đã thấy kết quả vòng 1, nên phép so sạch là trên bộ
  mới eval2.
- Phần cứng: RTX 5060 Laptop 8 GB; latency đo sau warm-up 2 câu.

### 4.2 Metric

- Retrieval: R@1, R@5, MRR theo `product_id`, trước và sau rerank; R@1_name (tính cả sản phẩm trùng tên khác mã).
- Câu trả lời: `answer_hit` là metric chính (đáp án hoặc alias, hoặc mọi con số sai số ≤ 1%, có trong câu trả lời);
  num_acc; EM và F1 chỉ để tham khảo (gần 0 vì trả lời bằng câu hoàn chỉnh).
- Citation P/R, abstention accuracy/P/R, groundedness chấm tay, latency p50/p95, VRAM đỉnh.
- Chi tiết bộ chấm: câu có/không chấm theo chiều khẳng định/phủ định; bỏ cụm "trong 100 g" trước khi so số; câu bao
  bì so theo loại và tính sai nếu trả lời nước đôi; đáp án dài so không phân biệt dấu.
- Khoảng tin cậy: bootstrap 2.000 lần theo câu hỏi; so cặp với B5.
- Ghi rõ: bộ chấm được sửa ngày 02/12 sau khi chấm tay phát hiện 4 ca chấm sai, áp dụng cho mọi cấu hình; B5 đổi từ
  81,4% thành 83,4%, thứ tự các cấu hình không đổi.

### 4.3 Hệ thống so sánh và ablation

Bảng B0–B5 + Oracle như đề cương 5.1. Bảng ablation A1–A19: A1–A13 theo đề cương, A14–A19 là bước thêm sau phân tích
lỗi trên dev (key facts, khớp tên, fact_answer, ứng viên theo tên, name_rescue, guard).

## 5. Kết quả (6–8 trang)

### 5.1 OCR (bảng 1, hình `ocr_rec_cer.png`, `ocr_word_recall.png`)

- Cả dây chuyền trên 55 ảnh ViFoodLabel: EasyOCR + VietOCR tốt nhất (CER 0,283, word recall 0,832), EasyOCR 0,321,
  PaddleOCR 0,397.
- Chỉ nhận dạng: VietOCR CER 0,081 so với EasyOCR 0,168.
- O1 hậu xử lý theo từ điển miền: word recall EasyOCR 0,66 lên 0,76; không bật cho QA vì không thắng trên dev.
- Trích giá trị dinh dưỡng (284 trường): OCR + dò dòng 40–50%, VLM Qwen3-VL-2B đọc ra JSON 79,2% (`field_extraction.png`).
  Đây là lý do có vòng 2.

### 5.2 Bảng kết quả chính (bảng 2, hình `main_answer_hit.png`, `main_abstention.png`)

| Hệ thống | R@1 | Trả lời đúng (CI95) | Từ chối đúng | Cit P/R | p50 | VRAM |
|---|---|---|---|---|---|---|
| B0 no-RAG | 0 | 17,1% | 85,8% | – | 0,7 s | 3,0 GB |
| B1 retrieval-only | 79,9% | 42,2% | 85,8% | 0,28/0,28 | 0,15 s | 4,1 GB |
| B2 CLIP + caption | 18,1% | 27,6% | 85,8% | 0,11/0,01 | 2,0 s | 4,4 GB |
| B3 + rerank, lai | 89,9% | 72,4% | 85,8% | 0/0 | 2,3 s | 5,2 GB |
| B4 + bằng chứng, OCR | 89,9% | 79,9% | 85,8% | 1,0/0,01 | 2,7 s | 6,1 GB |
| B5 đầy đủ | 91,5% | 83,4% [78,4; 88,4] | 89,7% | 0,84/0,81 | 2,6 s | 6,1 GB |
| Oracle | 100% | 90,5% | 94,4% | 1,0/0,93 | 1,3 s | 5,9 GB |

Lấy CI95 của các dòng khác ở bảng "Độ chắc chắn" trong summary.md.

Các ý cần viết:
- B2 còn kém B1 vì chỉ dùng CLIP để tìm (R@1 18,1%): CLIP không phân biệt được nhãn chữ. Từ B3 trở đi mỗi bước đều
  tăng điểm; bước lớn nhất là thêm rerank và tìm kiếm lai (B2 → B3, 27,6% lên 72,4%).
- B5 so với B4: tỷ lệ trả lời đúng tăng không có ý nghĩa thống kê, nhưng trích dẫn và từ chối tốt hơn hẳn (B4 không
  bao giờ từ chối). Đây là đóng góp chính của hậu kiểm.
- B5 kém Oracle 7 điểm: khoảng cách do retrieval.
- B0 đạt 17% chủ yếu nhờ đoán "có" ở câu dị ứng.

### 5.3 Tách theo nguồn, ngôn ngữ, loại câu (bảng 3)

- Theo nguồn: OFF quốc tế 98%, ViFoodLabel 87,7%, OFF Việt Nam 76,5%, tự chụp 68% (22% bị từ chối, chủ yếu do dò mâu
  thuẫn báo nhầm trên ảnh tự chụp).
- Theo ngôn ngữ: tiếng Anh 85,7%, tiếng Việt 81,2%.
- Theo loại: thành phần 90%, dinh dưỡng 85,7%, thông tin chung 76,5%, hình thức 57,1%, SP cùng hãng 63,6%.
- Câu nên từ chối: ngoài phạm vi 100%, không có trong kho 71,4%, mâu thuẫn metadata 0% (điểm yếu cần nói thẳng).

### 5.4 Ablation (bảng 4, hình `ablation_answer_hit.png`, `ablation_retrieval_mrr.png`)

Chọn vài ý có số liệu rõ:
- A3: CLIP-only R@1 81,9%, text-only 88,9%, lai 89,4%.
- A5: tăng trọng số BLIP-ITM làm R@1 giảm (0,7 → 69,8%), nên BLIP-ITM chỉ giữ trọng số nhỏ.
- A2: chỉ dùng ảnh 61,8%, chỉ metadata 81,4%, cả hai 83,4%.
- A11: FLAN-T5-base 38,2%, FLAN-T5-large 31,7%, Qwen2.5-1.5B 83,4%. Qwen 3B bị dừng do hết bộ nhớ; kết quả trên dev
  không hơn 1.5B.
- A14 bỏ key facts: 65,3% (giảm 18 điểm); A16 bỏ fact_answer: 74,4%. Hai bước có đóng góp lớn nhất.
- A9 bỏ hậu kiểm: citation recall rơi từ 0,81 xuống 0,23.
- A1 bỏ OCR: gần như không đổi trên bộ chính vì metadata đã đủ; giá trị thật của OCR thấy ở bộ không-metadata (5.6).
- A7 K = 1/3/5 và A12 không dịch: chênh lệch nhỏ, không có ý nghĩa thống kê.

### 5.5 Ngưỡng từ chối A10 (hình `a10_threshold.png`)

Tăng ngưỡng làm giảm cả tỷ lệ trả lời đúng (83,4% ở ngưỡng 0, 65,8% ở 0,1) lẫn độ chính xác từ chối. Điểm
cross-encoder tách kém giữa câu nên trả lời và nên từ chối, nên ngưỡng chọn trên dev là 0 và việc từ chối dựa vào
các tầng khác.

### 5.6 Sản phẩm không có metadata (bảng, hình `nometa_answer_hit.png`)

B5 vòng 1 44,9%; bỏ OCR còn 24,6%; VLM dự phòng 73,9%. Ghi chú: bộ này đã được dùng để tìm lỗi code.

### 5.7 Câu hỏi thực tế (bảng)

Có guard: xử lý đúng 88,6%, định tuyến đúng 90,9%, từ chối nhầm 8,3%, chặn chèn lệnh 100%. Không guard: 70,5%,
40,9%, 25%, 33%.

### 5.8 Vòng 2 (hình `eval2_answer_hit.png`)

- Hai thay đổi chọn trên dev/dev2: VLM dự phòng cho sản phẩm thiếu dữ liệu, VLM đọc dạng bao bì.
- Đã thử và bỏ vì không thắng trên dev: kiểm tra nhất quán số liệu, bge-reranker-v2-m3, mâu thuẫn theo số VLM,
  Qwen3-1.7B. Nên nêu để cho thấy không chọn theo bộ test.
- eval2: 83,3% lên 90,0%. Bộ chính: 83,4% lên 86,4% (Δ +3,0 điểm, CI95 [+1,0; +5,5]); câu bao bì 57,1% lên 92,9%.

### 5.9 Latency và bộ nhớ

B5 p50 2,6 s, p95 4,9 s, VRAM đỉnh 6,1 GB. Nếu có thời gian, thêm bảng thời gian từng bước lấy từ trace.

## 6. Phân tích lỗi (3–4 trang)

### 6.1 Tách theo Oracle (44 ca)

Lỗi đọc/sinh 13, không từ chối khi cần 11, từ chối nhầm 13, lỗi retrieval 7. Lỗi từ chối nhầm do mâu thuẫn tập trung
ở ảnh tự chụp (9/10).

### 6.2 Phân loại thủ công (48 ca, `results/manual_summary.md`)

| Nhóm | Số ca |
|---|---|
| Từ chối nhầm | 13 |
| LLM bịa / diễn giải sai | 9 |
| Không từ chối khi cần | 7 |
| Nhầm SP cùng hãng | 6 |
| Lỗi dữ liệu metadata gốc | 5 |
| Đáp án mẫu sai / chấm sai | 4 |
| OCR đọc sai số | 2 |
| Bộ tách câu nhiều ý | 1 |
| Bỏ sót dị ứng | 1 |

Ghi chú: tách 5 ca "khác" thành "lỗi dữ liệu metadata gốc" như bảng trên. Viết rõ 10/13 ca từ chối nhầm là do bộ dò
mâu thuẫn báo nhầm (OCR lẫn dòng, bắt chữ "đường" trong dòng thành phần, không hiểu khoảng "58–70").

### 6.3 Groundedness (50 câu)

Trung bình 1,46/2; 62% đạt 2 điểm, 16% bị 0. Theo loại: SP tương tự 2,0; thành phần 1,88; giả định sai 1,75; dinh
dưỡng 1,5; thông tin chung 1,11; hình thức 0,62. Ba kiểu thiếu căn cứ: câu đúng nhưng trích ảnh mặt trước khi thông
tin nằm ở mặt sau (Q062, Q063); lấy thông tin từ metadata không có trên ảnh (F014, E097); trích dẫn thừa ảnh của sản
phẩm khác (E009, E012). Điểm quan trọng: chấm tự động tính đúng nhiều câu mà chấm tay chỉ cho 0 hoặc 1, nên
answer_hit không thay được groundedness.

### 6.4 Mười ví dụ (đề cương yêu cầu có ảnh, bằng chứng, giải thích)

Gợi ý chọn, mỗi ví dụ một khung: ảnh, câu hỏi, câu trả lời, nguyên nhân (ghi chú của bạn trong `manual_errors.xlsx`).

1. Q023: báo mâu thuẫn nhầm vì bắt chữ "đường" trong dòng thành phần.
2. E044: nhãn in khoảng "58–70", bộ dò tách thành hai số rời.
3. Q050: OCR đọc "140 g" thành "1409".
4. Q086: hỏi Sting dưa lưới, kho chỉ có Sting dâu, hệ thống trả lời theo Sting dâu.
5. E030: nhầm sang gói rau câu dẻo cùng hãng.
6. Q045: VLM đọc "đậu nành" thành "đậu phộng" do chữ bị đè.
7. E093: BLIP-VQA đoán xuất xứ "Italy" trên lon thịt Vissan.
8. Q109: nhãn tiếng Tây Ban Nha ("azúcares") nên bộ dò mâu thuẫn bỏ sót.
9. Q047: metadata tự thu thập nhập nhầm dị ứng của sản phẩm bên cạnh.
10. Q002: bộ tách câu cắt tại "?!" trong tên "Wtf?! Jungle King".

Thêm một ví dụ thành công để đối chiếu (câu trả lời có trích dẫn đúng và được 2 điểm groundedness).

## 7. Ứng dụng Gradio (2 trang, nhiều ảnh chụp màn hình)

- Bố cục: ô chat, evidence gallery, evidence table, trace (từng bước, thời gian, Top-N), bảng sản phẩm ứng viên.
- Điều khiển: chọn cấu hình B0–B5, Top-K, ngưỡng từ chối, chọn LLM, bật/tắt guard.
- Hội thoại nhiều lượt: câu nối tiếp dùng đúng sản phẩm trong ngữ cảnh (`ctx_only`).
- Warm-up khi khởi động, nhãn ý định cho mỗi câu, lý do từ chối hiển thị rõ.
- Ảnh chụp nên có: một câu đúng có trích dẫn, một câu bị từ chối vì mâu thuẫn, một câu chèn lệnh bị chặn, panel trace.
- Kết quả thử 12 lượt hội thoại trên GPU: thời gian trả lời 2–8 s.
- Link video demo.

## 8. Hạn chế và hướng phát triển (1–2 trang)

Hạn chế (đều có số liệu ở mục 5–6):
- Bộ dò mâu thuẫn báo nhầm do OCR lẫn dòng; không bắt được mâu thuẫn metadata thật (0/7).
- Sản phẩm ngoài kho có tên chứa tên SP trong kho bị trả lời nhầm (không có trong kho: 71,4%).
- Câu hình thức và trích dẫn mặt trước/mặt sau: groundedness thấp.
- OCR trong kho là EasyOCR, chưa dùng VietOCR.
- Câu hỏi sinh từ mẫu chứa gần đúng tên sản phẩm, nên retrieval được lợi so với câu người dùng thật.
- Luật phân loại câu hỏi viết tay; bộ không-metadata đã dùng để tìm lỗi.
- Lỗi dữ liệu nguồn (metadata ViFoodLabel đảo thứ tự, OFF nhập sai).

Hướng phát triển: OCR lại toàn kho bằng VietOCR hoặc VLM; dò mâu thuẫn theo cấu trúc bảng (VLM JSON) thay cho dò
dòng; kiểm tra biến thể vị khi khớp tên; đánh giá với người dùng thật.

## 9. Kết luận (nửa trang)

Nhắc lại bài toán, kết quả chính (83,4% / 89,7%, vòng 2 90,0% trên eval2), và hai bài học có số liệu: tìm theo sản
phẩm rồi mở rộng bằng chứng, và trích sẵn key facts cho LLM nhỏ (bỏ đi mất 18 điểm).

## Phụ lục

- A. Hướng dẫn tái tạo: cài đặt, tải dữ liệu, chạy offline, chạy đánh giá (`python -m src.eval.run_eval`,
  `python -m src.eval.report`), chạy app.
- B. Prompt gửi LLM.
- C. Bảng ablation đầy đủ và bảng chọn cấu hình trên dev (summary.md mục 3 và 6).
- D. Thang chấm groundedness và danh sách nhóm lỗi.
- E. Nguồn dữ liệu và giấy phép.
