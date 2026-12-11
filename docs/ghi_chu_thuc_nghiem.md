# Ghi chú thực nghiệm (cập nhật 01/12/2026)

Tài liệu làm việc: những điểm cần lưu ý khi đọc và trình bày kết quả, những cải tiến đã làm (kèm số liệu),
những việc còn mở. Dùng cho phần *Thiết lập thực nghiệm*, *Kết quả* và *Phân tích lỗi* của báo cáo.

---

## 1. Lưu ý về phương pháp (cần nêu trong báo cáo)

1. **Bộ câu hỏi đánh giá được sinh tự động rồi duyệt tay.** 112 câu, 9 loại, vi/en, đủ 4 nguồn
   (`src/eval/make_questions.py`). Đáp án chỉ lấy từ nguồn đã kiểm chứng: số liệu OFF phải khớp OCR nhãn
   (`nut_matched_fields`), thực thể ViFoodLabel do người gán, dữ liệu tự chụp đã duyệt tay. Mỗi câu có
   `auto_check` (đáp án có đọc được trên OCR ảnh bằng chứng không). Kết quả chỉ là chính thức sau khi duyệt xong
   (`eval/questions.jsonl`).
2. **Không chỉnh tham số trên bộ đánh giá.** Trọng số retrieval/rerank và ngưỡng từ chối được chọn trên
   tập dev riêng 200 câu (`src/eval/tune_retrieval.py`, `results/tune_retrieval.csv`); các cải tiến sinh câu
   trả lời thử trên bộ dev 99 câu (`eval/questions_dev.jsonl`), không trùng sản phẩm nào với bộ đánh giá.
3. **Ngoại lệ phải ghi rõ:** luật phân loại câu hỏi (dinh dưỡng / thành phần / chung / ngoài phạm vi) là luật
   viết tay, được chỉnh khi nhìn bộ câu nháp → độ chính xác phân loại trên bộ đánh giá (100%) là lạc quan.
4. **Câu hỏi sinh từ mẫu chứa gần đúng tên sản phẩm** → retrieval và đặc trưng khớp tên được lợi so với câu
   người dùng thật (gọi tắt, mô tả bằng hình). Nên thêm ~10–15 câu viết tay tự nhiên khi duyệt.
5. **EM gần 0 là bình thường:** hệ thống trả lời bằng câu hoàn chỉnh. Metric chính là `answer_hit`
   (đáp án/alias, hoặc mọi con số với sai số ≤1%, nằm trong câu trả lời) và `num_acc`. Câu có/không chấm theo
   chiều khẳng định/phủ định (không phải theo chữ "chứa" — "không chứa" từng bị tính đúng, đã sửa).
6. **B0 (no-RAG) đạt ~14% chủ yếu nhờ đoán "có"** ở câu dị ứng (nhiều sản phẩm có gluten/sữa thật).
   Nên báo cáo thêm `answer_hit` tách theo loại câu để thấy B0 gần 0 ở câu số liệu.
7. **Recall@K tính theo `product_id` nghiêm ngặt.** Kho có nhiều sản phẩm trùng tên khác mã (nhiều Coca-Cola,
   Monster Energy Ultra có cả bản OFF và bản tự chụp) → một phần "lỗi retrieval" là mơ hồ thật của dữ liệu.
8. **Trích dẫn:** B5 yêu cầu LLM ghi `[IMG-xxxx]`; nếu LLM không ghi, bước hậu kiểm gắn trích dẫn sau
   (ảnh trong bằng chứng chứa đúng con số/từ của câu trả lời). Cột `llm_citations` trong `results/runs/*.jsonl`
   lưu trích dẫn gốc của LLM → báo cáo cả hai để không phóng đại citation recall.
9. **LLM mặc định là Qwen2.5-1.5B-Instruct**, không phải FLAN-T5-large như đề cương, vì FLAN-T5 không viết
   được tiếng Việt. Lý do định lượng nằm ở ablation A11 (FLAN-T5-base/large, Qwen 1.5B/3B).
10. **OCR trong kho tri thức là EasyOCR**, trong khi so sánh CER cho thấy EasyOCR + VietOCR tốt hơn rõ
    (mục 3). A1 hiện chỉ so "có/không OCR"; OCR lại toàn kho bằng VietOCR tốn ~7 giờ (xem mục 5).
11. **Caption BLIP rất chung chung** với ảnh nhãn chữ ("a person holding a bag of food" chiếm ~6% ảnh): chỉ
    hữu ích cho câu hỏi về hình thức bên ngoài; nội dung nhãn phải dựa vào OCR và metadata.
12. **Ngưỡng từ chối theo điểm cross-encoder tách kém:** trên tập dev, 5% câu có sản phẩm đúng ở top-1 vẫn có
    điểm < 0,009 → ngưỡng mặc định 0,01; việc từ chối thực tế đến chủ yếu từ hậu kiểm, LLM và luật ngoài phạm vi.
    A10 quét đủ đường đánh đổi.
13. **Một số số liệu OFF là theo khẩu phần dù ghi "/100 g"** (vd nước tăng lực 210 kcal/100 ml): `auto_check`
    gắn cờ "nghi theo khẩu phần" để người duyệt xem ảnh.
14. **A11 với Qwen2.5-3B:** 3B (~6,5 GB) cộng các mô hình phụ vượt 8 GB VRAM, nên trong lần chạy này CLIP, e5,
    bộ dịch, BLIP-ITM/VQA và cross-encoder chạy trên CPU → latency của A11-3B cao hơn vì lý do phần cứng,
    không so trực tiếp với các cấu hình khác; chỉ so chất lượng (answer_hit, citation, abstention).
15. **Latency** đo sau khi khởi động (warm-up 2 câu) trên RTX 5060 Laptop 8 GB; CPU bị chia sẻ với tác vụ
    khác trong một số lần chạy → p95 có thể cao hơn thực tế.

## 2. Cải tiến đã áp dụng (có số liệu)

| # | Vấn đề phát hiện | Cách sửa | Hiệu quả |
|---|---|---|---|
| 1 | Gộp điểm hybrid điền giá trị thiếu = min → sản phẩm rác của CLIP hòa điểm với sản phẩm đúng | Chấm lại mọi ứng viên ở cả hai nguồn từ embedding đã lưu | R@1 (B1, bộ nháp) 43,8% → 64% |
| 2 | CLIP với câu hỏi dài gần như ngẫu nhiên (B2 CLIP-only: R@1 16%) | Chọn trọng số trên dev: CLIP 0,2 / e5 0,8; rerank 0,5 ret + 0,1 ITM + 0,4 CE | dev: R@1 81,5%, R@3 95%, MRR 0,88 |
| 3 | LLM 1,5B lấy nhầm chất (hỏi đường trả lời chất béo/caffeine) | Bước *key facts*: trích sẵn giá trị đúng chất được hỏi + dòng OCR lên đầu context | 15 câu thử: answer_hit 33% → 47% |
| 4 | Phân loại nhầm "How much fat does X **contain**" thành câu thành phần; tên SP chứa từ khóa ("Sữa Chua", "Monster **Energy**") | Ưu tiên khung câu hỏi; chọn chất đứng sau "how much/bao nhiêu" | 30 câu thử: 47% → 87% |
| 5 | Hậu kiểm bỏ lọt số đúng-nhưng-sai-dòng (0,9 g carbohydrate trả lời cho đường) | Số phải nằm ở dòng/trường của đúng chất được hỏi | chặn đúng ca Monster |
| 6 | Kiểm tra mâu thuẫn hủy câu đúng vì SP *khác* trong context; 346 vs 347 kcal bị coi là mâu thuẫn | Chỉ xét SP top-1; dung sai 5%; chấp nhận số đã sửa lỗi OCR ("<05g" = 0,5) | hết 2 ca từ chối nhầm trong thử nghiệm |
| 7 | Số float32 in thô (33.599998474121094); khối bằng chứng không ghi tên SP | Làm tròn 2 chữ số; gắn `product:` vào mỗi khối | |
| 8 | Đáp án mẫu bị làm tròn 1 chữ số (0,88 → 0,9) | Giữ 2 chữ số như nhãn | |
| 9 | Chấm có/không sai ("không chứa" khớp alias "chứa") | Chấm theo chiều khẳng định/phủ định; câu giả định sai có luật riêng | |
| 10 | Nhầm SP cùng hãng khác vị | Đặc trưng khớp tên câu hỏi ↔ tên SP trong rerank (w=0,5, chọn trên dev) | dev: R@1 81,5% → 87,5%, R@3 giữ 95% |

### Bảng chính lần 1 (bộ nháp 112 câu, trước cải tiến 10–13) — mốc "trước"

| Cấu hình | R@1 | MRR | answer_hit | num_acc | cit P/R | abst_acc | abst P/R | p50 ms |
|---|---|---|---|---|---|---|---|---|
| B0 no-RAG | – | – | 14,0% | 2,4% | – | 76,8% | 0/0 | 1069 |
| B1 retrieval-only | 86,0% | 0,904 | 40,7% | 59,5% | 27/27% | 76,8% | 0/0 | 216 |
| B2 CLIP + LLM | 16,3% | 0,194 | 14,0% | 7,1% | – | 76,8% | 0/0 | 1985 |
| B3 + hybrid + rerank | 87,2% | 0,912 | 60,5% | 73,8% | 0/0 | 76,8% | 0/0 | 2286 |
| B4 + bằng chứng + OCR + key facts | 87,2% | 0,912 | **66,3%** | 83,3% | 0/0 | 76,8% | 0/0 | 2403 |
| B5 + hậu kiểm + từ chối | 87,2% | 0,912 | 60,5% | 78,6% | 76/73% | **85,7%** | 75/58% | 2202 |
| Oracle | 100% | 1,0 | 67,4% | 88,1% | 100/90% | 88,4% | 93/54% | 1195 |

Đọc bảng: CLIP-only (B2) gần như không tìm được sản phẩm khi hỏi bằng câu dài → hybrid với e5 là bắt buộc.
Oracle chỉ hơn B5 ~7 điểm → lỗi chủ yếu ở khâu đọc/sinh, không phải retrieval. B5 đánh đổi ~6 điểm trả lời
để có trích dẫn và từ chối. Theo loại câu (B5): dinh dưỡng 89%, giả định sai **0/7** (LLM 1,5B không biết
"wholewheat flour" chứa gluten → trả lời "gluten-free"), không có trong kho chỉ từ chối 2/8 (trả lời về SP cùng
hãng khác vị, vd hỏi Sting dưa lưới → trả lời Sting dâu).

### Cải tiến lần 2 (sau bảng chính lần 1; thử trên bộ dev trước khi dùng)

| # | Vấn đề | Cách sửa |
|---|---|---|
| 11 | LLM nhỏ thiếu kiến thức dị ứng (giả định sai 0/7) | Key facts cho câu dị ứng: dò nguồn (wheat/bột mì/barley… → gluten; whey/lactose… → sữa) trong thành phần + OCR, tag dị ứng OFF, dấu vết (traces) → "CONTAINS gluten (ingredients include 'wheat')". Thử 7/7 câu giả định sai ra kết luận đúng. *Lưu ý: với SP OFF, tag dị ứng cũng là nguồn sinh đáp án mẫu → báo cáo kèm căn cứ từ khóa độc lập.* |
| 12 | Câu "thành phần đầu tiên" trả lời sai (Q042 "đường" thay vì "BỘT MÌ") | Key fact: mục đầu của danh sách thành phần |
| 13 | Nhầm SP cùng hãng khác vị trong key facts (C2 5,49 vs 5,4) | Tùy chọn `facts_top1` (chỉ trích cho SP top-1) — chọn trên dev |
| 14 | Không từ chối SP không có trong kho (2/8) | `name_abstain = 0,65`: từ chối khi điểm khớp tên top-1 < 0,65. Chọn trên dev (`results/dev_name_abstain.csv`): điểm khớp tên tách tốt hơn hẳn điểm cross-encoder (TB 0,49 với câu ngoài kho vs 0,88 với câu có đáp án). Ở 0,65: từ chối 12/12 câu ngoài kho; 8/74 câu có đáp án bị chặn nhưng **6/8 trong đó top-1 vốn đã sai SP** (sẽ trả lời sai nếu không chặn) → chỉ mất 2 câu đúng |

| 15 | Câu "nhãn có cảnh báo dị ứng gì?" bị LLM diễn giải lại bằng tiếng Anh, sai/thiếu (dev D055–D060) | Key fact chép nguyên văn cảnh báo in trên nhãn (`allergens` của SP tự chụp = chữ trên nhãn, đã duyệt tay); SP OFF dùng tag + traces. *Lưu ý: đây cũng là nguồn đáp án mẫu của loại câu này → nêu trong báo cáo* |
| 16 | ~10% câu tiếng Việt được trả lời bằng tiếng Anh (B5 lần 1: 5/49; đúng 2/5 so với 28/44 ở nhóm còn lại) | `lang_guard`: phát hiện câu trả lời tiếng Anh (≥ 3 từ chức năng tiếng Anh, < 2 từ có dấu ngoài tên SP) → sinh lại một lần với mồi "Trả lời bằng tiếng Việt:". Đo bằng `dev_B5_v3_nolang` |
| 17 | A11 Qwen2.5-3B lỗi toàn bộ | Lỗi code: `encode_e5` luôn gửi input lên cuda kể cả khi e5 nằm trên CPU → dùng thiết bị của mô hình. Thêm cờ `run_eval --aux-cpu` |
| 18 | Từ chối theo tên chặn nhầm câu đúng (dev: "Pepsi có bao nhiêu đường trong 320ml?" điểm 0,50) | Đổi sang **độ phủ tên**: tỉ lệ từ trong tên SP (không kể hãng) có trong câu hỏi, so mờ ≥ 85. Trên dev_B4_v3: mọi ngưỡng 0,6–0,8 chặn 12/12 câu ngoài kho và 0/67 câu top-1 đúng (cách cũ ở 0,65 chặn nhầm 2/67); chọn 0,6 để chịu viết tắt. *Lưu ý: câu dev sinh theo mẫu nên luôn chứa đủ tên → độ phủ của câu thật có thể thấp hơn* |
| 19 | Câu dinh dưỡng bị xếp "ngoài phạm vi" vì tên SP có "PRICE" ("…5K PRICE") | Dò từ khóa ngoài phạm vi theo ranh giới từ, bỏ qua từ IN HOA; thêm "what is the" vào khung hỏi lượng. Loại câu dự đoán khớp loại gốc trên cả bộ dev và bộ nháp |
| 20 | LLM sinh thẻ rác "[TABLE-IMAGE-0615]" → hậu kiểm tưởng là số, chặn câu đúng | Xóa thẻ trong ngoặc vuông không phải trích dẫn [IMG-xxxx] trước hậu kiểm |
| 21 | Kiểm tra mâu thuẫn so "fat 3,8 g" với "103 mg" (dòng cholesterol kế bên) | Bỏ số mang đơn vị không thuộc chất đang xét (mg với chất tính bằng g, %…) |
| 22 | Chấm sai đáp án dạng danh sách ("bột mì, tôm, cá **và** sữa" vs "Bột mì, tôm, cá, sữa.") | answer_hit: đáp án mẫu có ≥ 2 mục, không chứa số → đúng khi có đủ mọi mục. *Đổi cách chấm → mọi bảng được chấm lại cùng quy tắc* |
| 24 | Dev: VietOCR kém EasyOCR 4 điểm (61,3% vs 65,3%; 5 câu khác, thua 4 thắng 1). Nguyên nhân: VietOCR đọc **đúng** dòng thành phần "Thành phần: Đường, nước, nước cốt chanh 12%…" → kiểm tra mâu thuẫn tưởng là dòng giá trị đường và chặn câu trả lời (3/4 câu thua); EasyOCR đọc sai chữ "Đường" nên tình cờ không bị | Kiểm tra mâu thuẫn bỏ qua dòng danh sách thành phần (có "thành phần/ingredient" hoặc ≥ 2 dấu phẩy). Sau sửa: 3 câu hết bị chặn nhầm, 0 lần báo nhầm trên câu dinh dưỡng có đáp án ở dev, vẫn bắt được Q108. *Hạn chế: chỉ phát hiện 1/6 câu mâu thuẫn thật của bộ nháp — nêu trong phân tích lỗi.* (Thử thêm điều kiện "số phải có đơn vị" thì mất cả Q108 vì bảng tiếng Anh hay in số trần → bỏ.) VietOCR còn giúp retrieval (D028: hạng 4 → 1) |
| 25 | Kiểm tra bộ câu hỏi đã duyệt (104 + 35 câu): 0 lỗi cấu trúc; phát hiện 3 chỗ hàm chấm cho **đúng oan** | (a) "được **đóng gói** trong chai" khớp đáp án "gói" → bỏ "đóng gói" trước khi so; (b) câu bao bì trả lời nước đôi "túi **hoặc** hộp" → nhắc ≥ 2 loại bao bì là sai (bỏ cụm từ tên SP như "Ngũ **cốc**" khi đếm); (c) đáp án trùng số khẩu phần (M018 "100 g" chất béo/100 g: "50 g trong 100 g" từng được chấm đúng) → bỏ cụm "trong/per/cho 100 g/ml" khỏi câu trả lời trước khi chấm số và chữ. Alias dạng danh sách cũng chấm theo quy tắc đủ mục. Trên lần chạy cũ chỉ đổi 1 câu (B5 Q068) |
| 26 | Phân tích 11 câu trả lời sai của dev_B5_v4: **5/11 là câu giả định sai** — key fact ghi "CONTAINS gluten (wheat)" nhưng LLM 1,5B vẫn thuận theo giả định ("Có, không chứa gluten"; D102 còn tự mâu thuẫn); 1 câu cảnh báo dị ứng bị bịa thêm | `fact_answer` (mặc định tắt, thử `dev_B5_v4_fact`): câu trả lời trái với kết luận key fact (có/không/có thể chứa vết chất dị ứng; cảnh báo in trên nhãn; thành phần đầu tiên) → thay bằng câu dựng từ bằng chứng, kèm trích dẫn. Câu giả định ("không chứa X phải không?", "X-free, right?") được trả lời "Không. … có chứa X: thành phần có 'wheat'" |
| 27 | 5/11 "câu sai" là lỗi chấm: đáp án dev chưa duyệt ghép 3 công ty + địa chỉ (D062 trả lời đúng công ty đầu vẫn bị chấm sai); "Vietnam" vs "Việt Nam"; "Cty CP" vs "Công ty Cổ phần" | Chấm: chuẩn hóa đồng nghĩa (Việt Nam, công ty, cổ phần); đáp án ≥ 10 từ → đúng khi nêu đúng thực thể đầu tiên (trước dấu phẩy). Áp cho mọi cấu hình. Dev: B5 v4 72,0% → 76,0%, B4 v4 → 85,3% |
| 28 | 8/75 câu dev top-1 sai SP: (a) kho có **29 nhóm SP trùng tên** (69 SP, chủ yếu ViFoodLabel chụp cùng SP nhiều lần: "BÁNH CHOCOPIE" ×4) → lấy bản trùng; (b) tên ViFoodLabel đảo thứ tự ("XÀO A-ONE THỊT LY VỊ (MÌ HƯƠNG") nên e5 bỏ sót, SP đúng không có trong top-10 (D047, D063) | (a) không gộp (các cỡ gói có thể khác số liệu); thêm chỉ số phụ `R@1_name` (đúng nếu top-1 trùng tên + hãng). (b) `name_cands` (mặc định tắt, thử `dev_B5_v4_names` với N=5): nguồn ứng viên theo CHỮ — so khớp mờ câu hỏi với tên 1.451 SP, luôn đưa vào rerank. Riêng bước này tìm được SP đúng 73/75 câu dev và cứu đúng D047, D063 |
| 29 | Qwen2.5-3B (A11) trên dev, đủ 99 câu: answer_hit **66,7%** vs 76,0% của 1,5B; p50 11,9 s vs 2,7 s (mô hình phụ phải chạy CPU, tiến trình chiếm ~25 GB bộ nhớ ảo → máy suýt hết page file) | Giữ Qwen2.5-1.5B. *Lưu ý vận hành: không chạy gì khác khi đang chạy 3B* |
| 30 | Biến thể dev v4 (75 câu có đáp án; mốc B5 v4 76,0%): **ngưỡng 0 → 82,7%**, từ chối đúng 94,9%, vẫn 24/24 câu cần từ chối · bỏ dịch 80,0% nhưng R@1 89,3 → 86,7% · tắt kiểm tra ngôn ngữ 74,7% · OCR dự phòng 72,0% · O1 74,7% · Qwen 3B 66,7% | Chọn: **ngưỡng từ chối 0** (A10 trên bộ chính cũng vậy); giữ dịch (thử lại kết hợp ngưỡng 0), giữ `lang_guard`, OCR luôn đưa vào, O1 không bật cho QA. Mặc định đổi khi chốt cấu hình (đang có lần chạy dùng mặc định cũ) |
| 31 | Sau ngưỡng 0, còn 5 câu bị từ chối vì tên — cả 5 top-1 sai SP, nhưng SP đúng ở hạng 2 (D050 "HẠT ĐẬU MIX…", D058 "Canned Beef" bị nhầm "Ground Beef") | `name_rescue` (mặc định tắt): top-1 khớp tên kém mà một SP khác trong **top-3** khớp tên ≥ **0,8** → chọn SP đó. Quét trên dev: K=3/ngưỡng 0,8 cứu 2, chọn nhầm 0; ngưỡng 0,6 làm 2 câu ngoài kho bị trả lời nhầm; K=5–10 chọn nhầm D009 |
| 32 | Nhóm không-metadata (bộ đã duyệt, **chỉ báo cáo, không chỉnh theo**), cấu hình cũ (ngưỡng 0,01): không OCR 11,4% · EasyOCR 25,7% · VietOCR 28,6% (B4 45,7%) · O1 không đổi; R@1 68,6%; B5 từ chối 12/35 (6 do ngưỡng 0,01, 4 do tên) | Kết luận cho báo cáo: khi không có metadata, OCR là nguồn duy nhất (11% → 29–46%); chạy lại với cấu hình cuối trong `official.sh` |
| 33 | VLM trích JSON: 3/20 ảnh đầu JSON hỏng — VLM **sinh lặp** danh sách thành phần ("sữa tươi", "sữa bột", … ) tới hết 1.024 token nên JSON bị cụt (phần dinh dưỡng phía trước vẫn đủ); có ảnh trả thành phần dạng danh sách | `parse_json` cứu JSON cụt: lấy khẩu phần + từng chất {name, value, unit} đã đóng ngoặc → 20/20 ảnh đọc được, 20/20 có bảng dinh dưỡng; `to_lines` nhận danh sách và bỏ mục lặp. Không đổi cách sinh (giữ nhất quán giữa đo và dùng) |
| 34 | **O2 – VLM trích JSON (Qwen3-VL-2B) trên split test**: JSON đọc được 55/55 ảnh (sau sửa 33), 33,4 s/ảnh; **trích đúng giá trị dinh dưỡng 79,2%** (284 trường) vs EasyOCR 40,5% · +O1 41,9% · EasyOCR+VietOCR 50,0% · Qwen3-VL chép toàn trang 70,4% | Hỏi VLM đúng thứ cần (JSON) tốt hơn chép toàn trang 8,8 điểm và hơn OCR tốt nhất 29 điểm. Đang chạy cho 478 ảnh của SP trong bộ câu hỏi → đo trên QA (`dev_B5_v4_vlm`, nhóm không-metadata) |
| 35 | Dev, trên nền ngưỡng 0 (82,7%): **`fact_answer` → 89,3%** (thắng D060, D097, D099, D101, D102; thua 0) · **`name_cands=5` → 86,7%**, R@1 89,3 → 92,0%, từ chối đúng 97,0% (thắng D047, D059, D063; thua 0) | Cả hai giữ cho cấu hình cuối (chờ `dev_B5_v5` kết hợp) |
| 36 | D098 "…is milk-free, right?" không được `fact_answer` sửa: câu bị xếp loại "general" vì không có từ khóa thành phần → không có key fact | `classify`: câu nhắc chất dị ứng kèm "free / chứa / contain / phải không / right?" → loại thành phần. Đối chiếu trước/sau trên bộ dev, nháp, câu hỏi thực tế dev: chỉ D098 đổi loại. *Có hiệu lực từ các lần chạy dev bắt đầu sau 12:40 (rescue, guard, v5, câu hỏi thực tế)* |
| 37 | Dev trên nền ngưỡng 0 (82,7%): bỏ dịch 84,0% nhưng R@1 89,3 → 86,7% (giữ dịch) · `name_rescue` 85,3%, R@1 92,0% · guard riêng 81,3% (−1,4: D026 "…5K **PRICE**" bị xếp "hỏi giá") · **kết hợp v5 (ngưỡng 0 + fact_answer + name_cands=5 + name_rescue + guard): answer_hit 96,0%, R@1 93,3%, num_acc 91,8%, cit P/R 86/87%, từ chối đúng 98,0%, abst_R 100%** (B4: 85,3%). Còn 3 lỗi: D009 (SP trùng tên "Zero cocacola"), D026 (guard), D066 (đáp án dev ghép địa chỉ) | Guard: dò từ khóa giá/sức khỏe bỏ qua từ IN HOA (giống classify). Câu hỏi thực tế dev vẫn định tuyến 100%. **Cấu hình cuối đề xuất = v5** (+ VLM nếu `dev_B5_v4_vlm` thắng). Áp dụng trước lần chạy chính thức: tính năng thuộc bước retrieval (name_cands) cho B3–B5; thuộc bước trả lời/từ chối (fact_answer, name_rescue, guard) chỉ cho B5; ngưỡng 0 làm mặc định |
| 38 | Câu hỏi thực tế (dev, nền v5): **có guard** định tuyến đúng 95,5%, hành vi đúng 87,5%, trả lời đúng 77,1%, từ chối nhầm 16,7%, từ chối đúng 100% · **không guard** 40,9% / 83,0% / 70,8% / 22,9% / 97,5% (lọt 1 câu chèn lệnh). Lỗi còn lại (dev): (a) 3/6 câu sức khỏe + số liệu bị chặn — guard định tuyến đúng nhưng `classify` phía sau thấy "tiểu đường/giảm cân" nên chặn "ngoài phạm vi"; (b) câu nối tiếp ("And what about salt? — Fusilli") vẫn tìm lại SP và tìm nhầm → báo "không có trong kho"; (c) mâu thuẫn giả với năng lượng ("Energy 16% 11,.3g" so 471 kcal); (d) câu không dấu bị trả lời tiếng Anh (kiểm tra ngôn ngữ coi tên SP có dấu là tiếng Việt mới) | (a) guard bỏ vế sức khỏe khỏi câu (`strip_health`) + `classify` không chặn câu health_fact; (b) câu nối tiếp: tra thẳng SP ngữ cảnh theo tên (`pid_by_name`), đưa lên đầu, không chặn theo tên; (c) năng lượng: chỉ so số có đơn vị kcal/kJ/cal; (d) so từ ở dạng bỏ dấu. Kiểm chứng: **cổng kiểm tra trong `evening.sh`** — chạy lại cấu hình cuối trên dev + câu hỏi thực tế dev, kém v5 quá 1 câu thì dừng, không chạy chính thức |
| 39 | **Người dùng rà soát code (01/12 ~14:00)** — đã kiểm chứng từng điểm trên code, đều đúng: (1a) khi metadata bị ẩn, key fact khẳng định "no allergen warning recorded" → xúi LLM trả lời sai; câu "thành phần đầu tiên" bỏ qua dòng [VLM] Thành phần; (1b) `ocr_snippet` câu thông tin chung chỉ lấy 8 dòng đầu → mất dòng nhà sản xuất ở cuối nhãn; (1c) hậu kiểm chặn câu đúng khi LLM nhắc lại số trong câu hỏi ("in 30 grams"); (2) `conflicts` chỉ xét "100" có trong toàn văn bản, và dòng [VLM] theo khẩu phần 30 g bị đem so với số /100 g → mâu thuẫn giả; quyết định VLM chỉ theo dev có metadata thì không đo được giá trị VLM; (3) "and" thiếu trong từ đệm → câu nối tiếp tiếng Anh không dùng được ngữ cảnh (lỗi của sửa 38b); (4) report.py: chưa có bảng O1/O2/không-metadata/câu hỏi thực tế, ablation sắp theo chuỗi (A10 trước A2) | (1a) đọc cảnh báo / thành phần từ dòng [VLM] rồi OCR; không đọc được thì không khẳng định; câu mẫu `fact_answer` chỉ dựng từ metadata hoặc VLM (không từ OCR); (1b) thêm từ khóa nhà sản xuất / khối lượng / xuất xứ; (1c) bỏ qua số đã có trong câu hỏi; (2) nhãn phải có "100 g/ml" thật, bỏ dòng [VLM] khẩu phần khác 100; quyết định VLM theo **dev có metadata + dev không-metadata** (`eval/questions_nometa_dev.jsonl`, 62 câu dựng từ bộ dev); `official.sh` luôn chạy nhóm không-metadata cả VLM bật/tắt; (3) thêm "and/also/else/more…"; (4) report.py thêm mục 1b, 1c, 6, 7, 8, sắp ablation theo số, R@1_name, và **mục 4 nay chấm lại bằng hàm chấm hiện tại** (trước dùng cột hit cũ trong file). *Lưu ý phương pháp: (1a–1c) được phát hiện qua câu sai của nhóm không-metadata (bộ đánh giá) → đây là sửa lỗi logic, không chỉnh tham số; báo cáo phải ghi nhóm này đã được dùng để tìm lỗi* |
| 40 | Bộ đánh giá nhỏ (~80 câu có đáp án → CI 95% ±8 điểm; nhóm không-metadata 35 câu → ±15) | Đợt câu bổ sung (`make_extra_questions.py`, SP chưa dùng ở bất kỳ bộ nào): 113 câu → người dùng duyệt: **106 câu** (bỏ 7, sửa 49), gộp vào bộ chính → **210 câu**. report.py thêm CI 95% bootstrap và so sánh ghép cặp với B5 ("có ý nghĩa" = CI không chứa 0). Kiểm tra tự nhất quán của hàm chấm trên cả bộ chính + bổ sung: câu nêu đúng đáp án đều được chấm đúng; phát hiện lỗi ranh giới số ("0 g" khớp nhầm trong "7.0 g") → sửa: số không được đứng sau dấu chấm/trước ".chữ số" |
| 41 | Đợt bổ sung thứ hai, nhắm vào chỗ CI rộng nhất (`make_more_questions.py`, SP chưa dùng ở bất kỳ bộ nào): **39 câu không-metadata** (→ nhóm này ~74 câu, CI ~±11) và **27 câu loại khó** cho bộ chính (8 bao bì, 7 giả định sai, 6 mâu thuẫn, 6 SP không có trong kho viết tay — hãng thật vị bịa, kiểm tra SP gần nhất trong kho đều là vị khác) | Chờ duyệt (`--set nometa_extra`, `--set extra2`). Gộp: bộ chính đọc `questions.jsonl` + `questions_extra.jsonl` + `questions_extra2.jsonl`; `official.sh` ghép nhóm không-metadata thành `questions_nometa_all.jsonl` và **luôn đọc bù VLM cho SP của nhóm này** (64 ảnh, ~37 phút) để so VLM bật/tắt công bằng dù cấu hình chính có bật VLM hay không. Không phủ toàn bộ SP: không duyệt kịp (đợt trước 44% câu phải sửa/bỏ) và độ chính xác tăng chậm (±5 → ±3 cần ~500 câu) |
| 42 | **Máy treo ~14:50, người dùng khởi động lại 15:15**: mọi tiến trình nền mất. Kiểm tra sau khởi động: 81 file jsonl, metadata, index FAISS/npy, cache OCR/caption/VLM đều đọc được, không dòng nào hỏng; VLM giữ 200 + 55 ảnh (mất ≤ 9 ảnh đang đọc dở). Nguyên nhân nhiều khả năng do bộ nhớ ảo cạn (trước đó nhiều lần chỉ còn 2–3 GB; page file phình ~24 → ~32 GB) vì VLM trên GPU + nạp pipeline trên CPU để kiểm tra | Chạy lại `scripts/resume.sh` (VLM phạm vi `dec` = SP nhóm không-metadata + dev trước, đủ để quyết định VLM; chỉ đọc tiếp bộ chính nếu bật VLM). Chống treo: `scripts/watchdog.ps1` mỗi 20 s — bộ nhớ ảo < 3 GB khi chạy Qwen 3B → dừng riêng 3B; < 1,5 GB → dừng python lớn nhất; log `results/log_watchdog.txt`. `official.sh` bỏ `set -e` để một bước bị dừng không làm mất báo cáo cuối. Không nạp mô hình trên CPU khi chuỗi đang chạy. Người dùng chọn giữ A11 Qwen 3B (chạy cuối, có canh chừng) |
| 43 | **Quyết định VLM (tự động, 16:51)**: cấu hình cuối trên dev có metadata 96,0% → **có VLM 89,3%** (từ chối đúng 99,0 → 94,9%); dev không-metadata 46,8% → **có VLM 64,5%** → quy tắc (giúp không-metadata VÀ không hại có-metadata) chọn **không VLM**. Cổng kiểm tra qua (cuối 96,0%/99,0% vs v5 96,0%/98,0%). Chạy chính thức bắt đầu 16:55 với LABELWISE_VLM=0 | Kết quả gợi ý thiết kế tốt hơn cả hai: **VLM dự phòng** (`LABELWISE_VLM=fallback`): dòng VLM chỉ đưa vào bằng chứng của SP thiếu dữ liệu cấu trúc mà câu hỏi cần (bị ẩn metadata, hoặc `meta_covers` = sai). Đánh giá ngay sau lần chạy chính thức (`overnight_kb.sh`: dev, dev không-metadata, nhóm không-metadata chính thức → `B5_vlmfb`). Bỏ VLM toàn kho (VLM không bật luôn; ở chế độ dự phòng SP trong kho đều có metadata nên gần như không dùng tới) → tiết kiệm ~20 giờ GPU |
| 44 | Tiến trình `run_ablation` (mọi ablation trong MỘT tiến trình python) tăng bộ nhớ dần: 10,5 GB (19:07) → 18,0 GB (19:42); bộ nhớ ảo trống 17,1 → 9,6 GB. Mỗi lần chạy tạo Pipeline mới nhưng bộ nhớ không trả hết cho hệ điều hành | Không sửa được tiến trình đang chạy; canh chừng sẽ dừng nó trước khi máy treo (ngưỡng 1,5 GB). Lưới an toàn: `overnight_kb.sh` chạy nốt ablation còn thiếu (không `--force`, bỏ A11) rồi cập nhật báo cáo. *Sửa gốc về sau: chạy mỗi ablation trong một tiến trình riêng* |
| 45 | **Vòng 2** (người dùng đồng ý; báo cáo cách A: giữ kết quả vòng 1 làm chính, vòng 2 báo kèm và ghi rõ làm sau khi đã thấy kết quả vòng 1; thêm bộ đánh giá mới). Kết quả chính thức vòng 1 (232 câu): B5 81,4% [75,9–86,4], Oracle 89,4% → ~nửa phần hụt do retrieval; yếu: bao bì 43%, mâu thuẫn 0%, ngoài kho 71% | 5 hướng, mỗi hướng sau cờ mặc định tắt, thử trên dev trước: **#1 `fact_num`** (số dinh dưỡng LLM khác key fact top-1 → câu dựng từ key fact); **#2 `ce_model=bge_reranker`** (BAAI/bge-reranker-v2-m3, tải về `models/` ổ D); **#3 `vlm_pack`** (VLM đọc dạng bao bì từ ảnh mặt trước, offline `vlm_extract pack`, + câu mẫu trong fact_answer); **#4 `vlm_conflict`** (số VLM đọc ở cột 100 g lệch metadata mà không dòng OCR nào ủng hộ metadata → mâu thuẫn); **#5 `llm=qwen3-1.7b`** (tắt thinking). Bộ dev cũ không có câu bao bì/mâu thuẫn (luôn cần duyệt tay nên bị loại) → **dev2** (25 câu: 12 bao bì, 7 giả định sai, 6 mâu thuẫn) để thử #3/#4; **eval2** (75 câu mới, cân bằng) để báo cáo vòng 2. `scripts/round2_dev.sh` tự chạy sau chuỗi đêm |
| 46 | **Canh chừng bộ nhớ đã can thiệp 22:10:43**: khi nạp Qwen2.5-3B (A11, mô hình phụ trên CPU) bộ nhớ ảo tụt từ > 7 GB xuống **0,5 GB** trong < 20 s → dừng tiến trình 3B (24,9 GB). Máy không treo; `official.sh` chạy tiếp, báo cáo cuối hoàn tất 22:10:51. A11 trên bộ chính thức: FLAN-T5 base 38,2%, large 31,7% (num_acc 4,5%) vs Qwen2.5-1.5B 81,4% | Qwen2.5-3B: báo cáo dùng kết quả dev (66,7% vs 76,0% của 1,5B, chậm 4,4×) và ghi rõ không chạy được trên bộ chính thức với 8 GB VRAM + 15 GB RAM. Ablation chính thức A1–A19 đầy đủ (xem summary.md mục 3) |
| 47 | **VLM dự phòng** (`LABELWISE_VLM=fallback`): dev có metadata **96,0%** (= không VLM; VLM luôn bật 89,3%), cit_R 90,7%; dev không metadata **64,5%** (= VLM luôn bật; không VLM 46,8%); chính thức không metadata (69 câu) **73,9%** (= VLM luôn bật; không VLM 43,5%; không OCR 23,2%) | Lấy được phần tốt của cả hai chế độ → đề xuất làm hệ thống cuối (chọn theo dev; bộ chính thức xác nhận). Bộ chính 232 câu: mọi SP có metadata nên kết quả = không VLM (không cần chạy lại) |
| 48 | **Vòng 2 trên dev (99 câu, mốc = cấu hình cuối 96,0%)**: #1 `fact_num` 94,7% (thắng 0, thua 1) ✗ · **#2 bge-reranker 96,0%** (thắng 1, thua 1; num_acc 93,9 → 95,9%; từ chối đúng 99 → 100%; +0,9 GB VRAM) ≈ · #4 `vlm_conflict` 90,7% (thua 4 — đều câu năng lượng: VLM chép số **kJ** nhưng ghi đơn vị kcal, 81 ≈ 19 kcal × 4,184) · #5 Qwen3-1.7B 92,0% (thua 3) ✗ | Bỏ #1, #5. #4: bỏ qua khi số VLM / 4,184 khớp metadata (lỗi tìm trên dev) → thử lại `dev_r2_vlmconf2`, `dev2_vlmconf2`. #2 cân nhắc giữ (không thua về trả lời, hơn ở số liệu và từ chối). #3 chờ dev2 |
| 49 | **Vòng 2, kết quả đủ trên dev + dev2**: #3 `vlm_pack` dev2 63,2 → **84,2%** (bao bì 58 → 92%) ✓ · #2 bge dev 96,0% (=) nhưng dev2 63,2 → 52,6% ✗ · #4 `vlm_conflict` sau sửa kJ: dev 96,0 → 94,7% (vẫn chặn nhầm 1 câu natri D035), dev2 bắt 1/3 mâu thuẫn → được 1 mất 1 ✗ · #1, #5 ✗ | **Cấu hình vòng 2 = cuối vòng 1 + VLM dự phòng + `vlm_pack`**. `scripts/round2_official.sh`: bộ chính 232 câu (B5_r2), **eval2 75 câu mới** (B1, B4, B5 vòng 1, B5 vòng 2, Oracle), nhóm không-metadata, câu hỏi thực tế — chạy sau khi duyệt eval2 |
| 50 | **Vòng 2 chính thức (02/12 00:28–01:06)**. **eval2 (68 câu mới, phép so sạch)**: B5 vòng 1 83,3% → **vòng 2 90,0%** (Δ +6,7 [+1,7; +13,3], có ý nghĩa); bao bì 43 → 86% (7 câu), thành phần 88 → 94%; từ chối đúng 89,7% (=); B4 78,3%, B1 50,0%, Oracle vòng 2 96,7%. Yếu còn lại: SP không có trong kho 3/6, mâu thuẫn 0/2. **Bộ chính 232 câu** (đã nhìn kết quả vòng 1 — có thể lạc quan): 81,4 → 84,9% (Δ +3,5 [+0,5; +6,5]; thắng 8/thua 1), bao bì 43 → 79%. Không-metadata: 73,9% (= VLM dự phòng). Câu hỏi thực tế: 88,6% (=) | Báo cáo: vòng 1 là kết quả chính; vòng 2 trình bày riêng (summary.md mục 9) với eval2 là bằng chứng chính cho vòng 2 |
| 51 | **Cấu hình cuối thành mặc định** (02/12 ~01:30): preset B5/Oracle có `vlm_pack`; `configs/final.env` = `LABELWISE_VLM=fallback`; app tự nạp `final.env`. VLM đọc bao bì cho **toàn bộ 946 ảnh mặt trước** (0,4 s/ảnh, ~6 phút) để app trả lời câu bao bì mọi SP. Thử app trên GPU (12 câu hội thoại): bộ lọc, câu nối tiếp, không dấu, bao bì, fact_answer đều đúng; 2–8 s/câu. Phát hiện khi thử app: câu nối tiếp trộn số của nhiều SP cùng hãng (Coca-Cola / Zero) | `ctx_only` (chỉ app bật): câu nối tiếp dùng bằng chứng của đúng SP ngữ cảnh. Hạn chế ghi nhận (không chỉnh theo bộ đánh giá): mâu thuẫn giả do OCR đọc nhầm dòng (Monster Ultra), SP không có trong kho khi tên SP trong kho là tập con của câu hỏi ("Pepsi vị chanh dây" → trả lời theo Pepsi). Tái hiện vòng 1: `LABELWISE_VLM=0 … --set vlm_pack=false`. File chấm tay: `results/manual_groundedness.xlsx` (50 câu B5 vòng 1), `results/manual_errors.xlsx` (48 ca lỗi) — `python -m src.eval.make_manual_sheets summarize` sau khi chấm |
| 23 | Ngưỡng cross-encoder 0,01 chặn 5 câu dev mà **top-1 đều đúng SP** (cross-encoder cho điểm ~0 cả với SP đúng) | Chờ `dev_B5_v4_thr0` để quyết; nhiều khả năng đặt 0 (A10 trên bộ chính cũng cho thấy vậy) |

Phân tích dev_B5_v3 vs dev_B4_v3 (13 câu B4 đúng mà B5 sai): ngưỡng cross-encoder 5, tên 3, chấm danh sách 2,
mâu thuẫn sai đơn vị 1, phân loại sai 1, thẻ rác 1 → các sửa 18–23. Mốc mới `dev_B5_v4` (chạy đầu `after_dev.sh`).

### Ablation lần 1 (bộ nháp 112 câu, code trước cải tiến 11–14; so với B5: R@1 87,2%, answer_hit 60,5%)

A3–A6 chạy `retrieval_only` (không gọi LLM) nên chỉ đọc cột R@1/MRR; answer_hit của chúng không so được.

| Ablation | R@1 | answer_hit | num_acc | cit P/R | abst_acc | Đọc ra |
|---|---|---|---|---|---|---|
| A1 bỏ OCR | 87,2% | **66,3%** | 83,3% | 84/71% | 83,0% | OCR EasyOCR nhiễu làm hại câu trả lời (+5,8 điểm khi bỏ) → lý do thử VietOCR |
| A2 chỉ ảnh (bỏ metadata) | 87,2% | 32,6% | 33,3% | 60/44% | 73,2% | Metadata là nguồn chính |
| A2 chỉ metadata | 87,2% | 59,3% | 83,3% | 83/71% | 83,9% | Gần B5 |
| A3 CLIP-only / text-only / hybrid | 23,3 / 88,4 / 87,2% | – | – | – | – | CLIP gần vô dụng với câu dài; trọng số chọn trên dev nên giữ hybrid |
| A4 top-N 10 / 20 / 50 | 87,2 / 87,2 / 87,2% | – | – | – | – | Không nhạy |
| A5 ret/ITM 1,0/0 · 0,7/0,3 · 0,5/0,5 · 0,3/0,7 | 86,0 / 84,9 / 69,8 / 65,1% | – | – | – | – | BLIP-ITM yếu, càng nhiều càng hại → w_itm = 0,1 là hợp lý |
| A6 không / có cross-encoder | 84,9 / 87,2% | – | – | – | – | Cross-encoder +2,3 điểm R@1 |
| A7 top-K 1 / 3 / 5 | – | 59,3 / 60,5 / 60,5% | 73,8 / 78,6 / 76,2% | – | – | K=3 đủ; K=5 chậm hơn 25% (p50 2,8 s) |
| A8 prompt thường | 87,2% | 62,8% | 78,6% | 77/73% | 84,8% | Prompt nghiêm ngặt không giúp answer_hit (chênh 2 câu) |
| A9 bỏ hậu kiểm | 87,2% | 60,5% | 78,6% | 100/**3,5%** | 85,7% | LLM 1,5B gần như không tự trích dẫn; hậu kiểm gắn trích dẫn sau là cần thiết |
| A10 ngưỡng 0 → 0,9 | – | 64,0% → 16,3% | – | – | 89,3% → 42,0% | Ngưỡng cross-encoder càng cao càng hại (`results/a10_threshold.csv`) → thử ngưỡng 0 trên dev |
| A11 FLAN-T5 base / large | 87,2% | 7,0 / 1,2% | – | – | – | FLAN-T5 không theo được prompt dài nhiều nguồn |
| A11 Qwen2.5-3B | – | – | – | – | – | **Lỗi lần 1** (e5 trên CPU nhưng input gửi lên cuda) — đã sửa `encode_e5`, chạy lại trên dev |
| A12 không dịch | 88,4% | 62,8% | 81,0% | 78/77% | 87,5% | Bỏ dịch hơi tốt hơn → thử trên dev |
| A14 bỏ key facts | 87,2% | 52,3% | 61,9% | 72/70% | 83,9% | **Key facts +8,2 điểm answer_hit, +16,7 điểm num_acc** |

## 3. Kết quả OCR (ViFoodLabel, split test, 55 ảnh, 16.155 từ)

| Bộ | CER cả trang | Từ tìm được | CER chỉ nhận dạng | Từ đọc đúng | Đọc đúng nếu bỏ dấu |
|---|---|---|---|---|---|
| EasyOCR | 32,2% | 66,0% | 16,8% | 58,3% | 69,1% |
| EasyOCR + VietOCR | **28,3%** | **83,2%** | **8,1%** | **78,9%** | 84,4% |
| PaddleOCR (PP-OCRv6) | 39,7% | 44,8% | 16,9% | 46,4% | 76,7% |
| Qwen3-VL-2B (VLM, chép toàn trang) | 47,3% (36,9% nếu bỏ 3 ảnh sinh lặp) | **87,4%** | — | — | 91,4% |

Trích đúng giá trị dinh dưỡng (284 trường KIE của split test, OCR + dò dòng theo tên chất; `results/vlm_extract.csv`): EasyOCR 40,5% · +O1 41,9% · EasyOCR+VietOCR 50,0% · **Qwen3-VL 70,4%**. Qwen3-VL CER cao vì (1) 3/55 ảnh sinh lặp (văn bản dài 1,5–3,3 lần GT, CER tới 277%), (2) thứ tự đọc bảng khác GT; nhưng đọc đúng nhiều từ và số nhất. 48 s/ảnh (chép toàn trang, tối đa 2048 token). → CER một mình không phản ánh giá trị cho QA; báo cáo cả hai chỉ số.

Nhận xét: VietOCR giảm một nửa lỗi nhận dạng; PaddleOCR đọc chữ cái tốt nhưng mất gần hết dấu tiếng Việt
(46% → 77% khi bỏ dấu). CER cả trang còn cao vì tính cả lỗi thứ tự đọc (gom dòng theo tọa độ).

## 4. Đang thử / sẽ thử (trên bộ dev, chọn cái thắng cho lần chạy chính thức)

Chuỗi dev v3 (`scripts/after_ablation.sh` rồi `scripts/after_dev.sh`, log `results/log_after.txt`, bảng
`results/dev_runs/table.csv`). Mốc so sánh = `dev_B5_v3` (code mới, OCR EasyOCR). Lần v2 bị dừng giữa chừng vì
code đổi khi đang chạy (các lần sau sẽ nạp code khác lần đầu → không so được), log cũ ở `results/log_after_v2_aborted.txt`.
Thêm vào danh sách thử: ngưỡng từ chối 0 (`dev_B5_v3_thr0`, theo A10), bỏ dịch (`dev_B5_v3_notr`, theo A12),
tắt `lang_guard` (`dev_B5_v3_nolang`).

- [ ] Khớp tên trong rerank — hiệu quả đầu cuối (đã thắng ở mức retrieval)
- [ ] Key facts chỉ cho SP top-1 (giảm lấy số của SP cùng hãng khác vị, vd C2 Freeze 5,49 g thay vì 5,4 g)
- [ ] Từ chối khi điểm khớp tên của top-1 thấp (12 câu "hãng thật, vị bịa" trong bộ dev)
- [ ] Qwen2.5-3B thay 1,5B (A11 trên bộ đánh giá; cần ~6 GB VRAM)
- [ ] OCR lại ảnh tự chụp (511 ảnh) bằng EasyOCR + VietOCR (`src/offline/run_ocr_vietocr.py`), tạo lại text
      index → bằng chứng tiếng Việt tốt hơn. Thử 2 ảnh Monster Energy Ultra: EasyOCR "NĂNG LU@NG / Jkoal /
      CARBONYDRAT / 0p0" → VietOCR "NĂNG LƯỢNG 3 kcal / CARBOHYDRAT 0,9 / NATRI 80 ng" (gom theo dòng, đúng dấu).
      Tốc độ 27–39 s/ảnh khi GPU bị chia sẻ, dự kiến ~10 s/ảnh khi rảnh (~85 phút).

### Nhóm câu "không có metadata" (đo giá trị thật của OCR / ảnh)

Bộ chính thiên về metadata: mọi SP đều có dữ liệu cấu trúc sạch và đáp án mẫu sinh từ chính nó → bộ chính chỉ đo kịch
bản "SP đã có trong cơ sở dữ liệu"; ở đó OCR nhiễu gây hại (A1). Nhóm mới: 35 câu (`eval/questions_nometa_draft.jsonl`,
`src/eval/make_nometa_questions.py`), không trùng SP với bộ chính/dev; khi trả lời, pipeline ẩn mọi trường cấu trúc
của SP được hỏi (`Config.blind_pids`) — chỉ còn tên, hãng, ảnh (OCR/caption/VQA). Giới hạn: retrieval vẫn dùng index
sẵn có (giả định SP đã được nhận diện). Đáp án KHÔNG lọc theo OCR (để không thiên vị bộ OCR hiện tại) → cần duyệt tay
trên ảnh (`eval/questions_nometa_review.xlsx`). Chạy so: VietOCR / EasyOCR (`LABELWISE_VARIANT=easyocr`) / không OCR
→ `results/nometa_runs/`. Lưu ý: VietOCR hiện mới chạy lại cho ảnh tự chụp, nên chênh lệch chỉ nằm ở 12 câu nguồn self.

### Hướng cải thiện OCR (tìm hiểu 01/12)

| # | Cách | Chi phí | Kỳ vọng / ghi chú |
|---|---|---|---|
| O1 | Hậu xử lý theo từ điển miền: so khớp mờ với từ vựng nhãn (tên chất dinh dưỡng, đơn vị, từ thành phần lấy từ GT train ViFoodLabel + metadata), sửa số (O→0, l→1, "ng"→"mg" sau số) | CPU, ~1 giờ | Sửa đúng các dòng QA cần ("NĂNG LU@NG"→"NĂNG LƯỢNG"); đo bằng CER split test |
| O2 | VLM đọc có mục tiêu, offline: ảnh dinh dưỡng/thành phần → JSON (bảng dinh dưỡng, danh sách thành phần). Ứng viên: Qwen3-VL-2B (đang đo CER), PaddleOCR-VL 0.9B, bản tinh chỉnh tiếng Việt SenOCR-Vi (~1B, tự công bố) | GPU ~1–2 giờ cho ảnh nutrition/ingredients | Gần cách Gemini làm; không ảnh hưởng latency online vì chạy offline |
| O3 | Tinh chỉnh VietOCR trên ảnh cắt dòng của split train ViFoodLabel (có hộp + chữ GT) | GPU ~1–2 giờ | Thích nghi miền nhãn thực phẩm; đo CER nhận dạng trên split test |
| O4 | Tiền xử lý + chỉnh tham số dò chữ (CLAHE, phóng ảnh nhỏ, `text_threshold`/`low_text`/`mag_ratio` của EasyOCR) chọn trên split train | GPU ~1 giờ | Tăng tỉ lệ tìm được dòng chữ (hiện 83% với VietOCR) |
| O5 | Gộp nhiều bộ theo độ tin cậy từng dòng (EasyOCR / VietOCR / VLM) | thấp | Làm sau khi có O2 |

#### O2 — VLM đọc nhãn ra JSON: phạm vi và chi phí

Qwen3-VL-2B ~30–35 s/ảnh trên RTX 5060 8 GB. Thứ tự chạy (`scripts/after_vlm.sh`, log `results/log_vlm.txt`):
55 ảnh split test (đo trích trường) → 478 ảnh của SP có trong các bộ câu hỏi (`qa`, ~4 giờ; đủ cho mọi số liệu
đánh giá vì VLM xử lý từng ảnh độc lập và không đổi index retrieval) → 1.980 ảnh còn lại của kho (`kb`, qua đêm
~16–17 giờ, ưu tiên nguồn tiếng Việt và ảnh dinh dưỡng/thành phần; chỉ để app demo có VLM cho mọi SP).
Sơ bộ 10 ảnh test (chép toàn trang, chưa phải JSON): Qwen3-VL CER 22,3% / từ đọc đúng 91,0% / trích đúng giá trị
dinh dưỡng 68,3%, so với EasyOCR+VietOCR 32,3% / 77,8% / 53,7%.

#### Kết quả O1 — hậu xử lý theo từ điển miền (`src/offline/ocr_postfix.py`, `results/ocr_postfix.csv`)

Từ điển + cặp ngữ cảnh lấy từ chữ GT **split train** ViFoodLabel (3.504 từ, ~12.000 cặp). Chọn biến thể trên split
**dev** (EasyOCR), báo cáo trên split **test** (chưa dùng khi chỉnh). Các bước: (1) sửa số O→0, I/l→1 sát chữ số;
"Omg"→"0mg"; "ng"→"mg" sau số; (2) "5 9"→"5 g"; (3) từ không có trong từ điển → khôi phục dấu theo dạng bỏ dấu
(từ ≥ 3 ký tự) hoặc sửa 1 ký tự (từ ≥ 5 ký tự, ứng viên áp đảo); (4) chọn biến thể dấu theo từ bên cạnh
("DINH DƯƠNG"→"DƯỠNG", "thành phân"→"phần"), chỉ đổi khi ngữ cảnh ủng hộ ≥ 3 lần.

| Split test (55 ảnh) | CER | Từ tìm được (R) | Độ chính xác từ (P) |
|---|---|---|---|
| EasyOCR | 32,2% | 66,0% | 68,0% |
| EasyOCR + hậu xử lý | 30,5% | **76,3%** (+10,3) | 78,7% |
| EasyOCR + VietOCR | 28,3% | 83,2% | 81,5% |
| EasyOCR + VietOCR + hậu xử lý | **27,6%** | **87,4%** (+4,2) | **85,6%** |

Trên dev: EasyOCR 70,0% → 79,1%. Các bước đều có ích; lớn nhất là khôi phục dấu (+4,8) và chọn dấu theo ngữ cảnh
(+3,3, sau khi sửa lỗi không hạ chữ thường cho nhãn IN HOA). CER giảm ít hơn vì phần lớn CER cả trang là lỗi thứ tự
đọc / chữ bị sót, hậu xử lý không sửa được. Đặt từ tối thiểu 3 ký tự: điểm như 2 ký tự nhưng tránh lỗi nghĩa
("CÓ GA" → "CÓ GÀ"). Lỗi còn lại đã thấy: "NHÂN SAM" → "SẪM" (từ "sâm" không có trong từ điển train).
Bật trong pipeline bằng `LABELWISE_OCRFIX=1` (sửa toàn kho lúc nạp, ~15 s, 2.564/3.539 ảnh có thay đổi).
*Lưu ý báo cáo:* từ điển lấy từ GT train ViFoodLabel; ảnh train cũng nằm trong kho nên câu hỏi về SP thuộc split train
được lợi một phần (từ điển chỉ chứa từ, không chứa số) — kết quả CER chính thức chỉ lấy trên split test.

## Lọc và xử lý câu hỏi thực tế (guard, 01/12)

Vấn đề: câu hỏi đánh giá sinh theo mẫu nên "sạch"; người dùng thật hỏi lạc đề, viết không dấu / viết tắt, chào hỏi,
không nêu tên SP, nhiều ý, xin lời khuyên sức khỏe, chèn lệnh. Trước đây mọi lần từ chối là một câu chung
"Không đủ thông tin trên nhãn…", và câu không dấu bị trả lời tiếng Anh.

Thiết kế (`src/pipeline/guard.py`, bật `Config.guard`; luật minh bạch, không thêm mô hình):
- Chuẩn hóa: emoji, ký tự lặp ("???", "nhiềuuuu"), viết tắt chat ("ko", "bn", "sp", "dc"…); nhận tiếng Việt không dấu.
- Định tuyến trước retrieval: `invalid`, `injection`, `chitchat`, `price_buy`, `health_advice` → từ chối ngay (không nạp
  mô hình); `health_fact` (sức khỏe + hỏi số liệu) → trả lời số liệu + lưu ý y tế; `multi` → tách câu con (nhiều câu
  hỏi, hoặc "bao nhiêu đường **và** chất béo"), câu sau thiếu tên SP dùng SP của câu trước.
- Sau retrieval (tên khớp kém): `off_topic` (không có từ vựng nhãn) / `missing_product` (không có từ nào có thể là tên
  SP → hỏi lại) / `not_in_kb` (có tên nhưng kho không có → nêu SP gần nhất). Mâu thuẫn → câu giải thích riêng.
- Hội thoại: app giữ "sản phẩm đang nói tới"; câu nối tiếp ("Còn chất béo thì sao?") được gắn tên SP.

Đánh giá (`src/eval/make_noisy_questions.py`, `src/eval/noisy_report.py`): 2 phần rời nhau, mỗi phần 88 câu —
**dev** (dựng từ bộ dev, dùng để chỉnh luật) và **test** (dựng từ bộ đã duyệt, chỉ báo cáo). Gồm 36 câu có đáp án
bị làm "bẩn" (không dấu, chat "ad ơi… vậy ạ???", viết tắt, chữ thường + emoji; EN: chữ thường, "hey quick question",
rút gọn), 6 sức khỏe + số liệu, 6 nhiều ý, 6 hỏi nối tiếp (có ngữ cảnh), và câu viết tay: 6 thiếu tên SP, 8 lạc đề,
5 chào hỏi, 6 chèn lệnh, 5 giá/nơi mua, 6 lời khuyên sức khỏe, 4 SP ngoài kho. Chỉ số: định tuyến đúng, hành vi đúng,
answer_hit, từ chối nhầm, từ chối đúng.
- Định tuyến trước retrieval trên dev: 100% (sau 2 sửa: tách nhiều ý khi tên SP chứa từ khóa chất; mẫu câu sức khỏe).
- **Phần test không được dùng để chỉnh.** Khi kiểm tra đã thấy 4 lỗi từ vựng ở test ("những gì", "pregnancy",
  "weight loss"…) — giữ nguyên, báo cáo như lỗi thật của hệ thống.
- Lịch: dev chạy trong `scripts/hook_noisy.sh` (chen giữa hai bước VLM); test chạy trong `scripts/official.sh`.
  Kiểm tra guard không làm hại câu sạch: `dev_B5_v4_guard` so với `dev_B5_v4`.

## Cấu hình cuối (người dùng duyệt 01/12 ~13:10)

`scripts/apply_final_config.py` (áp tự động trong `scripts/evening.sh` sau khi các lần đo VLM xong):
ngưỡng từ chối 0 cho mọi cấu hình · `name_cands=5` cho B3, B4, B5 · `fact_answer`, `name_rescue`, `guard` cho B5 ·
Oracle: `fact_answer`, `guard` · B0–B2 giữ nguyên. VLM (`LABELWISE_VLM` trong `configs/final.env`) bật nếu trên DEV
`dev_B5_v4_vlm` hơn `dev_B5_v4` ≥ 1 câu và từ chối đúng không giảm quá 1 câu (không dùng nhóm không-metadata để quyết).
Ablation mới trên bộ chính thức: A16 (không fact_answer), A17 (không ứng viên theo tên), A18 (không name_rescue),
A19 (không guard). Chuỗi tối: đợi VLM → quyết định VLM → áp cấu hình → pytest (lỗi thì dừng) → `official.sh` →
`overnight_kb.sh`. Log: `results/log_evening.txt`, `results/log_official.txt`, `results/log_kb.txt`.

## Lịch chạy 01–02/12 (một GPU 8 GB: mọi việc GPU nối tiếp, không chạy song song)

| Khi nào | GPU | Việc không cần GPU (Claude) | Người làm |
|---|---|---|---|
| 01/12 → ~10:20 | CER Qwen3-VL (bước 3 `after_ablation.sh`) | | Duyệt `questions_review.xlsx` + `questions_nometa_review.xlsx`, rồi `import` |
| ~10:20 → 11:30 | `after_dev.sh`: dev v4 + 7 biến thể + 6 lần nhóm không-metadata | | (tiếp tục duyệt) |
| ~11:30 → 12:00 | VLM 55 ảnh test + đo trích trường | Phân tích dev v4, chọn ngưỡng/biến thể | |
| ~12:00 → 15:30 | VLM 478 ảnh `qa` | Cập nhật `report.py` (bảng nhóm không-metadata, OCR O1/O2, hình); viết sẵn phần ghi chú | |
| ~15:30 → 16:00 | dev + nhóm không-metadata có VLM | Chốt cấu hình → mặc định trong `rag.py` + `configs/final.env` | |
| ~16:00 → 19:00 | `scripts/official.sh` (bảng chính, ablation, nhóm không-metadata, report) — **cần đã duyệt câu hỏi** | | |
| ~19:00 | | Đọc kết quả chính thức, cập nhật ghi chú, lệnh commit | Commit |
| 19:00 → 02/12 ~11:00 | `scripts/overnight_kb.sh` (VLM toàn kho, chỉ cho app) | | |
| 02/12 sáng | | Phân tích lỗi, chuẩn bị `error_cases.csv` | Chấm tay groundedness ~50 câu, phân loại ≥ 30 ca lỗi |
| 02/12 ~11:00 | Thử app trên GPU với cấu hình cuối + VLM toàn kho | | Thử app, quay video demo, commit |

Nếu duyệt câu hỏi chưa xong lúc 16:00: GPU chạy trước `overnight_kb.sh`, khi duyệt xong thì dừng nó (lưu mỗi 10 ảnh,
không mất gì), chạy `official.sh`, rồi chạy lại `overnight_kb.sh` (tự tiếp tục).

## 5. Việc còn mở / người cần làm

- **Duyệt bộ câu hỏi** (`eval/questions_review.xlsx`, lọc `auto_check = xem`, 33 câu) → `python -m src.eval.review_questions import`.
- Sau khi duyệt: chạy lại bảng chính + ablation trên bộ chính thức (~2 giờ).
- **Chấm tay groundedness ~50 câu** (thang 0/1/2, đề cương mục 4) trên `results/runs/B5.jsonl`.
- **Phân loại lỗi thủ công ≥ 30 ca** (`results/error_cases.csv`, cột `manual_category`): OCR đọc sai số, nhầm SP
  cùng hãng khác vị, nhầm đơn vị (100 g / khẩu phần), bỏ sót chất dị ứng, LLM bịa số, từ chối nhầm, không từ chối.
- Thử app với người dùng thật, quay video demo dự phòng.
- A1 đầy đủ (OCR toàn kho bằng PaddleOCR/VietOCR) nếu còn thời gian: ~7 giờ GPU.

## Chấm tay và sửa bộ chấm (02/12)

- **Chấm tay xong** (`results/manual_summary.md`). Groundedness 50 câu B5 vòng 1: **1,46/2** (62% đạt 2 điểm, 16%
  bị 0). Thấp nhất là câu bao bì (0,62), sau đó là thông tin chung (1,11). Các kiểu thiếu căn cứ: câu đúng nhưng
  trích ảnh mặt trước trong khi thông tin nằm ở mặt sau; dùng thông tin từ metadata không có trên ảnh; trích dẫn
  thừa ảnh của SP khác.
- **Phân loại 48 ca lỗi:** từ chối nhầm 13 (10 ca do bộ dò mâu thuẫn báo nhầm: OCR lẫn dòng, chữ "đường" trong
  dòng thành phần, khoảng "58–70"), LLM bịa/diễn giải 9, không từ chối khi cần 7, nhầm SP cùng hãng 6 (4 ca SP
  ngoài kho có tên chứa tên SP trong kho), khác 6 (5 ca là lỗi dữ liệu metadata gốc, 1 ca bộ tách câu cắt tại "?!"
  trong tên SP), đáp án mẫu/chấm sai 4, OCR 2, bỏ sót dị ứng 1. Các lỗi của hệ thống này được phát hiện trên bộ
  chính thức nên **không sửa**; chỉ đưa vào phần hạn chế.
- **Sửa bộ chấm** theo 4 ca chấm sai mà người chấm phát hiện (F006 "bottles", E080/E086 "Orion Vinà/Viná",
  Q067 "chai" cho câu tiếng Anh). Đây là sửa cách đo, áp dụng cho MỌI cấu hình và MỌI lần chạy, không phải chỉnh hệ
  thống:
  (1) câu bao bì: đúng khi câu trả lời nêu đúng một loại bao bì trùng loại của đáp án (chai = bottle, nhận số
  nhiều); câu trả lời nêu từ 2 loại trở lên vẫn tính sai;
  (2) đáp án dài từ 3 từ trở lên, không có số: so khớp bỏ dấu (LLM hay sai dấu tên công ty).
  Đã so từng câu bị đổi kết quả trên 131 lần chạy: chỉ các câu kể trên, G005, Q069 ("gói/túi"), MX039 ("Viná")
  thành đúng; M028 thành đúng ("Có chứa sửa, lecithin đầu nành": sai dấu khi đọc nhãn, nội dung đúng); A8 F006 thành
  sai (nhắc cả chai và lon, trước đây được tính đúng oan).
- **Số liệu sau khi sửa:** B5 vòng 1 bộ chính 81,4 → **83,4%**; B4 78,9 → 79,9%; Oracle 89,4 → 90,5%. B5 vòng 2
  84,9 → **86,4%** (Δ so với vòng 1 +3,0 điểm, CI95 [+1,0; +5,5]). eval2 không đổi (83,3 → 90,0%). Nhóm
  không-metadata B5 vòng 1 43,5 → 44,9%, vòng 2 giữ 73,9%. Kết luận so sánh giữa các cấu hình không đổi.
  `results/error_cases.csv` còn 44 ca; bảng chấm tay vẫn giữ đủ 48 ca, trong đó có 4 ca "chấm sai".
- Bảng quét ngưỡng A10 trước đây dùng cột `hit` lưu lúc chạy; nay `run_ablation --sweep` chấm lại bằng bộ chấm hiện
  tại (ngưỡng 0: 83,4%, khớp với B5).

## Đối chiếu yêu cầu và so OCR trên dev (02/12)

- Đối chiếu đầy đủ với đề bài, tiêu chí chấm và đề cương: `docs/doi_chieu_yeu_cau.md`. Bổ sung các metric đề cương
  đã hứa mà chưa có: WER (EasyOCR 0,496 · EasyOCR+VietOCR 0,376 · PaddleOCR 0,646), R@10, latency p50/p95 từng bước,
  kích thước index (CLIP 6,9 MB, text 10,4 MB), RAM/VRAM đỉnh (6,13 / 5,31 GB, `src.eval.measure_memory`), A3 tách
  vi/en, A13 theo chất lượng ảnh. Tạo `eval/groundedness_rubric.md`, `configs/experiments/*.yaml`; cập nhật README.
- So OCR trên dev bằng cấu hình cuối (`scripts/ocr_dev.sh`): hiện hành (VietOCR ảnh tự chụp) 96,0% / 62,9%;
  EasyOCR 93,3% / 61,3%; thêm VietOCR cho OFF-VN 94,7% / 64,5% (dev / dev không-metadata). Giữ kho hiện hành; không
  áp dụng VietOCR cho OFF-VN (chênh ±1 câu, các câu đổi không thuộc OFF-VN).
- Latency từng bước: BLIP-ITM rerank 688 ms (p50) là bước chậm nhất sau LLM (1.538 ms) dù trọng số chỉ 0,1; hướng
  tối ưu: bỏ BLIP-ITM hoặc chỉ chấm top-3.

## Sửa lỗi phát hiện khi chạy thử app (11/12)

Chạy thử app với ~20 câu, phát hiện và sửa (mọi thay đổi hành vi nằm sau cờ `app_fixes`, chỉ app bật; đánh giá
không đổi — B5 trên dev không bật cờ trùng từng câu với `dev_r2_base`):
- Chọn SP: top-1 khớp tên chưa đủ mà SP khác trong top-3 khớp đủ tên -> chọn SP đó ("kẹo dẻo Boom vị nho" ra VFL-0409
  tên OCR gộp nhiều vị thay vì VFL-0001).
- Câu chỉ nêu hãng/dòng SP khớp nhiều SP ("Bánh Oreo…", "Sữa Vinamilk…") -> hỏi lại SP nào (intent `ambiguous`), trừ
  khi đúng một SP có đủ tên trong câu (dev D009 "Coca-Cola Zero (Coca Cola)").
- Ngôn ngữ: nhận câu tiếng Anh dù có tên riêng tiếng Việt viết hoa; sinh lại bằng prompt tiếng Việt; câu không dấu vẫn
  ra tiếng Anh -> câu dựng từ key fact hoặc nhờ LLM dịch. Chuẩn hóa "[1855]" -> "[IMG-1855]".
- Câu hỏi nhà sản xuất: câu dựng từ metadata, chỉ tên công ty (bỏ địa chỉ, `short_maker`); nếu nhãn có địa chỉ thì
  thêm "địa chỉ xem trên ảnh nhãn [IMG-…]". Lý do: 94/331 SP có địa chỉ (đều ViFoodLabel, OCR), trung vị 120 ký
  tự, 29 SP > 200 ký tự, 25 SP ghi nhiều nhà sản xuất, chữ thường bị OCR đảo thứ tự.
- Bản dịch làm mất tên SP -> nối tên gốc (bỏ dấu) vào câu tiếng Anh cho CLIP/ITM.
- Không cờ (đã kiểm tra 0/1391 câu đánh giá đổi định tuyến): câu một từ không dấu ("a") coi là tiếng Việt; app: lý do
  từ chối theo loại câu, không hiện khung từ chối cho câu chào và câu hỏi lại; khởi động chạy thử một câu (câu đầu
  của người dùng không còn chờ ~20 s).
- Kiểm tra trên dev (cùng code, có/không cờ), bản cuối: dev 99 câu answer_hit 96,0 -> 94,7%, R@1 94,7 -> 98,7%;
  câu hỏi thực tế (noisy dev, 88 câu) answer_hit 93,8 -> 95,8%, R@1 93,8 -> 100%. Dev: D009 thành đúng; D063, D066
  (hỏi nhà sản xuất) thành sai theo bộ chấm vì đáp án chuẩn gồm cả địa chỉ, câu trả lời nay chỉ nêu tên công ty (theo
  yêu cầu người dùng) — tên công ty vẫn đúng như nhãn. Không câu nào khác đổi kết quả. Bọc cả câu trong ngoặc vuông
  ("[Có 0.02 gram…]", noisy ND024) làm bộ lọc thẻ rác xóa hết câu -> bỏ ngoặc (sửa sau lần chạy này, thử lại trên app).
- LLM phụ Gemini (`src/pipeline/gemini.py`, chọn trong app): REST API, khóa trong `.env`; tự giới hạn request/phút,
  cache theo prompt, chờ theo retryDelay khi 429, hết hạn mức -> ngừng gọi một thời gian và dùng Qwen. Không dùng
  trong đánh giá; mọi số liệu báo cáo đo trên Qwen2.5-1.5B.
- Câu trộn Anh–Việt ("The protein content in Sữa bò … là 3,5g", noisy ND021; dev D047, D055, D104; noisy ND030,
  ND037): `_has_english` (mở đầu bằng từ tiếng Anh hoặc ≥ 2 từ chức năng tiếng Anh) thay `_looks_english` ở cổng
  sinh lại; dịch bằng prompt có ví dụ mẫu (`TRANSLATE_VI`). Lần chạy cuối (dev / noisy dev, có cờ): answer_hit 94,7% /
  97,9% (không cờ 96,0% / 93,8%), không còn câu tiếng Việt nào được trả lời bằng tiếng Anh hay trộn lẫn. Dev so với
  không cờ: đúng thêm D009, D062; sai thêm D063 (đáp án chuẩn gồm địa chỉ), D019 (thiếu "(7%)"), D059 (diễn đạt khác,
  nội dung đúng).
- Phần trăm in trên nhãn (`keep_percent`): câu dinh dưỡng nêu đúng số mà bỏ "(7%)" như nhãn in -> chèn ngay sau con
  số (dev D019: "3,5g" -> "3,5g (7%)"). Thử trên app, chưa chạy lại bộ dev.
