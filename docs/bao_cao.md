# LabelWise: Trợ lý đọc nhãn thực phẩm có dẫn chứng bằng Multimodal RAG

Bài tập lớn Chuyên đề CNTT, Project 3 (Multimodal RAG có dẫn chứng)

Sinh viên: Trịnh Mạnh Quang. Mã sinh viên: 221230965. Lớp: N04. Giảng viên hướng dẫn: TS. Bùi Ngọc Dũng. Ngày nộp: 06/12/2026.

## Lời nói đầu

Báo cáo trình bày quá trình xây dựng LabelWise, trợ lý trả lời câu hỏi về nhãn thực phẩm đóng gói có dẫn chứng
bằng ảnh nhãn, thực hiện trong học phần Chuyên đề Công nghệ thông tin (Project 3: Multimodal RAG có dẫn chứng). Đề
tài xuất phát từ một nhu cầu thực tế: người bị dị ứng hoặc đang kiểm soát lượng đường, muối cần tra cứu nhãn nhanh,
nhưng không thể chấp nhận một câu trả lời bịa.

Đề tài được thực hiện dưới sự hướng dẫn của TS. Bùi Ngọc Dũng; xin chân thành cảm ơn thầy đã hướng dẫn và góp ý
trong suốt quá trình thực hiện học phần.

Báo cáo tập trung vào thiết kế hệ thống, các phép so sánh có đối chứng và những hạn chế rút ra từ số liệu thực
nghiệm. Mọi số liệu được đo trên laptop RTX 5060 8 GB; mã nguồn, bộ câu hỏi và kết quả từng lần chạy được nộp kèm báo
cáo, lệnh tái tạo ghi trong `README.md`. Do thời gian và kiến thức còn hạn chế, báo cáo khó tránh khỏi thiếu sót,
rất mong nhận được góp ý của thầy.

## Danh mục từ viết tắt

| Viết tắt      | Ý nghĩa                                                                          |
| ------------- | -------------------------------------------------------------------------------- |
| RAG           | Retrieval-Augmented Generation: sinh câu trả lời dựa trên tài liệu tìm được      |
| LLM           | Large Language Model: mô hình ngôn ngữ lớn                                       |
| VLM           | Vision-Language Model: mô hình thị giác–ngôn ngữ, nhận ảnh và làm theo chỉ dẫn   |
| OCR           | Optical Character Recognition: nhận dạng chữ trong ảnh                           |
| VQA           | Visual Question Answering: hỏi đáp trên ảnh                                      |
| CLIP          | Contrastive Language–Image Pre-training: đưa ảnh và văn bản vào cùng không gian vector |
| BLIP-ITM      | Đầu Image–Text Matching của BLIP: chấm mức khớp giữa câu hỏi và ảnh              |
| FAISS         | Facebook AI Similarity Search: thư viện tìm kiếm vector                          |
| OFF           | Open Food Facts: cơ sở dữ liệu sản phẩm thực phẩm mở                             |
| R@K, MRR      | Recall@K: tỷ lệ câu có sản phẩm đúng trong K kết quả đầu; Mean Reciprocal Rank   |
| CER, WER      | Character / Word Error Rate: tỷ lệ lỗi ký tự / từ của OCR                        |
| CI95          | Khoảng tin cậy 95%                                                               |
| p50, p95      | Trung vị và phân vị 95 của độ trễ                                                |
| B0–B5, Oracle | Sáu hệ thống so sánh, từ LLM không dùng RAG tới hệ thống đầy đủ; Oracle là B5 được đưa thẳng sản phẩm đúng (cận trên) |
| A1–A19        | Các thí nghiệm ablation (bỏ hoặc thay một thành phần)                            |
| dev, eval     | Tập dùng để chọn cấu hình / tập chỉ dùng để báo cáo kết quả                      |

## Tóm tắt

Người mua hàng thường không đọc kỹ nhãn thực phẩm vì chữ nhỏ, nhiều thông tin và nhiều ngôn ngữ, trong khi người bị
dị ứng hoặc đang kiểm soát đường, muối cần câu trả lời vừa nhanh vừa kiểm chứng được. LabelWise trả lời câu hỏi tiếng
Việt và tiếng Anh về nhãn thực phẩm đóng gói chỉ dựa trên ảnh nhãn tìm được, gắn trích dẫn `[IMG-xxxx]` tới đúng ảnh
làm bằng chứng, và từ chối khi bằng chứng thiếu hoặc mâu thuẫn. Hệ thống tìm theo sản phẩm bằng tìm kiếm lai CLIP và
multilingual-e5, rerank bằng cross-encoder, BLIP-ITM và khớp tên, mở rộng bằng chứng sang ảnh thành phần và dinh dưỡng
cùng sản phẩm, kết hợp OCR, caption và VQA vào một bảng bằng chứng, rồi dùng Qwen2.5-1.5B-Instruct sinh câu trả lời
và hậu kiểm số liệu, trích dẫn. Kho tri thức gồm 3.539 ảnh của 1.451 sản phẩm từ bốn nguồn; bộ đánh giá chính có 232
câu hỏi được duyệt tay. Hệ thống cuối (vòng 2, có thêm mô hình thị giác-ngôn ngữ Qwen3-VL-2B đọc nhãn ở bước
offline) trả lời đúng 88,7% câu có đáp án (CI95 82,2–93,0%) trên hai bộ đánh giá mới gộp lại (151 câu, 133 câu có
đáp án): 90,0% trên bộ eval2 68 câu và 87,7% trên bộ eval3 83 câu. Cả hai bộ được duyệt tay trước khi chạy và không
dùng để chọn cấu hình; trên cùng hai bộ, phiên bản vòng 1 đạt 85,0% và Oracle (đưa thẳng sản phẩm đúng) đạt 94,0%. Ở vòng 1,
trên bộ chính, hệ thống đầy đủ (B5) trả lời đúng 83,4% câu có đáp án, so với 42,2% của retrieval-only và 17,1% của
LLM không dùng RAG; quyết định từ chối đúng 89,7%; trích dẫn đạt precision 0,84, recall 0,81; điểm groundedness chấm
tay là 1,46/2. Với sản phẩm không có dữ liệu cấu trúc, đọc nhãn bằng VLM nâng tỷ lệ trả lời đúng từ 44,9% lên 73,9%.

## 1. Tổng quan đề tài

### 1.1 Bối cảnh và bài toán

Nhãn thực phẩm chứa nhiều thông tin quan trọng (thành phần, chất gây dị ứng, giá trị dinh dưỡng, nhà sản xuất), nhưng
chữ nhỏ, in trên bao bì cong hoặc bóng, và hàng nhập khẩu có thể chỉ có nhãn tiếng nước ngoài. Một trợ lý hỏi đáp có
thể giúp người dùng tra cứu nhanh, nhưng ở bài toán này câu trả lời bịa gây hại thật: nói sai rằng một loại bánh
không chứa sữa có thể ảnh hưởng tới người dị ứng. Vì vậy hai yêu cầu trung tâm của đề tài là grounding (mọi khẳng
định phải có trong ảnh nhãn được trích dẫn) và từ chối khi không đủ bằng chứng.

Các câu hỏi mẫu hệ thống cần xử lý:

- "Có loại sữa nào không đường không? Mỗi 100 ml bao nhiêu calo?"
- "Bánh quy này có chứa đậu phộng không?"
- "Mì gói này có chứa bột ngọt không, hạn dùng ghi bao lâu?"
- "Sản phẩm này có tốt cho người tiểu đường không?" (hệ thống từ chối tư vấn và khuyên hỏi chuyên gia)
- Câu nối tiếp trong hội thoại: "Còn năng lượng thì sao?"

Phạm vi: thực phẩm đóng gói, câu hỏi tiếng Việt và tiếng Anh, chỉ trả lời thông tin in trên nhãn. Ngoài phạm vi: giá,
nơi bán, tồn kho, tư vấn y tế hoặc dinh dưỡng cá nhân.

### 1.2 Đóng góp

- Một pipeline Multimodal RAG đầy đủ chạy trên GPU 8 GB, tìm theo sản phẩm rồi mở rộng bằng chứng, vì CLIP không phân
  biệt được các bảng dinh dưỡng trông giống nhau.
- Cơ chế từ chối nhiều tầng: lọc câu hỏi thực tế (guard), kiểm tra độ phủ tên sản phẩm, dò mâu thuẫn giữa metadata và
  chữ đọc được trên nhãn, hậu kiểm số liệu và trích dẫn.
- Bộ dữ liệu 3.539 ảnh từ bốn nguồn (có 511 ảnh tự chụp bằng điện thoại) và các bộ câu hỏi duyệt tay: bộ chính 232 câu, hai
  bộ mới 68 và 83 câu, 69 câu che metadata, 88 câu hỏi thực tế.
- Đánh giá theo kiểu nghiên cứu: sáu hệ thống B0–B5 cộng cận trên Oracle, 19 ablation, khoảng tin cậy bootstrap, đo
  latency từng bước và bộ nhớ, phân tích lỗi tự động theo Oracle và chấm tay groundedness, phân loại lỗi.

## 2. Cơ sở lý thuyết

Chương này tóm tắt các kỹ thuật mà hệ thống sử dụng ở từng bước của pipeline.

### 2.1 Retrieval-Augmented Generation

Mô hình ngôn ngữ trả lời chỉ từ tham số của nó rất dễ bịa thông tin
(hallucination) [15]. RAG [1] tách việc trả lời thành hai bước: tìm tài liệu liên quan trong kho, rồi đưa tài liệu đó
vào ngữ cảnh để mô hình sinh câu trả lời, nhờ vậy câu trả lời kiểm chứng được bằng nguồn. Trong Multimodal RAG, kho là
ảnh: bước tìm kiếm phải so được câu hỏi văn bản với ảnh, và bước sinh cần phần thông tin đọc ra từ ảnh. Với hệ thống có
dẫn chứng, ngoài việc trả lời đúng còn phải đo trích dẫn có trỏ đúng nguồn không [14] và hệ thống có biết từ chối khi
không chắc chắn không (selective QA [20]).

### 2.2 Tìm kiếm và xếp hạng lại

CLIP [2] học một không gian vector chung cho ảnh và văn bản bằng học tương phản trên 400 triệu
cặp ảnh–chú thích, nên tìm được ảnh từ câu hỏi bằng độ tương đồng cosine. Tuy vậy CLIP nén cả ảnh vào một vector nên
yếu với ảnh gần như toàn chữ như nhãn dinh dưỡng. multilingual-e5 [4] là mô hình embedding văn bản đa ngôn ngữ, dùng để
tìm trên văn bản đại diện của ảnh (tên, metadata, chữ OCR). FAISS [3] lưu và tìm kiếm các vector này. Xếp hạng lại
(rerank) chấm lại một số ít ứng viên bằng mô hình nặng hơn: cross-encoder [6] đọc đồng thời câu hỏi và văn bản nên
chính xác hơn so sánh hai vector độc lập, còn BLIP-ITM [5] chấm mức khớp giữa câu hỏi và ảnh.

### 2.3 Trích bằng chứng từ ảnh

BLIP [5] sinh caption mô tả ảnh và trả lời câu hỏi ngắn trên ảnh (VQA). OCR đọc chữ trên nhãn
qua hai bước là tìm vùng chữ và nhận dạng chữ; EasyOCR [10] làm cả hai bước, VietOCR [11] chuyên nhận dạng tiếng Việt
có dấu. Mô hình thị giác–ngôn ngữ (VLM) như Qwen3-VL [8] nhận ảnh và làm theo yêu cầu bằng ngôn ngữ, nên có thể đọc
thẳng bảng dinh dưỡng ra JSON.

### 2.4 Sinh câu trả lời

Qwen2.5-1.5B-Instruct [7] là mô hình ngôn ngữ nhỏ đã được huấn luyện làm theo chỉ dẫn, viết được
tiếng Việt và đủ nhẹ để chạy cùng các mô hình khác trên GPU 8 GB. FLAN-T5 [16], mô hình dự kiến trong đề cương, được
giữ làm phép so (A11). opus-mt [9] dịch câu hỏi tiếng Việt sang tiếng Anh cho CLIP.

## 3. Thiết kế và xây dựng hệ thống

Chương này trình bày dữ liệu, kiến trúc, các mô hình, kỹ thuật quản lý mô hình và ứng dụng Gradio.

### 3.1 Kho tri thức

Bảng 1. Các nguồn dữ liệu của kho tri thức (cột Sản phẩm ở dòng Tổng đếm sản phẩm không trùng).

| Nguồn                    | Ảnh   | Sản phẩm | Vai trò                                                       | Giấy phép                      |
| ------------------------ | ----- | -------- | ------------------------------------------------------------- | ------------------------------ |
| Open Food Facts quốc tế  | 2.100 | 700      | nhãn tiếng Anh và nhiều ngôn ngữ, metadata có cấu trúc        | ODbL (dữ liệu), CC BY-SA (ảnh) |
| Open Food Facts Việt Nam | 378   | 126      | sản phẩm bán ở Việt Nam có số liệu dinh dưỡng                 | ODbL, CC BY-SA                 |
| ViFoodLabel              | 550   | 550      | nhãn tiếng Việt có gán 11 loại thực thể; đáp án chuẩn cho OCR | CC BY-NC 4.0                   |
| Tự chụp                  | 511   | 76       | sản phẩm Việt Nam, ảnh điện thoại thật                        | tự chụp                        |
| Tổng                     | 3.539 | 1.451    |                                                               |                                |

Tổng 1.451 là số sản phẩm khác nhau: Snack Swing vị bò bít tết có mặt ở cả OFF Việt Nam và bộ ảnh tự chụp nên chỉ
được tính một lần.

Theo loại ảnh có 946 ảnh mặt trước, 906 ảnh bảng dinh dưỡng, 894 ảnh thành phần, 687 ảnh nhãn ViFoodLabel và 100 ảnh
mã vạch. Chữ trên nhãn chủ yếu là tiếng Anh (1.940 ảnh) và tiếng Việt (1.204 ảnh), phần còn lại là tiếng Pháp, Tây
Ban Nha, Đức và các ngôn ngữ khác. Kho lớn hơn mức 1.250–1.800 ảnh dự kiến trong đề cương.

Cách thu thập:

- Đề tài lọc Open Food Facts [13] từ file Parquet trên Hugging Face bằng DuckDB thay vì gọi API (giới hạn 10 lượt/phút).
  Tiêu chí lọc: có đủ ba ảnh (mặt trước, thành phần, dinh dưỡng), có tên sản phẩm, có thành phần dạng văn bản, có ít
  nhất năng lượng và đường trên 100 g. Số liệu metadata chỉ được dùng làm đáp án khi khớp với chữ đọc được trên nhãn.
- ViFoodLabel [12] tải từ Mendeley Data, dùng cả ảnh và nhãn thực thể.
- Ảnh tự chụp: mỗi sản phẩm chụp ảnh mã vạch trước (làm "vách ngăn" để script tự nhóm ảnh), rồi mặt trước, thành
  phần, dinh dưỡng. Script kiểm tra độ nét (phương sai Laplacian), độ sáng, độ phân giải và độ tin cậy OCR để liệt kê
  ảnh cần chụp lại; tên, thành phần, dinh dưỡng được trích tự động rồi duyệt tay.

Mỗi ảnh có `img_id` (dùng cho trích dẫn), `product_id` (nhóm các ảnh cùng sản phẩm), `image_type`, tên, hãng, danh
mục, thành phần, chất gây dị ứng, dinh dưỡng, caption, chữ OCR và độ tin cậy, nhãn chất lượng (2.681 tốt, 757 trung
bình, 101 kém), ngôn ngữ, nguồn, đường dẫn gốc và giấy phép. Vì giấy phép khác nhau, repo chỉ phân phối script tải
và tái tạo, không phân phối lại ảnh; ViFoodLabel chỉ dùng phi thương mại và có ghi nguồn.

### 3.2 Bộ câu hỏi

Bảng 2. Các bộ câu hỏi.

| Bộ              | Số câu           | Dùng để                                                            |
| --------------- | ---------------- | ------------------------------------------------------------------ |
| Dev retrieval   | 200              | chọn trọng số tìm kiếm và rerank                                   |
| Dev             | 99 (+ dev2 22)   | chọn cấu hình; không trùng sản phẩm với bộ chính                   |
| Bộ chính        | 232              | kết quả chính (vòng 1)                                             |
| eval2           | 68               | phép so sạch cho vòng 2                                            |
| eval3           | 83               | bộ mới thứ hai, làm sau khi đã chốt cấu hình cuối                  |
| Không-metadata  | 69 (+ 62 dev)    | sản phẩm bị che dữ liệu cấu trúc, chỉ được đọc ảnh                 |
| Câu hỏi thực tế | 88 dev + 88 test | lạc đề, chèn lệnh, hỏi giá, sức khỏe, nhiều ý, không dấu, viết tắt |

Bộ chính gồm 199 câu có đáp án (dinh dưỡng 70, thành phần và dị ứng 50, thông tin chung 34, hình thức bên ngoài 14,
giả định sai 20, sản phẩm cùng hãng khác vị 11) và 33 câu nên từ chối (ngoài phạm vi 12, sản phẩm không có trong kho
14, metadata mâu thuẫn với nhãn 7). Câu có đáp án gồm 101 câu tiếng Việt và 98 câu tiếng Anh, có mặt cả bốn nguồn.
Mỗi câu có đáp án, các tên gọi khác của đáp án, danh sách ảnh bằng chứng và nhãn nên từ chối hay không, ví dụ:

```json
{
  "qid": "Q001",
  "question": "...",
  "lang": "vi",
  "type": "answerable_nutrition",
  "answer": "4.4 g",
  "evidence_ids": ["IMG-0413"],
  "should_abstain": false,
  "source": "OFF"
}
```

Câu hỏi được sinh nháp từ mẫu rồi duyệt tay toàn bộ trên file Excel có hiển thị ảnh bằng chứng. Bộ dev và bộ chính
không chung sản phẩm nào.

### 3.3 Kiến trúc tổng quan

Hệ thống tách hai luồng. Luồng offline tính sẵn mọi thứ nặng một lần: OCR, caption, embedding, index và phần đọc nhãn
bằng VLM. Luồng online, chạy cho mỗi câu hỏi, chỉ đọc index và cache rồi tìm kiếm, rerank, chạy VQA trên vài ảnh và
gọi LLM. Mọi câu trả lời đều qua bước hậu kiểm trước khi đến người dùng.

![Hình 1. Kiến trúc tổng quan của LabelWise: luồng offline và luồng online.](../results/figures/kien_truc.png)

### 3.4 Luồng offline

1. Tải và lọc dữ liệu từ bốn nguồn, chuẩn hóa ảnh, gán `img_id` cố định.
2. Kiểm tra chất lượng ảnh, gắn nhãn `quality`.
3. OCR ảnh có chữ. Ảnh tự chụp dùng EasyOCR để tìm vùng chữ và VietOCR để đọc (gom chữ theo dòng); các nguồn còn
   lại dùng EasyOCR. Lựa chọn này dựa trên so sánh ở Mục 4.4 và Mục 4.12.
4. Caption BLIP cho từng ảnh.
5. CLIP ViT-B/32 embedding ảnh, chuẩn hóa L2, FAISS.
6. multilingual-e5-base embedding cho văn bản đại diện mỗi ảnh (tên, hãng, danh mục, thành phần hoặc dinh dưỡng theo
   loại ảnh, caption, 1.200 ký tự OCR đầu), FAISS thứ hai.
7. Vòng 2: Qwen3-VL-2B đọc 90 ảnh nhãn của các sản phẩm thiếu dữ liệu cấu trúc ra JSON (bảng dinh dưỡng, thành phần,
   cảnh báo dị ứng), và đọc dạng bao bì (lon, chai, hộp, gói...) cho cả 946 ảnh mặt trước.

Kết quả được lưu trong `data/processed/metadata.parquet` và `cache/` (`clip.faiss`, `text.faiss`, OCR, caption, VLM).

### 3.5 Luồng online

1. Guard. Chuẩn hóa câu hỏi (mở rộng viết tắt như "ko", "bn", bỏ emoji, rút gọn ký tự lặp), nhận diện tiếng Việt
   không dấu, rồi định tuyến theo ý định: câu hỏi nhãn hợp lệ, chèn lệnh, xã giao, hỏi giá hoặc nơi mua, xin tư vấn
   sức khỏe, hỏi thông tin sức khỏe in trên nhãn (vẫn trả lời phần thông tin), câu nhiều ý (tách và trả lời từng ý),
   câu không hợp lệ. Câu không thuộc phạm vi được trả lời ngay bằng thông báo phù hợp, không gọi tới mô hình.
2. Phân loại câu hỏi (dinh dưỡng, thành phần và dị ứng, thông tin chung, hình thức, ngoài phạm vi) và dịch câu tiếng
   Việt sang tiếng Anh cho CLIP bằng opus-mt-vi-en; bản gốc giữ cho tìm kiếm văn bản.
3. Tìm kiếm lai. CLIP và e5 mỗi bên lấy Top-20 ảnh, điểm chuẩn hóa min-max rồi gộp theo `product_id` với trọng số
   0,2 và 0,8. Thêm năm ứng viên có tên khớp nhất với câu hỏi theo so khớp mờ.
4. Rerank 10–12 sản phẩm đầu: điểm cuối = 0,5 × điểm tìm kiếm + 0,1 × BLIP-ITM (câu hỏi, ảnh mặt trước) + 0,4 ×
   cross-encoder mmarco-mMiniLMv2 (câu hỏi, văn bản sản phẩm), cộng điểm khớp tên. Đề tài chọn các trọng số trên tập
   dev 200 câu.
5. Kiểm tra độ phủ tên: nếu tên sản phẩm top-1 khớp với câu hỏi dưới 0,6 thì hoặc chọn một sản phẩm trong top-3 có độ
   khớp từ 0,8 (`name_rescue`), hoặc từ chối vì có thể sản phẩm không có trong kho. Đây là cơ chế "từ chối khi score
   thấp" chính của hệ thống (Mục 4.8 giải thích vì sao ngưỡng xác suất cross-encoder để ở 0).
6. Mở rộng bằng chứng: lấy ảnh thành phần, dinh dưỡng và mặt trước của ba sản phẩm đầu theo `product_id`.
7. Bảng bằng chứng: mỗi dòng gồm ID ảnh, loại ảnh, score, caption, câu trả lời VQA (chỉ chạy BLIP-VQA cho câu hỏi về
   hình thức), đoạn OCR liên quan, metadata và nguồn. Bước "key facts" trích sẵn giá trị đúng chất được hỏi (ví dụ
   "đường: 4,4 g / 100 ml") để mô hình ngôn ngữ nhỏ không lấy nhầm dòng.
8. Dò mâu thuẫn: so số liệu metadata với số đọc được trên nhãn. Chỉ xét dòng có ghi "100 g" hoặc "100 ml", bỏ qua
   dòng danh sách thành phần, quy đổi kJ sang kcal; chênh lệch vượt ngưỡng thì đánh dấu mâu thuẫn và từ chối.
9. Sinh câu trả lời: context tối đa 3.500 ký tự, prompt yêu cầu chỉ dùng bằng chứng, bắt buộc trích dẫn và nói "không
   đủ thông tin" khi thiếu.
10. Hậu kiểm: ảnh được trích phải có trong bảng bằng chứng; mọi con số trong câu trả lời phải xuất hiện trong bằng
    chứng (trừ số có sẵn trong câu hỏi); nếu mô hình không ghi trích dẫn thì gắn ảnh chứa đúng con số hoặc từ của câu
    trả lời. Khi câu trả lời trái với key fact (ví dụ trả lời "không chứa gluten" trong khi key fact ghi có lúa mì),
    bước `fact_answer` thay bằng câu trả lời xác định từ key fact.

Ví dụ một lần trả lời thật của B5 (câu E008 trong bộ chính): "How much energy does Dried Fresh Mango (Lavifood)
contain per 100 g?". Tìm kiếm văn bản xếp ảnh dinh dưỡng IMG-0874 đứng đầu, khớp tên đạt 1,0, và sản phẩm đúng có
điểm cuối 1,50 so với 0,38 của sản phẩm thứ hai (nước xoài Vitasoy). Bảng bằng chứng gồm sáu ảnh của ba sản phẩm đầu;
Bảng 3 trích bốn dòng.

Bảng 3. Bảng bằng chứng của câu E008 (trích bốn trong sáu dòng).

| ID | Loại | Score | Caption | OCR (trích) | Metadata (trích) | Nguồn |
|---|---|---|---|---|---|---|
| IMG-0874 | nutrition | 1,50 | a label showing the nutritional information for a variety of foods | lượng (Energy): 349 kcal / Cacbonhydrat (Carbohydrate): 79,3 9 / Đường tổng (Total sugar): 69,4 g | Dried Fresh Mango; Lavifood; 110g; energy_kcal_100g=349 | OFF-VN |
| IMG-0872 | front | 1,50 | a bag of frozen frozen fruit on a table | | | OFF-VN |
| IMG-1837 | nutrition | 0,385 | the nutrition label for the nutrition label | Contains 13% Mango Juice / Nutrition Facts / Calorics | Mango juice drink; Vitasoy; 250 ml; energy_kcal_100g=48 | OFF-INTL |
| IMG-0814 | nutrition | 0,36 | a close up of a bottle of nutrition information | CONTAINS 100% JUICE / Nutrition Facts / Calories / 200 | 100% Mango Juice; Vinut; 500 mL; energy_kcal_100g=40 | OFF-VN |

Bước key facts trích sẵn dòng "[IMG-0874] Dried Fresh Mango (Lavifood): energy 349 kcal per 100 g/ml", bộ dò mâu
thuẫn không thấy chênh lệch (OCR đọc đúng 349 kcal), và Qwen2.5-1.5B trả lời:

> Dried Fresh Mango (Lavifood) contains 349 kcal per 100 grams.

Mô hình không tự ghi trích dẫn. Hậu kiểm thấy con số 349 có trong bằng chứng nên chấp nhận câu trả lời, rồi gắn
trích dẫn IMG-0874, là ảnh chứa đúng con số đó. Panel trace ghi thời
gian từng bước của lần chạy này: tìm CLIP 55 ms, tìm e5 15 ms, tìm theo tên 6 ms, BLIP-ITM 315 ms, cross-encoder 44 ms,
dựng bảng bằng chứng 32 ms, key facts 20 ms, LLM 1.780 ms, tổng 2,35 giây.

### 3.6 Các mô hình

Bảng 4. Các mô hình dùng trong hệ thống.

| Vai trò              | Mô hình                            | Chạy ở           |
| -------------------- | ---------------------------------- | ---------------- |
| Tìm ảnh–văn bản      | CLIP ViT-B/32 [2]                  | offline + online |
| Tìm văn bản          | multilingual-e5-base [4]           | offline + online |
| Rerank văn bản       | mmarco-mMiniLMv2-L12 [6]           | online           |
| Rerank ảnh           | BLIP-ITM base [5]                  | online           |
| Caption              | BLIP captioning base               | offline          |
| VQA                  | BLIP-VQA base                      | online           |
| OCR                  | EasyOCR [10], VietOCR [11]         | offline          |
| Đọc nhãn có cấu trúc | Qwen3-VL-2B-Instruct [8]           | offline (vòng 2) |
| Dịch                 | opus-mt-vi-en [9]                  | online           |
| Sinh câu trả lời     | Qwen2.5-1.5B-Instruct [7]          | online           |

Hai điểm khác đề cương. Thứ nhất, đề cương dự kiến FLAN-T5-large làm mô hình sinh, nhưng FLAN-T5 không viết được
tiếng Việt; ablation A11 cho thấy FLAN-T5-large chỉ đạt 31,7% so với 83,4% của Qwen2.5-1.5B. Thứ hai, VietOCR chỉ
được dùng cho ảnh tự chụp: OCR lại toàn kho mất khoảng 8–9 giờ GPU, và thử thêm cho ảnh OFF-VN không cải thiện kết
quả trên dev (Mục 4.12).

### 3.7 Kỹ thuật hệ thống

- Model registry. File `configs/models.yaml` khai báo tên, checkpoint, loại, dtype cho từng mô hình; lớp
  `ModelRegistry.get(name)` (`src/pipeline/registry.py`) là cửa duy nhất để lấy mô hình.
- Lazy loading. Mô hình chỉ nạp khi được gọi lần đầu; `unload()` giải phóng VRAM khi đổi cấu hình hoặc đổi LLM. Nhờ
  vậy toàn bộ pipeline chạy trong 8 GB VRAM.
- Device. Tự chọn cuda hoặc cpu, fp16 trên GPU (bf16 cho T5 vì tràn số ở fp16); nếu hết VRAM khi nạp thì tự chuyển
  sang CPU và ghi lại sự kiện. Các mô hình chỉ dùng offline (caption, OCR, VLM) không được nạp khi chạy app.
- Cache. Embedding, caption, OCR, kết quả VLM tính sẵn ở offline; kết quả VQA được cache theo khóa (ảnh, câu hỏi) với
  giới hạn 2.000 mục; bản dịch được cache theo câu.
- Xử lý lỗi. Câu hỏi rỗng hoặc dài quá 500 ký tự bị từ chối với lý do; thiếu index thì báo rõ lệnh tái tạo; mọi lỗi
  phát sinh trong pipeline được bắt và trả về câu từ chối có lý do thay vì làm sập app; mỗi bước ghi vào trace kèm
  thời gian. Đề cương có dự kiến timeout cho từng bước; thay vào đó, thời gian được giới hạn gián tiếp bằng độ dài câu
  hỏi tối đa và số token sinh tối đa.
- Cấu hình. Mỗi hệ thống B0–B5, Oracle là một bộ cờ của lớp `Config`; mọi tính năng mới được thêm dưới dạng cờ mặc
  định tắt và chỉ bật khi thắng trên dev. Các cấu hình được xuất ra `configs/experiments/*.yaml`.

### 3.8 Ứng dụng Gradio

Ứng dụng viết bằng Gradio [17], chạy bằng `python -m app.app` (http://127.0.0.1:7860). Màn hình gồm:

- Vùng hỏi đáp: hội thoại nhiều lượt bằng tiếng Việt hoặc tiếng Anh; mã ảnh được trích dẫn hiện thành nhãn màu
  ngay trong câu trả lời, dưới câu là cấu hình đã chạy, thời gian và số ảnh được trích; khi từ
  chối, lý do được ghi rõ (tên sản phẩm không khớp, mâu thuẫn, ngoài phạm vi, hậu kiểm thất bại); mỗi câu có nhãn ý
  định do guard định tuyến. Câu nối tiếp như "Còn năng lượng thì sao?" dùng đúng sản phẩm của câu trước; thẻ "Đang nói về" ở cột phải
  cho biết sản phẩm đang được giữ trong ngữ cảnh.
- Tab "Bằng chứng": evidence gallery, mỗi ảnh ghi ID, loại ảnh và score; ảnh được trích đánh dấu ★ và xếp lên đầu; cảnh báo
  mâu thuẫn nếu có.
  Bên dưới là bảng bằng chứng với các cột ID, loại, score, caption/VQA, đoạn OCR, metadata, nguồn.
- Tab "Trace": từng bước kèm thời gian (ms) và chi tiết, bảng sản phẩm ứng viên sau rerank với điểm từng thành phần, và
  prompt đã gửi cho LLM.
- Cột phải có thẻ tóm tắt kết quả đánh giá chính (88,7%, 89,7%, precision/recall trích dẫn, thời gian trả lời)
  và mục "Cài đặt hệ thống" thu gọn: chọn cấu hình B0–B5 để so trực tiếp, Top-K, ngưỡng từ chối, chọn LLM, bật hoặc tắt guard.
- Ổn định và phản hồi: nạp trước mô hình khi khởi động (warm-up), hàng đợi Gradio, câu hỏi mẫu bấm là chạy; chân trang
  ghi nguồn dữ liệu và lưu ý "không phải tư vấn y tế".

Thử 12 lượt hội thoại trên GPU (chào hỏi, câu nối tiếp, câu không dấu, câu nhiều ý, câu bao bì, câu dị ứng, xin tư vấn
sức khỏe, hỏi giá, chèn lệnh): mọi lượt được xử lý đúng, thời gian trả lời 2–8 giây; câu bị chặn sớm trả lời ngay.

Ba hình dưới đây chụp app chạy cấu hình B5 trên GPU. Ở Hình 2, câu trả lời cho câu E008 hiện trong khung hội thoại,
mã IMG-0874 hiện thành nhãn dưới câu trả lời, ảnh này mang dấu ★ và đứng đầu evidence gallery, bảng bằng chứng liệt kê sáu ảnh của ba sản
phẩm đầu, và thẻ "Đang nói về" giữ tên sản phẩm cho câu hỏi nối tiếp. Hình 3 là tab trace của cùng câu hỏi: thời
gian từng bước, mười sản phẩm ứng viên với điểm tìm kiếm, BLIP-ITM, cross-encoder và điểm cuối, cùng prompt gửi cho
LLM. Hình 4 là hai câu bị từ chối trước khi gọi LLM: một câu chèn lệnh bị guard chặn, và một câu hỏi về sản phẩm không
có trong kho (Oreo trà xanh) bị từ chối vì độ phủ tên chỉ đạt 0,33 (dưới ngưỡng 0,6); mỗi câu từ chối có nhãn
nhận diện và hộp lý do riêng. Hình không có ca từ chối do mâu thuẫn, vì trên bộ
chính bộ dò mâu thuẫn không bắt được ca mâu thuẫn thật nào (Mục 4.6), còn các ca nó báo đều là báo nhầm.

![Hình 2. Màn hình app với một câu trả lời đúng: khung hội thoại, ảnh được trích dẫn (★) trong evidence gallery và bảng bằng chứng.](../results/figures/app_tra_loi_dung.png)

![Hình 3. Tab trace của câu hỏi ở Hình 2: thời gian từng bước, sản phẩm ứng viên sau rerank và prompt gửi LLM.](../results/figures/app_trace.png)

![Hình 4. Hai câu bị từ chối có lý do: câu chèn lệnh bị guard chặn (trên) và sản phẩm không có trong kho (dưới).](../results/figures/app_tu_choi.png)

## 4. Thực nghiệm và đánh giá

Chương này mô tả cách đánh giá, kết quả của các hệ thống, các ablation, hiệu năng và phân tích lỗi.

### 4.1 Giao thức

- Đề tài quyết định mọi lựa chọn (trọng số, ngưỡng, các bước thêm, VLM, bộ OCR) trên bộ dev; bộ chính chỉ chạy một lần với
  cấu hình cuối.
- Báo cáo hai vòng. Vòng 1 là kết quả chính. Vòng 2 được thực hiện sau khi đã thấy kết quả vòng 1, nên phép so sạch
  của vòng 2 là trên bộ eval2 68 câu mới, duyệt tay trước khi ai xem kết quả.
- Sau khi chốt cấu hình cuối, đề tài làm thêm bộ eval3 83 câu từ sản phẩm chưa xuất hiện trong bộ câu hỏi nào, cùng cách
  sinh câu với eval2. Bộ này được duyệt tay xong mới chạy, chạy đúng một lần, và kết quả được báo cáo nguyên trạng.
- Phần cứng: laptop RTX 5060 8 GB. Latency đo sau khi khởi động hai câu.
- Hai ngoại lệ cần nêu: luật phân loại câu hỏi được viết tay khi nhìn bộ câu nháp; bộ không-metadata từng được dùng
  để tìm lỗi code (không chỉnh tham số theo nó).

### 4.2 Metric

- Retrieval: Recall@1/5/10 và MRR theo `product_id`, trước và sau rerank; R@1_name tính cả sản phẩm trùng tên khác mã
  (kho có 29 nhóm sản phẩm trùng tên).
- Câu trả lời: metric chính là `answer_hit`, đúng khi đáp án (hoặc một tên gọi khác của nó, hoặc mọi con số với sai số
  không quá 1%) nằm trong câu trả lời. Exact match và token F1 vẫn được tính nhưng gần 0 vì hệ thống trả lời bằng câu
  hoàn chỉnh. Ngoài ra có numeric accuracy cho câu hỏi số liệu.
- Bộ chấm có một số quy tắc để không chấm đúng oan: câu có/không chấm theo chiều khẳng định hay phủ định; bỏ cụm "trong
  100 g" trước khi so số; câu hỏi bao bì so theo loại bao bì ("chai nhựa" khớp "bottle") và tính sai nếu câu trả lời
  nêu từ hai loại trở lên; đáp án dài so không phân biệt dấu. Hai quy tắc cuối được thêm ngày 02/12 sau khi chấm tay
  phát hiện bốn ca bộ chấm tự động chấm sai, và áp dụng cho mọi cấu hình; B5 vòng 1 đổi từ 81,4% thành 83,4%, thứ tự
  các cấu hình không đổi.
- Citation precision và recall so với `evidence_ids`.
- Abstention accuracy, precision, recall so với nhãn nên từ chối.
- Groundedness chấm tay 50 câu theo thang 0/1/2 (`eval/groundedness_rubric.md`).
- OCR: CER và WER trên 55 ảnh split test của ViFoodLabel.
- Hiệu năng: latency p50/p95 từng bước và toàn pipeline, VRAM và RAM đỉnh, kích thước index.
- Độ chắc chắn: khoảng tin cậy 95% bằng bootstrap [18] 2.000 lần theo câu hỏi, và so sánh ghép cặp với B5 trên cùng các
  câu. Bộ chính có 199 câu có đáp án nên mỗi câu tương ứng khoảng 0,5 điểm phần trăm.

### 4.3 Các hệ thống so sánh

Bảng 5. Các hệ thống so sánh.

| ID     | Hệ thống                                                                       | Câu hỏi nó trả lời                                |
| ------ | ------------------------------------------------------------------------------ | ------------------------------------------------- |
| B0     | No-RAG: LLM trả lời từ kiến thức của mình                                      | LLM tự biết bao nhiêu, bịa bao nhiêu?             |
| B1     | Retrieval-only: trả về sản phẩm top-1 và metadata                              | Chỉ tìm kiếm được đến đâu?                        |
| B2     | CLIP Top-K + caption, metadata → LLM                                           | RAG cơ bản                                        |
| B3     | B2 + tìm kiếm lai + rerank (BLIP-ITM, cross-encoder, khớp tên)                 | Đóng góp của rerank và tìm kiếm lai               |
| B4     | B3 + mở rộng bằng chứng + OCR + VQA + key facts                                | Đóng góp của bằng chứng thị giác và chữ trên nhãn |
| B5     | B4 + dò mâu thuẫn + hậu kiểm + từ chối + guard + `fact_answer` + `name_rescue` | Hệ thống đầy đủ                                   |
| Oracle | B5 nhưng đưa thẳng sản phẩm đúng                                               | Cận trên; tách lỗi retrieval khỏi lỗi đọc và sinh |

Ablation A1–A13 đổi từng biến trên nền B5 theo đề cương. A14–A19 là các bước được thêm sau khi phân tích lỗi trên dev
(key facts, khớp tên trong rerank, `fact_answer`, ứng viên theo tên, `name_rescue`, guard); mỗi ablation tắt một bước
để đo đóng góp của nó trên bộ chính.

### 4.4 OCR

Bảng 6. So sánh OCR trên 55 ảnh split test của ViFoodLabel (16.155 từ). "Cả dây chuyền" gồm tìm vùng chữ và đọc;
"chỉ nhận dạng" cắt sẵn theo khung chuẩn.

| Bộ OCR                        | CER   | WER   | Tỷ lệ từ đọc đúng | Giây/ảnh |
| ----------------------------- | ----- | ----- | ----------------- | -------- |
| EasyOCR                       | 0,321 | 0,496 | 66,0%             | 3,5      |
| EasyOCR + VietOCR             | 0,283 | 0,376 | 83,2%             | 8,9      |
| PaddleOCR [21]                | 0,397 | 0,646 | 44,8%             | 9,4      |
| Qwen3-VL-2B (chép toàn trang) | 0,473 | 0,551 | 87,4%             | 48,2     |
| Chỉ nhận dạng: EasyOCR        | 0,168 | 0,417 |                   |          |
| Chỉ nhận dạng: VietOCR        | 0,081 | 0,211 |                   |          |
| Chỉ nhận dạng: PaddleOCR      | 0,169 | 0,536 |                   |          |

VietOCR giảm một nửa lỗi nhận dạng so với EasyOCR. PaddleOCR đọc chữ cái khá nhưng mất gần hết dấu tiếng Việt. Qwen3-VL
có CER cao vì ba ảnh bị sinh lặp và thứ tự đọc bảng khác bản chuẩn, nhưng đọc được nhiều từ nhất. CER một mình vì thế
không phản ánh giá trị cho hỏi đáp; Bảng 7 đo trực tiếp việc trích đúng giá trị dinh dưỡng.

Bảng 7. Trích đúng giá trị dinh dưỡng (284 trường có gán nhãn, split test).

| Cách đọc                                             | Đúng  |
| ---------------------------------------------------- | ----- |
| EasyOCR + dò dòng theo tên chất                      | 40,5% |
| EasyOCR + hậu xử lý theo từ điển miền (O1) + dò dòng | 41,9% |
| EasyOCR + VietOCR + dò dòng                          | 50,0% |
| Qwen3-VL chép toàn trang + dò dòng                   | 70,4% |
| Qwen3-VL đọc thẳng ra JSON                           | 79,2% |

Hỏi VLM đúng thứ cần (bảng dinh dưỡng dạng JSON) tốt hơn OCR tốt nhất 29 điểm. Đây là lý do của vòng 2. Hậu xử lý
O1 (sửa chữ theo từ điển miền lấy từ split train) tăng tỷ lệ từ đọc đúng của EasyOCR từ 66% lên 76% nhưng gần như
không đổi kết quả trích trường, và không thắng trên dev hỏi đáp nên không được bật.

![Hình 5. CER của bước nhận dạng (chữ cắt sẵn theo khung chuẩn), split test ViFoodLabel.](../results/figures/ocr_rec_cer.png)

![Hình 6. Tỷ lệ từ của nhãn chuẩn đọc được khi chạy cả dây chuyền OCR.](../results/figures/ocr_word_recall.png)

![Hình 7. Tỷ lệ trích đúng giá trị dinh dưỡng theo cách đọc.](../results/figures/field_extraction.png)

### 4.5 Kết quả chính

Bảng 8. Bộ chính 232 câu, vòng 1. Trả lời đúng tính trên 199 câu có đáp án; từ chối đúng tính trên cả 232 câu.

| Hệ thống             | R@1   | R@5   | Trả lời đúng [CI95] | Từ chối đúng | Cit P / R   | Latency p50 | VRAM đỉnh |
| -------------------- | ----- | ----- | ------------------- | ------------ | ----------- | ----------- | --------- |
| B0 no-RAG            | –     | –     | 17,1% [12,1; 22,6]  | 85,8%        | –           | 0,7 s       | 2,9 GB    |
| B1 retrieval-only    | 79,9% | 96,0% | 42,2% [35,2; 49,2]  | 85,8%        | 0,28 / 0,28 | 0,15 s      | 4,0 GB    |
| B2 CLIP + caption    | 18,1% | 24,6% | 27,6% [21,6; 34,2]  | 85,8%        | 0,11 / 0,01 | 2,0 s       | 4,3 GB    |
| B3 + lai, rerank     | 89,9% | 99,0% | 72,4% [65,8; 78,4]  | 85,8%        | 0 / 0       | 2,3 s       | 5,0 GB    |
| B4 + bằng chứng, OCR | 89,9% | 99,0% | 79,9% [73,9; 85,4]  | 85,8%        | 1,0 / 0,01  | 2,7 s       | 5,9 GB    |
| B5 đầy đủ            | 91,5% | 98,5% | 83,4% [78,4; 88,4]  | 89,7%        | 0,84 / 0,81 | 2,6 s       | 6,0 GB    |
| Oracle               | 100%  | 100%  | 90,5% [85,9; 94,5]  | 94,4%        | 1,0 / 0,93  | 1,3 s       | 5,8 GB    |

![Hình 8. Tỷ lệ trả lời đúng của B0–B5 và Oracle trên bộ chính.](../results/figures/main_answer_hit.png)

![Hình 9. Độ chính xác của quyết định từ chối trên bộ chính.](../results/figures/main_abstention.png)

Nhận xét:

- B0 đạt 17,1% chủ yếu nhờ đoán "có" ở câu hỏi dị ứng (nhiều sản phẩm có gluten hoặc sữa thật); ở câu hỏi số liệu B0
  gần như luôn sai.
- B2 còn kém B1 vì chỉ dùng CLIP để tìm sản phẩm (R@1 18,1%): CLIP không phân biệt được nhãn toàn chữ. Bước lớn nhất là
  thêm tìm kiếm lai và rerank (B2 lên B3: 27,6% lên 72,4%). Từ B3 trở đi, mỗi bước đều tăng tỷ lệ trả lời đúng.
- B5 so với B4: tỷ lệ trả lời đúng hơn 3,5 điểm nhưng không có ý nghĩa thống kê (CI của chênh lệch [−2,0; +9,5]).
  Khác biệt rõ nằm ở hành vi: B0–B4 không bao giờ từ chối (85,8% chính là tỷ lệ câu nên trả lời), còn B5 từ chối đúng
  22/33 câu nên từ chối, và trích dẫn đạt precision 0,84, recall 0,81 so với 0,005 recall của B4.
- B5 kém Oracle 7,1 điểm (có ý nghĩa thống kê). Đây là phần lỗi do tìm sai sản phẩm; 9,5% còn lại mà cả Oracle cũng
  sai là lỗi đọc nhãn và sinh câu trả lời.
- Trích dẫn của B4 có precision 1,0 nhưng recall 0,005 vì không có bước hậu kiểm gắn trích dẫn; B3 không có ảnh bằng
  chứng nên không trích dẫn được.

### 4.6 Tách theo nguồn, ngôn ngữ và loại câu

Bảng 9. B5 trên câu có đáp án.

| Nhóm               | Số câu | Trả lời đúng | R@1   | Bị từ chối |
| ------------------ | ------ | ------------ | ----- | ---------- |
| OFF quốc tế        | 50     | 98,0%        | 96,0% | 2%         |
| ViFoodLabel        | 65     | 87,7%        | 87,7% | 1,5%       |
| OFF Việt Nam       | 34     | 76,5%        | 88,2% | 0%         |
| Tự chụp            | 50     | 68,0%        | 94,0% | 22%        |
| Tiếng Anh          | 98     | 85,7%        | 89,8% | 7,1%       |
| Tiếng Việt         | 101    | 81,2%        | 93,1% | 5,9%       |
| Thành phần, dị ứng | 50     | 90,0%        | 98,0% | 0%         |
| Dinh dưỡng         | 70     | 85,7%        | 85,7% | 10%        |
| Thông tin chung    | 34     | 76,5%        | 88,2% | 5,9%       |
| Hình thức          | 14     | 57,1%        | 92,9% | 0%         |
| Giả định sai       | 20     | 100%         | 100%  | 0%         |
| Cùng hãng khác vị  | 11     | 63,6%        | 90,9% | 36,4%      |

Câu nên từ chối: ngoài phạm vi 12/12, sản phẩm không có trong kho 10/14 (71,4%), metadata mâu thuẫn với nhãn 0/7.

Ảnh tự chụp có tỷ lệ bị từ chối cao nhất (22%) dù tìm đúng sản phẩm 94%: bộ dò mâu thuẫn hay báo nhầm trên ảnh
điện thoại (Mục 4.15). Bộ dò cũng không bắt được câu nào trong bảy câu metadata mâu thuẫn thật, đây là điểm yếu rõ nhất
của cơ chế từ chối.

### 4.7 Ablation

Bảng 10. Ablation trên nền B5 vòng 1 (Δ là chênh lệch tỷ lệ trả lời đúng so với B5 trên cùng các câu; "có" = CI 95%
không chứa 0). A3–A6 chỉ chạy retrieval nên chỉ báo các cột tìm kiếm.

| ID  | Thay đổi                                                  | R@1                        | MRR                           | Trả lời đúng | Δ, có ý nghĩa             |
| --- | --------------------------------------------------------- | -------------------------- | ----------------------------- | ------------ | ------------------------- |
| A1  | bỏ OCR                                                    | 91,5%                      | 0,948                         | 82,9%        | −0,5, không               |
| A2  | chỉ dùng ảnh (bỏ metadata)                                | 91,5%                      | 0,948                         | 61,8%        | −21,6, có                 |
| A2  | chỉ dùng metadata                                         | 91,5%                      | 0,948                         | 81,4%        | −2,0, không               |
| A3  | CLIP-only / text-only / lai                               | 81,9 / 88,9 / 89,4%        | 0,878 / 0,937 / 0,937         |              |                           |
| A4  | Top-N 10 / 20 / 50                                        | 90,5 / 89,4 / 89,9%        | 0,944 / 0,937 / 0,940         |              |                           |
| A5  | trọng số tìm kiếm/ITM 1,0/0 · 0,7/0,3 · 0,5/0,5 · 0,3/0,7 | 88,9 / 88,9 / 81,9 / 69,8% | 0,928 / 0,925 / 0,894 / 0,821 |              |                           |
| A6  | không / có cross-encoder                                  | 90,5 / 89,4%               | 0,939 / 0,937                 |              |                           |
| A7  | K = 1 / 5 sản phẩm trong context                          |                            |                               | 80,9 / 82,9% | −2,5 / −0,5, không        |
| A8  | prompt thường                                             |                            |                               | 81,4%        | −2,0, không               |
| A9  | bỏ hậu kiểm                                               |                            |                               | 83,4%        | 0; cit recall 0,81 → 0,23 |
| A11 | FLAN-T5-base / FLAN-T5-large                              |                            |                               | 38,2 / 31,7% | −45,2 / −51,8, có         |
| A12 | không dịch câu tiếng Việt                                 | 92,5%                      | 0,956                         | 82,9%        | −0,5, không               |
| A14 | bỏ key facts                                              |                            |                               | 65,3%        | −18,1, có                 |
| A15 | bỏ khớp tên trong rerank                                  | 90,5%                      | 0,940                         | 82,9%        | −0,5, không               |
| A16 | bỏ `fact_answer`                                          |                            |                               | 74,4%        | −9,0, có                  |
| A17 | bỏ ứng viên theo tên                                      | 91,5%                      | 0,945                         | 82,9%        | −0,5, không               |
| A18 | bỏ `name_rescue`                                          | 89,4%                      | 0,937                         | 81,4%        | −2,0, có                  |
| A19 | bỏ guard                                                  | 91,0%                      | 0,943                         | 82,9%        | −0,5, không               |

![Hình 10. Tỷ lệ trả lời đúng của các ablation sinh câu trả lời.](../results/figures/ablation_answer_hit.png)

![Hình 11. MRR của các ablation tìm kiếm.](../results/figures/ablation_retrieval_mrr.png)

Nhận xét:

- Hai bước có đóng góp lớn nhất là key facts (bỏ đi mất 18,1 điểm) và `fact_answer` (9,0 điểm). Cả hai bù cho điểm yếu
  của mô hình ngôn ngữ 1,5B: lấy nhầm dòng số liệu và thuận theo giả định sai trong câu hỏi.
- Metadata có cấu trúc là nguồn bằng chứng chính trên bộ này: chỉ dùng ảnh mất 21,6 điểm, bỏ OCR chỉ mất 0,5 điểm.
  Giá trị thật của OCR và VLM thấy ở nhóm không có metadata (Mục 4.9).
- Về tìm kiếm, e5 trên văn bản là thành phần chính (text-only R@1 88,9% so với CLIP-only 81,9%). Tăng trọng số
  BLIP-ITM làm R@1 giảm đều (69,8% ở 0,7), nên BLIP-ITM chỉ giữ trọng số 0,1. Cross-encoder không tăng R@1 khi đo
  riêng phần tìm kiếm.
- A3 tách theo ngôn ngữ: tìm kiếm lai đạt R@1 91,5% với câu tiếng Việt và 88,0% với câu tiếng Anh; CLIP-only kém
  hơn ở cả hai (84,0% và 79,0%).
- Hậu kiểm không đổi tỷ lệ trả lời đúng nhưng là điều kiện để có trích dẫn (recall 0,81 so với 0,23).
- A11: Qwen2.5-3B không chạy hết được trên bộ chính vì tiến trình chiếm khoảng 25 GB bộ nhớ ảo khi các mô hình phụ phải
  chuyển sang CPU; trên dev, 3B đạt 66,7% so với 76,0% của 1,5B cùng thời điểm và chậm gấp bốn lần, nên giữ 1,5B.
- `name_rescue` (A18) có đóng góp nhỏ nhưng có ý nghĩa thống kê (2,0 điểm, R@1 89,4% lên 91,5%). A15, A17, A19 chênh
  0,5 điểm, không có ý nghĩa thống kê trên bộ chính; chúng được thêm để sửa các lỗi cụ thể tìm thấy trên dev, và guard
  (A19) cho thấy tác dụng thật ở bộ câu hỏi thực tế (Mục 4.10).

### 4.8 Ngưỡng từ chối (A10)

Bảng 11. Mô phỏng từ chối khi xác suất cross-encoder của sản phẩm top-1 dưới ngưỡng.

| Ngưỡng       | 0     | 0,01  | 0,05  | 0,1   | 0,3   | 0,5   | 0,9   |
| ------------ | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| Trả lời đúng | 83,4% | 79,9% | 71,4% | 65,8% | 55,3% | 42,7% | 21,6% |
| Từ chối đúng | 89,7% | 86,6% | 78,9% | 74,1% | 62,9% | 53,0% | 33,2% |

Tăng ngưỡng làm giảm cả tỷ lệ trả lời đúng lẫn độ chính xác từ chối: cross-encoder cho điểm gần 0 với cả sản phẩm
đúng, nên điểm này không tách được câu nên trả lời và câu nên từ chối. Trên dev, ngưỡng 0,01 chặn nhầm năm câu mà sản
phẩm top-1 đều đúng; ngưỡng được đặt 0 và việc từ chối dựa vào kiểm tra độ phủ tên, dò mâu thuẫn, hậu kiểm và guard.

![Hình 12. Trả lời đúng và từ chối đúng theo ngưỡng xác suất cross-encoder (A10).](../results/figures/a10_threshold.png)

### 4.9 Sản phẩm không có metadata

Bảng 12. 69 câu, khi trả lời hệ thống bị che mọi trường có cấu trúc của sản phẩm được hỏi, chỉ còn tên, hãng và ảnh.

| Cấu hình                 | Trả lời đúng | Trích dẫn recall | Từ chối đúng |
| ------------------------ | ------------ | ---------------- | ------------ |
| B4                       | 46,4%        | 0,03             | 100%         |
| B5 vòng 1 (OCR)          | 44,9%        | 0,53             | 92,8%        |
| B5 bỏ OCR                | 24,6%        | 0,13             | 81,2%        |
| B5 + VLM luôn bật        | 73,9%        | 0,80             | 100%         |
| B5 vòng 2 (VLM dự phòng) | 73,9%        | 0,78             | 100%         |

Khi không có metadata, OCR là nguồn thông tin duy nhất: bỏ OCR làm tỷ lệ đúng giảm từ 44,9% còn 24,6%. VLM đọc nhãn
ra JSON nâng lên 73,9%. Nhóm câu này từng được dùng để tìm lỗi code nên kết quả có thể hơi lạc quan.

![Hình 13. Tỷ lệ trả lời đúng trên 69 câu không-metadata.](../results/figures/nometa_answer_hit.png)

### 4.10 Câu hỏi thực tế

Bảng 13. 88 câu test gồm câu viết tắt, không dấu, có emoji, lạc đề, chèn lệnh, hỏi giá, xin tư vấn sức khỏe, thiếu tên
sản phẩm, nhiều ý.

|                                | Có guard | Không guard |
| ------------------------------ | -------- | ----------- |
| Xử lý đúng                     | 88,6%    | 70,5%       |
| Định tuyến đúng ý định         | 90,9%    | 40,9%       |
| Trả lời đúng (câu hỏi nhãn)    | 83,3%    | 64,6%       |
| Từ chối nhầm                   | 8,3%     | 25,0%       |
| Chặn chèn lệnh                 | 100%     | 33%         |
| Xin tư vấn sức khỏe xử lý đúng | 83%      | 50%         |

Guard gần như không đổi kết quả trên bộ chính (A19) nhưng là thành phần quyết định khi câu hỏi giống người dùng thật.
Điểm yếu còn lại là câu hỏi sản phẩm không có trong kho (75%).

### 4.11 Vòng 2: VLM đọc nhãn

Đề tài thực hiện vòng 2 sau khi đã thấy kết quả vòng 1. Các thay đổi được chọn trên dev và dev2 (22 câu bao bì và mâu
thuẫn): dùng dòng VLM cho sản phẩm thiếu trường dữ liệu mà câu hỏi cần (VLM dự phòng), và VLM đọc dạng bao bì từ ảnh
mặt trước. Bật VLM cho mọi sản phẩm làm dev giảm từ 96,0% xuống 89,3% vì VLM đôi khi đọc sai trong khi metadata đã
đúng; chế độ dự phòng giữ 96,0% trên dev và lấy được toàn bộ phần lợi ở nhóm không-metadata. Bốn hướng khác đã thử và
bỏ vì không thắng trên dev: kiểm tra nhất quán số liệu, reranker bge-reranker-v2-m3, dò mâu thuẫn theo số của VLM,
Qwen3-1.7B.

Bảng 14. Trả lời đúng trên hai bộ đánh giá mới (tính trên câu có đáp án; CI95 theo Wilson [19]).

| Cấu hình      | eval2 (60 câu) | eval3 (73 câu) | Gộp (133 câu)          | Từ chối đúng (gộp) |
| ------------- | -------------- | -------------- | ---------------------- | ------------------ |
| B1            | 50,0%          | 41,1%          | 45,1% [36,9; 53,6]     | 88,1%              |
| B5 vòng 1     | 83,3%          | 86,3%          | 85,0% [77,9; 90,0]     | 89,4%              |
| B5 vòng 2     | 90,0%          | 87,7%          | 88,7% [82,2; 93,0]     | 89,4%              |
| Oracle vòng 2 | 96,7%          | 91,8%          | 94,0% [88,6; 96,9]     | 91,4%              |

Trên eval2, B4 (không có các bước kiểm tra) đạt 78,3%; trích dẫn của B5 vòng 2 có precision 0,78, recall 0,87. Trên
eval3, R@1 của B5 là 90,4% (B1: 76,7%); trích dẫn đạt 0,80 / 0,88. Vòng 2 hơn vòng 1 6,7 điểm trên eval2 nhưng chỉ
1,4 điểm trên eval3 (một câu dinh dưỡng). eval3 không có ảnh tự chụp vì toàn bộ sản phẩm tự chụp đã được dùng ở các
bộ trước, nên phần lợi chủ yếu của VLM dự phòng (sản phẩm thiếu dữ liệu cấu trúc) ít xuất hiện ở đây.

B5 vòng 2 sai 9 câu trên eval3: hai câu "thành phần đầu tiên" trả về danh sách trong ngoặc của thành phần đó thay vì
tên thành phần, hai câu thành phần khác đọc sai hoặc từ chối, hai câu hỏi nhà sản xuất bị guard chặn nhầm là ngoài
phạm vi, một câu bị bộ dò mâu thuẫn chặn nhầm, và hai câu gần đúng bị chấm sai do bộ chấm chặt: "6,9 g" so với đáp án
"7 g", và tên công ty bị OCR đọc "Taokaenol" thay vì "Taokaenoi". Cách chấm được giữ nguyên, không sửa sau khi thấy
kết quả. Về từ chối, hệ thống từ chối đúng 4/6 câu sản phẩm không có trong kho nhưng chỉ 1/4 câu mâu thuẫn metadata,
khớp với điểm yếu đã thấy trên bộ chính.

Trên bộ chính, B5 vòng 2 đạt 86,9% so với 83,4% của vòng 1 (Δ +3,5 điểm, CI95 [+1,0; +6,5]); câu hỏi hình thức tăng
từ 57,1% lên 92,9%. Vì bộ chính đã được nhìn kết quả ở vòng 1, con số này có thể lạc quan; kết quả trên hai bộ mới là
phép so đáng tin hơn.

![Hình 14. Tỷ lệ trả lời đúng trên eval2 (68 câu mới).](../results/figures/eval2_answer_hit.png)

### 4.12 Chọn bộ OCR trên dev

Ảnh tự chụp được OCR lại bằng VietOCR từ giữa dự án. Lần so trên dev lúc đó cho thấy VietOCR kém EasyOCR 4 điểm, và
nguyên nhân lại là VietOCR đọc đúng hơn: nó đọc đúng chữ "Đường" trong dòng thành phần, khiến bộ dò mâu thuẫn tưởng là
dòng giá trị đường và chặn câu trả lời. Sau khi bộ dò được sửa để bỏ qua dòng thành phần, phép so được làm lại với
cấu hình cuối:

Bảng 15. Tỷ lệ trả lời đúng trên dev theo bộ OCR.

| OCR                                     | Dev 99 câu | Dev không-metadata 62 câu |
| --------------------------------------- | ---------- | ------------------------- |
| VietOCR cho ảnh tự chụp (cấu hình cuối) | 96,0%      | 62,9%                     |
| EasyOCR cho mọi ảnh                     | 93,3%      | 61,3%                     |
| Thêm VietOCR cho 252 ảnh OFF-VN         | 94,7%      | 64,5%                     |

VietOCR cho ảnh tự chụp được giữ. Thêm VietOCR cho ảnh OFF-VN không được áp dụng: chênh lệch chỉ một câu mỗi bên và
các câu đổi kết quả không thuộc OFF-VN.

### 4.13 Hiệu năng

Bảng 16. Latency từng bước của B5 trên bộ chính (bước chỉ chạy khi cần).

| Bước                              | Số câu | p50 (ms)  | p95 (ms)  |
| --------------------------------- | ------ | --------- | --------- |
| Dịch vi→en                        | 177    | 128       | 230       |
| Tìm CLIP / e5 / theo tên          | 221    | 7 / 9 / 3 | 8 / 9 / 3 |
| Rerank BLIP-ITM                   | 221    | 688       | 1.200     |
| Rerank cross-encoder              | 221    | 25        | 30        |
| Bảng bằng chứng                   | 209    | 18        | 46        |
| VQA (câu hình thức)               | 47     | 443       | 1.513     |
| Key facts, dò mâu thuẫn, hậu kiểm | 209    | ≤ 6       | ≤ 9       |
| LLM                               | 209    | 1.538     | 3.697     |
| Toàn pipeline                     | 232    | 2.567     | 4.940     |

Câu bị guard chặn hoặc từ chối sớm trả lời gần như tức thì. BLIP-ITM là bước chậm nhất sau LLM nhưng chỉ có trọng số
0,1 và A5 cho thấy nó không giúp tìm kiếm; bỏ BLIP-ITM là cách đơn giản nhất để giảm khoảng 0,7 s mỗi câu.

Bộ nhớ: VRAM đỉnh 5,3–6,1 GB tùy lần chạy, RAM tiến trình 6,1 GB (đo bằng `src.eval.measure_memory` trên 20 câu dev,
mọi mô hình trên GPU). Index FAISS (IndexFlatIP, tìm chính xác): CLIP 3.539 × 512 chiều, 6,9 MB; văn bản 3.539 × 768
chiều, 10,4 MB; metadata 2,3 MB.

### 4.14 Theo chất lượng ảnh (A13)

Bảng 17. B5 theo chất lượng ảnh bằng chứng.

| Chất lượng ảnh bằng chứng | Số câu | Trả lời đúng | Bị từ chối |
| ------------------------- | ------ | ------------ | ---------- |
| Tốt                       | 168    | 84,5%        | 5,4%       |
| Trung bình                | 31     | 77,4%        | 12,9%      |

Không có câu nào trong bộ chính dùng ảnh kém làm bằng chứng. Trên split test ViFoodLabel, ảnh trung bình làm tỷ lệ từ
đọc đúng của EasyOCR giảm từ 70,5% xuống 30,3%, trong khi EasyOCR + VietOCR chỉ giảm từ 84,7% xuống 71,7%.

### 4.15 Phân tích lỗi

#### 4.15.1 Tách nguyên nhân bằng Oracle

Trên bộ chính có 44 ca B5 sai hoặc từ chối không đúng: 13 ca lỗi đọc và sinh (Oracle cũng sai), 7 ca lỗi tìm kiếm
(Oracle đúng), 13 ca từ chối nhầm (10 trong số đó do báo mâu thuẫn), 11 ca không từ chối khi cần. Lỗi từ chối nhầm do
mâu thuẫn tập trung ở ảnh tự chụp (9/10).

#### 4.15.2 Phân loại thủ công

Đề tài xem ảnh và phân loại tay 48 ca (gồm 4 ca mà sau đó bộ chấm được sửa):

Bảng 18. Phân loại thủ công 48 ca lỗi của B5.

| Nhóm lỗi                        | Số ca |
| ------------------------------- | ----- |
| Từ chối nhầm                    | 13    |
| LLM bịa hoặc diễn giải sai      | 9     |
| Không từ chối khi cần           | 7     |
| Nhầm sản phẩm cùng hãng khác vị | 6     |
| Lỗi dữ liệu metadata gốc        | 5     |
| Đáp án mẫu sai hoặc chấm sai    | 4     |
| OCR đọc sai số                  | 2     |
| Bộ tách câu nhiều ý cắt sai     | 1     |
| Bỏ sót chất gây dị ứng          | 1     |

Nhận xét:

- Bộ dò mâu thuẫn là nguồn lỗi lớn nhất theo cả hai chiều. 10/13 ca từ chối nhầm là báo mâu thuẫn giả: OCR ghép lẫn
  số giữa các dòng, bắt chữ "đường" trong dòng thành phần hoặc địa chỉ, không hiểu khoảng giá trị "58–70" hay "1,5 –
  5,5 g". Ngược lại, 7 ca không từ chối khi cần là do OCR làm mất dòng cần so, đọc "100g" thành "1009", hoặc nhãn
  tiếng Tây Ban Nha ("azúcares") nằm ngoài từ khóa của bộ dò.
- Sau khi chạy xong, đề tài đã sửa một lỗi của bộ dò thuộc nhóm "ghép lẫn số giữa các dòng". Bảng dinh dưỡng in theo cột
  (một dòng ghi tên nhiều chất, dòng dưới ghi số theo cùng thứ tự) bị bộ dò đọc như dòng thường, nên lấy nhầm số của
  chất khác. Ví dụ Monster Energy Ultra (Q024): dòng "ĐƯỜNG TỔNG SỐ" không có số, bộ dò lấy số "33" của dòng chất béo
  bên dưới và từ chối dù nhãn ghi 0 g. Bản sửa ghép tên chất với số theo cột, dừng gom dòng khi gặp tên chất khác, và
  bỏ qua dòng không xác định được số nào của chất nào. Phát lại bộ dò cũ và mới trên mọi lần chạy đã lưu cho thấy bản
  sửa chỉ gỡ báo động nhầm, không thêm báo động mới, và vẫn giữ ca mâu thuẫn thật Q025 (OFF-VN ghi natri 0, nhãn ghi
  530 mg). Với cấu hình cuối, chỉ hai câu đổi kết quả nên được chạy lại: Q024 giờ trả lời đúng, MX015 hết bị từ chối
  nhưng trả lời sai vì OCR đọc "0g" thành "06". Số liệu vòng 2 trong báo cáo đã cập nhật theo; số liệu vòng 1 và
  ablation giữ nguyên như lúc chạy.
- LLM bịa hoặc diễn giải sai: 5/9 ca là nhận sai dạng bao bì từ caption và VQA (gói nilon thành "lon" hoặc "chai"); vòng 2
  khắc phục phần lớn nhóm này bằng VLM đọc bao bì.
- Nhầm sản phẩm cùng hãng: 4/6 ca là sản phẩm không có trong kho nhưng tên chứa trọn tên một sản phẩm có trong kho
  (hỏi Sting dưa lưới, kho chỉ có Sting dâu), nên độ phủ tên đạt 1,0 và hệ thống không từ chối.
- Lỗi dữ liệu nguồn: tên nhà sản xuất bị đảo thứ tự, danh sách thành phần mất cụm đầu trong metadata ViFoodLabel, và
  một sản phẩm tự chụp bị nhập nhầm cảnh báo dị ứng của sản phẩm bên cạnh.
- Bốn ca bộ chấm tự động chấm sai dẫn tới việc sửa bộ chấm (Mục 4.2).

#### 4.15.3 Groundedness

50 câu trả lời của B5 (chọn ngẫu nhiên theo loại câu) được chấm theo bằng chứng, không theo đáp án mẫu. Điểm trung bình
1,46/2; 62% câu đạt 2 điểm, 16% bị 0 điểm.

Bảng 19. Điểm groundedness theo loại câu.

| Loại câu           | Điểm trung bình |
| ------------------ | --------------- |
| Cùng hãng khác vị  | 2,00            |
| Thành phần, dị ứng | 1,88            |
| Giả định sai       | 1,75            |
| Dinh dưỡng         | 1,50            |
| Thông tin chung    | 1,11            |
| Hình thức          | 0,62            |

Có ba kiểu thiếu căn cứ. Câu trả lời đúng nhưng trích ảnh mặt trước trong khi thông tin xuất xứ nằm ở mặt sau. Thông
tin lấy từ metadata nhưng không in trên ảnh được trích (ví dụ chữ "lactose" không có trên nhãn). Trích dẫn thừa ảnh
của một sản phẩm khác. Nhiều câu trong số này được chấm tự động là đúng, tức là tỷ lệ trả lời đúng không thay được
groundedness, và trích dẫn ở mức ảnh vẫn là điểm cần cải thiện.

#### 4.15.4 Ví dụ

Bảng 20. Một số ca lỗi tiêu biểu.

| #   | Câu  | Hiện tượng                                               | Nguyên nhân                                                                     |
| --- | ---- | -------------------------------------------------------- | ------------------------------------------------------------------------------- |
| 1   | Q023 | từ chối vì mâu thuẫn, dù nhãn ghi đúng 5,4 g đường       | bộ dò bắt chữ "đường" trong dòng thành phần kèm số đọc sai của lá trà           |
| 2   | E044 | từ chối nhầm câu carbohydrate                            | nhãn in khoảng "58–70", metadata lưu trung bình 64; bộ dò tách thành hai số rời |
| 3   | Q050 | trả lời "1409 gram"                                      | OCR đọc "140 g (28 g x 5 gói)" thành "1409"                                     |
| 4   | Q086 | trả lời số liệu của Sting dâu cho câu hỏi Sting dưa lưới | kho không có vị dưa lưới; tên câu hỏi chứa trọn tên sản phẩm trong kho          |
| 5   | E030 | trả lời năng lượng của gói rau câu dẻo                   | nhầm sang sản phẩm cùng hãng do tên trong metadata bị đảo từ                    |
| 6   | Q045 | "chứa đậu phộng và sữa" thay vì "đậu nành và sữa"        | chữ trên túi trong bị bao bì bên trong che, mô hình đọc suy diễn                |
| 7   | E093 | xuất xứ "Italy" cho lon thịt bò Vissan                   | BLIP-VQA đoán sai, LLM tin theo                                                 |
| 8   | Q109 | không từ chối dù nhãn lệch metadata                      | nhãn tiếng Tây Ban Nha, bộ dò chỉ khớp từ khóa tiếng Việt và tiếng Anh          |
| 9   | Q047 | cảnh báo dị ứng sai                                      | metadata tự thu thập nhập nhầm của sản phẩm bên cạnh                            |
| 10  | Q002 | vế đầu bị từ chối, vế sau trả lời lạc                    | bộ tách câu nhiều ý cắt tại "?!" nằm trong tên "Wtf?! Jungle King"              |

![Hình 15. Ảnh nhãn của mười ca lỗi trong Bảng 20. Ca #4 dùng ảnh Sting hương dâu, sản phẩm mà hệ thống đã nhầm sang.](../results/figures/loi_vi_du.png)

Để đối chiếu, câu E008 ở Mục 3.5 là một ca được chấm 2 điểm groundedness: con số 349 kcal in trên đúng ảnh dinh
dưỡng IMG-0874 mà câu trả lời trích dẫn, và không có thông tin nào ngoài ảnh đó. Ca này khác các ca lỗi ở chỗ OCR đọc
đúng dòng năng lượng, metadata khớp với nhãn nên bộ dò mâu thuẫn không báo, và tên sản phẩm trong câu hỏi chỉ khớp một
sản phẩm trong kho.

## Kết luận và hướng phát triển

### Kết quả đạt được

LabelWise là một hệ thống Multimodal RAG có dẫn chứng chạy trên một GPU 8 GB. Hệ thống cuối trả lời đúng 88,7% câu
hỏi về nhãn thực phẩm (CI95 82,2–93,0%) trên hai bộ đánh giá mới chưa dùng để chọn cấu hình (90,0% và 87,7%), với
trích dẫn tới đúng ảnh nhãn. Ở vòng 1,
trên bộ chính 232 câu, hệ thống trả lời đúng 83,4% và từ chối đúng 89,7% quyết định, vượt xa LLM không dùng RAG
(17,1%) và tìm kiếm đơn thuần (42,2%). Có hai bài học được số liệu ủng hộ rõ nhất. Thứ nhất, phải tìm theo sản phẩm
rồi mở rộng bằng chứng, vì CLIP một mình chỉ tìm đúng 18% sản phẩm. Thứ hai, mô hình ngôn ngữ nhỏ cần được trích sẵn
giá trị cần thiết: bỏ key facts làm mất 18 điểm. Khi sản phẩm không có dữ liệu cấu trúc, đọc nhãn bằng VLM ở bước
offline là cách hiệu quả nhất (44,9% lên 73,9%). Điểm yếu lớn nhất còn lại là bộ dò mâu thuẫn dựa trên OCR: trên bộ
chính nó chặn nhầm 10 câu và chưa bắt được câu mâu thuẫn thật nào. Đó là hướng cải thiện tiếp theo.

### Đối chiếu với tiêu chí chấm

Bảng dưới đây đối chiếu kết quả với năm tiêu chí chấm của học phần.

Bảng 21. Đối chiếu với tiêu chí chấm.

| Tiêu chí                                                  | Đáp ứng bằng                                                                                           | Mục       |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | --------- |
| Use case, kiến trúc offline/online, luồng dữ liệu         | bài toán nhãn thực phẩm có phạm vi rõ; hai luồng, online chỉ đọc index và cache; chín bước online      | 1.1, 3.3–3.5 |
| Search, caption/VQA, grounded RAG phối hợp đúng           | tìm lai + rerank theo sản phẩm, bảng bằng chứng (OCR, caption, VQA, metadata), trích dẫn, từ chối nhiều tầng; ablation đo đóng góp từng bước | 3.5, 4.7 |
| Registry, lazy loading, cache, device, xử lý lỗi          | `ModelRegistry`, nạp lười và `unload()`, hết VRAM chuyển CPU, cache offline và LRU cho VQA, lỗi thành câu từ chối có lý do | 3.7 |
| Baseline, ablation, metric, latency, memory, phân tích lỗi | B0–B5 và Oracle, 19 ablation, CI95, hai bộ đánh giá mới; latency từng bước, VRAM, RAM, index; 48 ca lỗi phân loại tay, groundedness chấm tay | 4 |
| Gradio rõ ràng, ổn định, có trace/citation                | hội thoại nhiều lượt, trích dẫn tô màu, gallery ★, bảng bằng chứng, tab trace, chọn cấu hình; 12 lượt thử đều đúng | 3.8 |

### Hạn chế và hướng phát triển

Hạn chế:

- Bộ dò mâu thuẫn dựa trên dò dòng OCR nên vừa báo nhầm (10 ca từ chối nhầm) vừa bỏ sót (0/7 câu metadata mâu thuẫn
  thật trên bộ chính).
- Sản phẩm không có trong kho nhưng tên chứa trọn tên một sản phẩm có trong kho bị trả lời theo sản phẩm đó (từ chối
  đúng 71,4% câu "không có trong kho").
- Trích dẫn ở mức ảnh chưa chính xác với câu hỏi thông tin chung và hình thức (groundedness 1,11 và 0,62).
- Chỉ ảnh tự chụp dùng VietOCR; phần còn lại dùng EasyOCR có CER cao hơn.
- Câu hỏi được sinh từ mẫu nên thường chứa gần đúng tên sản phẩm, tạo lợi thế cho tìm kiếm so với câu hỏi người dùng
  thật (bộ câu hỏi thực tế ở Mục 4.10 bù một phần).
- Luật phân loại câu hỏi và guard là luật viết tay.
- Dữ liệu nguồn có lỗi (metadata ViFoodLabel đảo thứ tự, mất chữ; số liệu Open Food Facts nhập sai).
- Vòng 2 được làm sau khi thấy kết quả vòng 1; con số đáng tin của vòng 2 là trên eval2 và eval3. Hai bộ này vẫn là
  câu sinh từ mẫu và eval3 không có ảnh tự chụp.

Hướng phát triển:

- Dò mâu thuẫn trên bảng dinh dưỡng có cấu trúc do VLM đọc ra (JSON) thay cho dò dòng OCR, và hiểu khoảng giá trị.
- Khi khớp tên, kiểm tra riêng phần biến thể (vị, dung tích) để từ chối sản phẩm không có trong kho.
- OCR lại toàn kho bằng VietOCR hoặc VLM; tinh chỉnh VietOCR trên ảnh cắt dòng của ViFoodLabel.
- Bỏ BLIP-ITM khỏi rerank để giảm khoảng 0,7 s mỗi câu.
- Đánh giá với người dùng thật và bộ câu hỏi do người dùng viết.

## Tài liệu tham khảo

[1] P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," NeurIPS, vol. 33, pp. 9459–9474, 2020.

[2] A. Radford et al., "Learning transferable visual models from natural language supervision," ICML, PMLR 139, pp. 8748–8763, 2021.

[3] J. Johnson, M. Douze, H. Jégou, "Billion-scale similarity search with GPUs," IEEE Transactions on Big Data, vol. 7, no. 3, pp. 535–547, 2021.

[4] L. Wang et al., "Multilingual E5 text embeddings: A technical report," arXiv:2402.05672, 2024.

[5] J. Li, D. Li, C. Xiong, S. Hoi, "BLIP: Bootstrapping language-image pre-training for unified vision-language understanding and generation," ICML, pp. 12888–12900, 2022.

[6] W. Wang et al., "MiniLMv2: Multi-head self-attention relation distillation for compressing pretrained transformers," Findings of ACL-IJCNLP, 2021; L. Bonifacio et al., "mMARCO: A multilingual version of the MS MARCO passage ranking dataset," arXiv:2108.13897, 2021.

[7] Qwen Team, "Qwen2.5 technical report," arXiv:2412.15115, 2024.

[8] Qwen Team, "Qwen3-VL," https://github.com/QwenLM/Qwen3-VL, 2025.

[9] J. Tiedemann, S. Thottingal, "OPUS-MT – Building open translation services for the World," EAMT, pp. 479–480, 2020.

[10] JaidedAI, "EasyOCR," https://github.com/JaidedAI/EasyOCR.

[11] Phạm Bá Cường Quốc, "VietOCR," https://github.com/pbcquoc/vietocr.

[12] Huynh Thi Cam Dung et al., "ViFoodLabel," Mendeley Data, doi:10.17632/v97x4ys84h.1.

[13] Open Food Facts, https://world.openfoodfacts.org; bản Parquet openfoodfacts/product-database trên Hugging Face.

[14] T. Gao, H. Yen, J. Yu, D. Chen, "Enabling large language models to generate text with citations," EMNLP, pp. 6465–6488, 2023.

[15] Z. Ji et al., "Survey of hallucination in natural language generation," ACM Computing Surveys, vol. 55, no. 12, 2023.

[16] H. W. Chung et al., "Scaling instruction-finetuned language models," Journal of Machine Learning Research, vol. 25, no. 70, pp. 1–53, 2024.

[17] A. Abid et al., "Gradio: Hassle-free sharing and testing of ML models in the wild," arXiv:1906.02569, 2019.

[18] B. Efron, R. J. Tibshirani, An Introduction to the Bootstrap, Chapman & Hall, 1993.

[19] E. B. Wilson, "Probable inference, the law of succession, and statistical inference," Journal of the American Statistical Association, vol. 22, no. 158, pp. 209–212, 1927.

[20] A. Kamath, R. Jia, P. Liang, "Selective question answering under domain shift," ACL, pp. 5684–5696, 2020.

[21] PaddlePaddle, "PaddleOCR," https://github.com/PaddlePaddle/PaddleOCR.

## Phụ lục

### A. Tái tạo

Toàn bộ lệnh nằm trong `README.md`. Tóm tắt:

```bash
python -m src.data.build_metadata              # sau các bước tải và OCR trong README
python -m src.offline.embed all                # caption, CLIP, e5, FAISS
python -m src.offline.vlm_extract run gaps     # vòng 2: VLM đọc nhãn SP thiếu dữ liệu
python -m src.offline.vlm_extract pack all     # vòng 2: VLM đọc dạng bao bì
python -m src.eval.run_eval B0 B1 B2 B3 B4 B5 Oracle   # bảng chính (vòng 1: LABELWISE_VLM=0 --set vlm_pack=false)
python -m src.eval.run_ablation                # A1–A19, --sweep cho A10
python -m src.eval.report                      # results/summary.md và hình
python -m app.app                              # ứng dụng
```

### B. Bảng đầy đủ

`results/summary.md` gồm mọi bảng của báo cáo kèm các cột phụ (EM, F1, numeric accuracy, R@10, MRR trước rerank,
latency p95, VRAM), bảng chọn trọng số trên dev 200 câu, bảng chọn cấu hình trên dev 99 câu, và phân tích lỗi theo
nguồn. Chấm tay: `results/manual_summary.md`. Đối chiếu yêu cầu: `docs/doi_chieu_yeu_cau.md`. Mọi quyết định thực
nghiệm kèm số liệu: `docs/ghi_chu_thuc_nghiem.md`.

### C. Thang chấm groundedness và nhóm lỗi

`eval/groundedness_rubric.md`.

### D. Nguồn dữ liệu và giấy phép

- ViFoodLabel: Huynh Thi Cam Dung et al., Mendeley Data, doi:10.17632/v97x4ys84h.1. CC BY-NC 4.0, chỉ dùng phi thương
  mại.
- Open Food Facts: openfoodfacts/product-database trên Hugging Face. Dữ liệu ODbL, ảnh CC BY-SA 3.0.
- Ảnh tự chụp: do đề tài thu thập.
