# LabelWise: Trợ lý đọc nhãn thực phẩm có dẫn chứng bằng Multimodal RAG

Bài tập lớn Chuyên đề CNTT, Project 3 (Multimodal RAG có dẫn chứng)

Sinh viên: Trịnh Mạnh Quang. Mã sinh viên: 221230965. Lớp: N04. Giảng viên hướng dẫn: TS. Bùi Ngọc Dũng. Ngày nộp: 06/12/2026.

## Lời nói đầu

Báo cáo trình bày quá trình xây dựng LabelWise, trợ lý trả lời câu hỏi về nhãn thực phẩm đóng gói có dẫn chứng
bằng ảnh nhãn, thực hiện trong học phần Chuyên đề Công nghệ thông tin (Project 3: Multimodal RAG có dẫn chứng). Đề
tài xuất phát từ một nhu cầu thực tế: người bị dị ứng hoặc đang kiểm soát lượng đường, muối cần tra cứu nhãn nhanh,
nhưng không thể chấp nhận một câu trả lời bịa.

Đề tài được thực hiện dưới sự hướng dẫn của TS. Bùi Ngọc Dũng. Xin chân thành cảm ơn thầy đã hướng dẫn và góp ý
trong suốt quá trình thực hiện học phần.

Báo cáo tập trung vào thiết kế hệ thống, các phép so sánh có đối chứng và những hạn chế rút ra từ số liệu thực
nghiệm. Do thời gian và kiến thức còn hạn chế, báo cáo khó tránh khỏi thiếu sót.
Rất mong nhận được góp ý của thầy.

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
| B0–B5, Oracle | Bảy cấu hình so sánh: B0–B5 từ LLM không dùng RAG tới hệ thống đầy đủ, và cận trên Oracle (B5 được đưa thẳng sản phẩm đúng)) |
| A1–A19        | Các thí nghiệm ablation (bỏ hoặc thay một thành phần)                            |
| dev, eval     | Tập dùng để chọn cấu hình / tập chỉ dùng để báo cáo kết quả                      |

## Tóm tắt

LabelWise trả lời câu hỏi tiếng Việt và tiếng Anh về nhãn thực phẩm đóng gói chỉ dựa trên ảnh nhãn tìm được, gắn
trích dẫn `[IMG-xxxx]` tới đúng ảnh làm bằng chứng, và từ chối khi bằng chứng thiếu hoặc mâu thuẫn. Hệ thống tìm theo
sản phẩm bằng tìm kiếm lai CLIP và multilingual-e5, rerank bằng cross-encoder, BLIP-ITM và khớp tên, gom OCR, caption,
VQA và metadata vào một bảng bằng chứng, rồi dùng Qwen2.5-1.5B-Instruct sinh câu trả lời và hậu kiểm số liệu, trích
dẫn. Kho tri thức có 3.539 ảnh của 1.451 sản phẩm từ bốn nguồn. Hệ thống cuối (có thêm Qwen3-VL-2B đọc nhãn ở bước
offline) trả lời đúng 88,7% câu có đáp án (CI95 82,2–93,0%) trên hai bộ đánh giá mới gộp lại (133 câu có đáp án),
được duyệt tay trước khi chạy và không dùng để chọn cấu hình. Trên bộ chính 232 câu, phiên bản đầu (vòng 1) trả lời
đúng 83,4%, so với 42,2% của retrieval-only và 17,1% của LLM không dùng RAG; từ chối đúng 89,7%; trích dẫn đạt
precision 0,84, recall 0,81; groundedness chấm tay 1,46/2.

## 1. Tổng quan đề tài

### 1.1 Bài toán và phạm vi

Nhãn thực phẩm chứa thành phần, chất gây dị ứng, giá trị dinh dưỡng, nhưng chữ nhỏ, in trên bao bì cong hoặc bóng, và
hàng nhập khẩu có thể chỉ có nhãn tiếng nước ngoài. Ở bài toán này câu trả lời bịa gây hại thật: nói sai rằng một loại
bánh không chứa sữa có thể ảnh hưởng tới người dị ứng. Vì vậy hai yêu cầu trung tâm là grounding (mọi khẳng định phải
có trong ảnh nhãn được trích dẫn) và từ chối khi không đủ bằng chứng.

Phạm vi: thực phẩm đóng gói, câu hỏi tiếng Việt và tiếng Anh, chỉ trả lời thông tin in trên nhãn (ví dụ "Bánh quy này
có chứa đậu phộng không?", "Mỗi 100 ml bao nhiêu calo?", câu nối tiếp "Còn năng lượng thì sao?"). Ngoài phạm vi: giá,
nơi bán, tư vấn y tế hoặc dinh dưỡng cá nhân.

### 1.2 Đóng góp

- Pipeline Multimodal RAG đầy đủ, tìm theo sản phẩm rồi mở rộng bằng chứng.
- Cơ chế từ chối nhiều tầng: guard cho câu hỏi thực tế, kiểm tra độ phủ tên sản phẩm, dò mâu thuẫn giữa metadata và
  chữ trên nhãn, hậu kiểm số liệu và trích dẫn.
- Bộ dữ liệu 3.539 ảnh (511 ảnh tự chụp bằng điện thoại) và các bộ câu hỏi duyệt tay.
- Đánh giá sáu hệ thống B0–B5 cùng cận trên Oracle, 19 ablation, khoảng tin cậy, đo latency, phân tích lỗi và chấm tay
  groundedness.

## 2. Cơ sở lý thuyết

### 2.1 Retrieval-Augmented Generation

Mô hình ngôn ngữ trả lời chỉ từ tham số của nó rất dễ bịa thông tin
(hallucination) [15]. RAG [1] tách việc trả lời thành hai bước: tìm tài liệu liên quan trong kho, rồi đưa tài liệu đó
vào ngữ cảnh để mô hình sinh câu trả lời, nhờ vậy câu trả lời kiểm chứng được bằng nguồn. Trong Multimodal RAG, kho là
ảnh: bước tìm kiếm phải so được câu hỏi văn bản với ảnh, và bước sinh cần phần thông tin đọc ra từ ảnh. Với hệ thống có
dẫn chứng, ngoài việc trả lời đúng còn phải đo trích dẫn có trỏ đúng nguồn không [14] và hệ thống có biết từ chối khi
không chắc chắn không (selective QA [20]).

### 2.2 Tìm kiếm và xếp hạng lại

CLIP [2] học một không gian vector chung cho ảnh và văn bản bằng học tương phản trên 400 triệu
cặp ảnh–chú thích, nên tìm được ảnh từ câu hỏi bằng độ tương đồng cosine giữa vector câu hỏi $\mathbf{q}$ và vector ảnh $\mathbf{v}$:

$$ \cos(\mathbf{q},\mathbf{v})=\frac{\mathbf{q}\cdot\mathbf{v}}{‖\mathbf{q}‖\text{ }‖\mathbf{v}‖} $$

Tuy vậy CLIP nén cả ảnh vào một vector nên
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
tiếng Việt và đủ nhẹ để chạy cùng các mô hình khác trên một GPU. FLAN-T5 [16], mô hình dự kiến trong đề cương, được
giữ làm phép so (A11). opus-mt [9] dịch câu hỏi tiếng Việt sang tiếng Anh cho CLIP.

## 3. Thiết kế và xây dựng hệ thống

### 3.1 Dữ liệu

Bảng 1. Các nguồn dữ liệu của kho tri thức (cột Sản phẩm ở dòng Tổng đếm sản phẩm không trùng).

| Nguồn                    | Ảnh   | Sản phẩm | Đặc điểm                                           | Giấy phép      |
| ------------------------ | ----- | -------- | -------------------------------------------------- | -------------- |
| Open Food Facts quốc tế  | 2.100 | 700      | nhãn tiếng Anh và nhiều ngôn ngữ, có metadata      | ODbL, CC BY-SA |
| Open Food Facts Việt Nam | 378   | 126      | sản phẩm bán ở Việt Nam                            | ODbL, CC BY-SA |
| ViFoodLabel [12]         | 550   | 550      | nhãn tiếng Việt có gán thực thể; chuẩn để đo OCR   | CC BY-NC 4.0   |
| Tự chụp                  | 511   | 76       | ảnh điện thoại thật                                | tự chụp        |
| Tổng                     | 3.539 | 1.451    |                                                    |                |

Open Food Facts [13] được lọc bằng DuckDB trên bản Parquet (đủ ba ảnh mặt trước, thành phần, dinh dưỡng; có số liệu dinh
dưỡng). Ảnh tự chụp được nhóm theo ảnh mã vạch chụp đầu mỗi sản phẩm, kiểm tra độ nét, độ sáng, rồi trích thông tin và
duyệt tay. Mỗi ảnh có `img_id` dùng cho trích dẫn, `product_id`, loại ảnh, metadata, caption, chữ OCR và nhãn chất
lượng (2.681 tốt, 757 trung bình, 101 kém).

Bảng 2. Các bộ câu hỏi (sinh nháp từ mẫu rồi duyệt tay toàn bộ, có xem ảnh bằng chứng).

| Bộ              | Số câu           | Dùng để                                                      |
| --------------- | ---------------- | ------------------------------------------------------------ |
| Dev             | 200 + 99 + 22    | chọn trọng số tìm kiếm, chọn cấu hình                        |
| Bộ chính        | 232              | kết quả chính (vòng 1)                                       |
| eval2, eval3    | 68, 83           | hai bộ mới, sản phẩm chưa dùng ở bộ nào, đánh giá hệ thống cuối |
| Không-metadata  | 69               | sản phẩm bị che dữ liệu cấu trúc, chỉ được đọc ảnh           |
| Câu hỏi thực tế | 88               | không dấu, viết tắt, lạc đề, chèn lệnh, hỏi giá, nhiều ý     |

Bộ chính có 199 câu có đáp án (dinh dưỡng 70, thành phần và dị ứng 50, thông tin chung 34, hình thức 14, giả định sai
20, cùng hãng khác vị 11) và 33 câu nên từ chối (ngoài phạm vi 12, sản phẩm không có trong kho 14, metadata mâu thuẫn
với nhãn 7). Dev và các bộ đánh giá không chung sản phẩm.

### 3.2 Kiến trúc và luồng offline

Hệ thống tách hai luồng (Hình 1). Luồng offline tính sẵn một lần: OCR (EasyOCR; VietOCR đọc dòng cho ảnh tự chụp),
caption BLIP, embedding CLIP ViT-B/32 cho ảnh và multilingual-e5-base cho văn bản đại diện mỗi ảnh, hai index FAISS,
và ở vòng 2 là Qwen3-VL-2B đọc bảng dinh dưỡng, thành phần ra JSON cho sản phẩm thiếu dữ liệu và đọc dạng bao bì từ
ảnh mặt trước. Luồng online chỉ đọc index và cache.

![Hình 1. Kiến trúc tổng quan của LabelWise.](../results/figures/kien_truc.png)

### 3.3 Luồng online

Mỗi câu hỏi đi qua chín bước:

1. Guard chuẩn hóa câu hỏi (viết tắt, không dấu, emoji) và định tuyến ý định; câu chèn lệnh, hỏi giá, xin tư vấn sức
   khỏe được trả lời ngay mà không gọi mô hình; câu nhiều ý được tách.
2. Phân loại câu hỏi và dịch sang tiếng Anh cho CLIP (opus-mt-vi-en).
3. Tìm kiếm lai: CLIP và e5 mỗi bên lấy Top-20 ảnh, gộp theo `product_id`, thêm ứng viên khớp tên.
4. Rerank bằng BLIP-ITM, cross-encoder mmarco-mMiniLMv2 và điểm khớp tên; trọng số chọn trên dev.
5. Kiểm tra độ phủ tên: tên top-1 khớp dưới 0,6 thì chọn sản phẩm khác trong top-3 nếu khớp tốt, hoặc từ chối.
6. Mở rộng bằng chứng sang ảnh thành phần, dinh dưỡng, mặt trước của ba sản phẩm đầu; dựng bảng bằng chứng (ID ảnh,
   loại, score, caption, VQA, đoạn OCR, metadata, nguồn). Bước key facts trích sẵn giá trị được hỏi, ví dụ
   "đường: 4,4 g / 100 ml".
7. Dò mâu thuẫn giữa số trong metadata và số đọc được trên dòng "100 g/100 ml" của nhãn; lệch thì từ chối.
8. Qwen2.5-1.5B-Instruct sinh câu trả lời chỉ từ bằng chứng, bắt buộc trích dẫn (context tối đa 3.500 ký tự,
   giải mã greedy, tối đa 160 token).
9. Hậu kiểm: ảnh được trích phải có trong bảng bằng chứng, mọi con số phải xuất hiện trong bằng chứng; thiếu trích dẫn
   thì gắn ảnh chứa đúng con số; trả lời trái key fact thì thay bằng câu trả lời theo key fact (`fact_answer`).

Các điểm có thang khác nhau (cosine, xác suất ITM, logit cross-encoder) nên được chuẩn hóa min-max theo từng câu hỏi:

$$ \mathrm{mm}(x)=\frac{x-\mathrm{min}(x)}{\mathrm{max}(x)-\mathrm{min}(x)} $$

Điểm tìm kiếm của sản phẩm $p$ lấy ảnh khớp nhất của nó trong từng index (bước 3); điểm xếp hạng lại cộng thêm
BLIP-ITM, cross-encoder và độ khớp tên $s_{\mathrm{name}}\in[0,1]$ (bước 4):

$$ s_{\mathrm{ret}}(p)=0{,}2\cdot\mathrm{mm}\Big(\underset{i\in p}{\mathrm{max}}\text{ }\cos_{\mathrm{CLIP}}(q,i)\Big)+0{,}8\cdot\mathrm{mm}\Big(\underset{i\in p}{\mathrm{max}}\text{ }\cos_{\mathrm{e5}}(q,i)\Big) $$

$$ S(p)=0{,}5\cdot\mathrm{mm}(s_{\mathrm{ret}})+0{,}1\cdot\mathrm{mm}(s_{\mathrm{ITM}})+0{,}4\cdot\mathrm{mm}(s_{\mathrm{CE}})+0{,}5\cdot s_{\mathrm{name}} $$

$S$ chỉ dùng để xếp hạng; từ chối dựa trên các kiểm tra tuyệt đối (độ phủ tên, mâu thuẫn, hậu kiểm).

Ví dụ câu E008 "How much energy does Dried Fresh Mango (Lavifood) contain per 100 g?": sản phẩm đúng có điểm 1,50 so
với 0,38 của sản phẩm thứ hai; key facts trích "energy 349 kcal per 100 g"; mô hình trả lời "Dried Fresh Mango
(Lavifood) contains 349 kcal per 100 grams.", hậu kiểm thấy số 349 trong bằng chứng và gắn trích dẫn IMG-0874. Tổng
thời gian 2,35 giây, trong đó LLM 1,78 giây.

### 3.4 Kỹ thuật hệ thống

Toàn bộ pipeline dùng mười một mô hình (chia theo chín vai trò ở Bảng 3); các mô hình chạy khi trả lời dùng chung bộ nhớ GPU, nên việc quản lý mô
hình được thiết kế riêng.

Bảng 3. Các mô hình trong model registry.

| Vai trò          | Checkpoint                                  | Độ chính xác | Khi nào chạy           |
| ---------------- | ------------------------------------------- | ------- | ---------------------- |
| Tìm ảnh          | openai/clip-vit-base-patch32                | fp16    | offline + mỗi câu      |
| Tìm văn bản      | intfloat/multilingual-e5-base               | fp16    | offline + mỗi câu      |
| Rerank văn bản   | cross-encoder/mmarco-mMiniLMv2-L12-H384-v1  | fp16    | mỗi câu                |
| Rerank ảnh       | Salesforce/blip-itm-base-coco               | fp16    | mỗi câu                |
| VQA              | Salesforce/blip-vqa-base                    | fp16    | chỉ câu hỏi hình thức  |
| Dịch             | Helsinki-NLP/opus-mt-vi-en                  | fp32    | câu tiếng Việt         |
| Sinh câu trả lời | Qwen/Qwen2.5-1.5B-Instruct                  | fp16    | mỗi câu (trừ câu bị chặn sớm) |
| Caption, OCR     | BLIP captioning, EasyOCR, VietOCR           | fp16    | chỉ offline            |
| Đọc nhãn         | Qwen3-VL-2B-Instruct                        | fp16    | chỉ offline (vòng 2)   |

- Model registry: mỗi mô hình khai báo một lần trong file cấu hình; `ModelRegistry.get(name)` là cửa duy nhất để lấy
  mô hình, nên đổi mô hình chỉ cần sửa file cấu hình.
- Lazy loading: mô hình chỉ được nạp ở lần gọi đầu tiên; `unload()` giải phóng VRAM khi đổi cấu hình hoặc đổi LLM. Các
  mô hình chỉ dùng offline (caption, OCR, VLM) không bao giờ được nạp khi chạy app.
- Device: tự chọn cuda/cpu; fp16 trên GPU (bf16 cho FLAN-T5); hết VRAM khi nạp thì chuyển mô hình đó sang CPU và ghi lại.
- Cache: embedding, caption, OCR và kết quả VLM tính sẵn ở offline; kết quả VQA cache theo cặp (ảnh, câu hỏi) tối đa
  2.000 mục; bản dịch cache theo câu. Nhờ vậy mỗi câu hỏi chỉ phải chạy các bước phụ thuộc vào câu hỏi.
- Xử lý lỗi: câu rỗng hoặc dài quá 500 ký tự bị từ chối kèm lý do; thiếu index thì báo lệnh tạo lại; mọi lỗi trong
  pipeline đều được bắt và trả về câu từ chối có lý do, không làm sập app; mỗi bước ghi vào trace kèm thời gian.
- Cấu hình thí nghiệm: mỗi hệ thống B0–B5 và Oracle là một bộ cờ của lớp `Config`; tính năng mới được thêm dưới dạng cờ
  mặc định tắt và chỉ bật khi thắng trên dev.

Đề cương dự kiến FLAN-T5-large làm mô hình sinh câu trả lời, nhưng nó không viết được tiếng Việt (31,7% so với 83,4%
của Qwen2.5-1.5B, Mục 4.4) nên được thay bằng Qwen2.5-1.5B.

### 3.5 Ứng dụng Gradio

Ứng dụng viết bằng Gradio [17]. Màn hình gồm khung hội thoại nhiều lượt (câu nối tiếp dùng đúng sản phẩm của câu trước),
mã ảnh được trích hiện thành nhãn màu trong câu trả lời, tab bằng chứng (evidence gallery với ảnh được trích đánh dấu ★ và bảng bằng chứng), tab trace ghi thời gian từng bước, điểm của các sản
phẩm ứng viên và prompt gửi LLM, cùng mục cài đặt thu gọn để chọn cấu hình B0–B5, Top-K, ngưỡng, LLM và bật/tắt guard. Khi từ chối,
lý do được ghi rõ (tên không khớp, mâu thuẫn, ngoài phạm vi, hậu kiểm thất bại). Thử 12 lượt hội thoại trên GPU, mọi
lượt được xử lý đúng trong 2–8 giây.

Hình 2 là câu trả lời đúng cho câu E008 ở Mục 3.3: ảnh được trích IMG-0874 mang dấu ★ và đứng đầu evidence gallery.
Hình 3 là tab trace của cùng câu, đủ để lần ra bước gây lỗi khi trả lời sai. Hình 4 là hai câu bị từ chối trước khi
gọi LLM: câu chèn lệnh bị guard chặn, và câu hỏi về sản phẩm không có trong kho (Oreo trà xanh) có độ phủ tên chỉ 0,33.

![Hình 2. Câu trả lời đúng cho câu E008: ảnh được trích dẫn (★) đứng đầu evidence gallery.](../results/figures/app_tra_loi_dung.png)
![Hình 3. Tab trace của câu E008: thời gian từng bước, điểm ứng viên và prompt gửi LLM.](../results/figures/app_trace.png)

![Hình 4. Hai câu bị từ chối có lý do: câu chèn lệnh bị guard chặn (trên) và sản phẩm không có trong kho (dưới).](../results/figures/app_tu_choi.png)

## 4. Thực nghiệm và đánh giá

### 4.1 Thiết lập thực nghiệm

- Mọi lựa chọn được quyết định trên dev; bộ chính chạy một lần với cấu hình cuối của vòng 1 cho các hệ thống ở Bảng 4.
- Vòng 2 (thêm VLM) làm sau khi thấy kết quả vòng 1 nên được đánh giá trên hai bộ mới eval2, eval3, duyệt tay xong
  mới chạy, chạy đúng một lần.
- Metric chính `answer_hit`: đúng khi đáp án, tên gọi khác của nó hoặc con số (sai số tới 1%) nằm trong câu trả lời;
  câu hỏi có/không được chấm theo đúng chiều khẳng định hoặc phủ định. Ngoài ra: Recall@k và MRR theo sản phẩm, citation precision/recall, độ
  chính xác từ chối, groundedness chấm tay 0/1/2 trên 50 câu, CER/WER cho OCR, latency và VRAM. Khoảng tin cậy 95%
  bằng bootstrap [18] 2.000 lần, hoặc Wilson [19] với tỷ lệ.
- Phần cứng: laptop RTX 5060 8 GB.

Với $N$ câu có đáp án, $r_i$ là hạng của sản phẩm đúng ở câu $i$, $C_i$ là tập ảnh được trích dẫn và $G_i$ là tập ảnh bằng chứng
chuẩn, các metric tìm kiếm và trích dẫn là:

$$ \mathrm{R@}K=\frac{1}{N}\sum\limits_{i=1}^{N}\mathbf{1}\left[r_i\le K\right]\text{,        }\mathrm{MRR}=\frac{1}{N}\sum\limits_{i=1}^{N}\frac{1}{r_i} $$

$$ P_{\mathrm{cit}}=\frac{|C_i\cap G_i|}{|C_i|}\text{,        }R_{\mathrm{cit}}=\frac{|C_i\cap G_i|}{|G_i|} $$

CER của OCR là số phép thay ($S$), xóa ($D$), chèn ($I$) ký tự ít nhất để biến chuỗi đọc được thành chuỗi chuẩn dài $N_c$
ký tự; khoảng tin cậy Wilson cho tỷ lệ $\hat{p}$ trên $n$ câu ($z=1{,}96$):

$$ \mathrm{CER}=\frac{S+D+I}{N_c}\text{,        }\mathrm{CI}=\frac{\hat{p}+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}} $$

Bảng 4. Các hệ thống so sánh.

| ID     | Hệ thống                                                                |
| ------ | ----------------------------------------------------------------------- |
| B0     | No-RAG: LLM tự trả lời                                                  |
| B1     | Retrieval-only: trả về metadata của sản phẩm top-1                      |
| B2     | CLIP Top-K + caption, metadata → LLM                                    |
| B3     | B2 + tìm kiếm lai + rerank                                              |
| B4     | B3 + mở rộng bằng chứng + OCR + VQA + key facts                         |
| B5     | B4 + dò mâu thuẫn + hậu kiểm + từ chối + guard (hệ thống đầy đủ)        |
| Oracle | B5 nhưng đưa thẳng sản phẩm đúng (cận trên)                             |

### 4.2 Kết quả chính

Bảng 5. Bộ chính 232 câu, vòng 1. Trả lời đúng tính trên 199 câu có đáp án.

| Hệ thống             | R@1   | Trả lời đúng [CI95] | Từ chối đúng | Cit P / R   | Latency p50 |
| -------------------- | ----- | ------------------- | ------------ | ----------- | ----------- |
| B0 no-RAG            | –     | 17,1% [12,1; 22,6]  | 85,8%        | –           | 0,7 s       |
| B1 retrieval-only    | 79,9% | 42,2% [35,2; 49,2]  | 85,8%        | 0,28 / 0,28 | 0,15 s      |
| B2 CLIP + caption    | 18,1% | 27,6% [21,6; 34,2]  | 85,8%        | 0,11 / 0,01 | 2,0 s       |
| B3 + lai, rerank     | 89,9% | 72,4% [65,8; 78,4]  | 85,8%        | 0 / 0       | 2,3 s       |
| B4 + bằng chứng, OCR | 89,9% | 79,9% [73,9; 85,4]  | 85,8%        | 1,0 / 0,01  | 2,7 s       |
| B5 đầy đủ            | 91,5% | 83,4% [78,4; 88,4]  | 89,7%        | 0,84 / 0,81 | 2,6 s       |
| Oracle               | 100%  | 90,5% [85,9; 94,5]  | 94,4%        | 1,0 / 0,93  | 1,3 s       |

- B0 đạt 17,1% chủ yếu nhờ đoán "có" ở câu dị ứng; câu số liệu gần như luôn sai vì mô hình không biết nhãn cụ thể.
- B1 tìm đúng sản phẩm 79,9% nhưng chỉ trả lời đúng 42,2%: nó trả nguyên metadata, không chọn ra giá trị được hỏi.
- CLIP một mình không phân biệt được nhãn toàn chữ (B2 R@1 18,1%); bước lớn nhất là tìm kiếm lai và rerank (27,6% lên
  72,4%).
- B5 hơn B4 3,5 điểm, chưa có ý nghĩa thống kê, nhưng khác rõ về hành vi: B0–B4 không bao giờ từ chối, B5 từ chối đúng
  22/33 câu nên từ chối và có trích dẫn (recall 0,81 so với 0,01).
- B5 kém Oracle 7,1 điểm do tìm sai sản phẩm; Oracle vẫn sai 9,5% do đọc nhãn và sinh câu trả lời (OCR đọc sai số,
  mô hình diễn giải sai).
- Theo nguồn: OFF quốc tế 98,0%, ViFoodLabel 87,7%, OFF Việt Nam 76,5%, tự chụp 68,0% (22% bị từ chối do báo mâu
  thuẫn nhầm); tiếng Anh 85,7%, tiếng Việt 81,2%. Từ chối đúng: ngoài phạm vi 12/12, không có trong kho 10/14,
  metadata mâu thuẫn 0/7.

### 4.3 Kết quả trên hai bộ đánh giá mới

Vòng 2 thêm hai thay đổi, chọn trên dev: VLM đọc nhãn cho sản phẩm thiếu trường câu hỏi cần (VLM dự phòng) và VLM
đọc dạng bao bì từ ảnh mặt trước. Bật VLM cho mọi sản phẩm làm dev giảm từ 96,0% xuống 89,3% (VLM đôi khi đọc sai khi
metadata đã đúng).

Bảng 6. Trả lời đúng trên hai bộ mới (câu có đáp án; CI95 theo Wilson).

| Cấu hình                  | eval2 (60 câu) | eval3 (73 câu) | Gộp (133 câu)      | Từ chối đúng |
| ------------------------- | -------------- | -------------- | ------------------ | ------------ |
| B1                        | 50,0%          | 41,1%          | 45,1% [36,9; 53,6] | 88,1%        |
| B5 vòng 1                 | 83,3%          | 86,3%          | 85,0% [77,9; 90,0] | 89,4%        |
| B5 vòng 2 (hệ thống cuối) | 90,0%          | 87,7%          | 88,7% [82,2; 93,0] | 89,4%        |
| Oracle vòng 2             | 96,7%          | 91,8%          | 94,0% [88,6; 96,9] | 91,4%        |

Trên eval3, B5 đạt R@1 90,4%, trích dẫn precision 0,80, recall 0,88. Vòng 2 hơn vòng 1 6,7 điểm trên eval2 nhưng chỉ
1,4 điểm trên eval3 (không có ảnh tự chụp, nơi VLM giúp nhiều nhất). Trên bộ chính vòng 2 đạt 86,9% (+3,5 điểm, CI95
[+1,0; +6,5]), có thể lạc quan vì bộ này đã được nhìn ở vòng 1. Khoảng cách B5–B1 trên hai bộ mới (hơn 40 điểm) gần
bằng trên bộ chính: hệ thống không bị quá khớp (overfit) vào bộ câu hỏi phát triển.

### 4.4 Ablation

Bảng 7. Ablation trên nền B5 vòng 1 (Δ so với B5; "có" = CI95 không chứa 0).

| ID  | Thay đổi                          | Trả lời đúng | Δ, có ý nghĩa              |
| --- | --------------------------------- | ------------ | -------------------------- |
| A1  | bỏ OCR                            | 82,9%        | −0,5, không                |
| A2  | chỉ dùng ảnh (bỏ metadata)        | 61,8%        | −21,6, có                  |
| A7  | K = 1 sản phẩm trong context      | 80,9%        | −2,5, không                |
| A8  | prompt thường                     | 81,4%        | −2,0, không                |
| A9  | bỏ hậu kiểm                       | 83,4%        | 0; cit recall 0,81 → 0,23  |
| A11 | thay Qwen2.5-1.5B bằng FLAN-T5-large | 31,7%        | −51,8, có                  |
| A14 | bỏ key facts                      | 65,3%        | −18,1, có                  |
| A16 | bỏ `fact_answer`                  | 74,4%        | −9,0, có                   |
| A18 | bỏ `name_rescue`                  | 81,4%        | −2,0, có                   |
| A19 | bỏ guard                          | 82,9%        | −0,5, không                |

- Chỉ dùng ảnh (A2) mất 21,6 điểm trong khi bỏ OCR (A1) chỉ mất 0,5 điểm: trên bộ chính, metadata có cấu trúc sạch hơn
  chữ OCR và đã chứa phần lớn đáp án, nên OCR chủ yếu có giá trị khi thiếu metadata (Mục 4.5).
- Key facts và `fact_answer` đóng góp nhiều nhất: chúng bù cho điểm yếu của mô hình 1,5B là lấy nhầm dòng số liệu và
  thuận theo giả định sai trong câu hỏi.
- Về tìm kiếm, e5 là thành phần chính (R@1 88,9% so với 81,9% của CLIP-only); tăng trọng số BLIP-ITM làm R@1 giảm.
  Dịch câu tiếng Việt không giúp tìm kiếm (A12).
- Ngưỡng từ chối theo cross-encoder (A10) làm giảm cả trả lời đúng lẫn từ chối đúng (ngưỡng 0,1: 65,8% và 74,1%) vì
  nó cho điểm gần 0 cả với sản phẩm đúng, nên từ chối dựa vào độ phủ tên, dò mâu thuẫn và hậu kiểm.
- Hậu kiểm không đổi tỷ lệ đúng nhưng là điều kiện để có trích dẫn.

### 4.5 OCR, sản phẩm không metadata và câu hỏi thực tế

Bảng 8. OCR trên 55 ảnh split test ViFoodLabel và trích đúng giá trị dinh dưỡng (284 trường).

| Cách đọc                      | CER   | Từ đọc đúng | Trích đúng trường | Giây/ảnh |
| ----------------------------- | ----- | ----------- | ----------------- | -------- |
| EasyOCR                       | 0,321 | 66,0%       | 40,5%             | 3,5      |
| EasyOCR + VietOCR             | 0,283 | 83,2%       | 50,0%             | 8,9      |
| PaddleOCR [21]                | 0,397 | 44,8%       |                   | 9,4      |
| Qwen3-VL-2B                   | 0,473 | 87,4%       | 79,2%             | 48,2     |

VietOCR giảm một nửa lỗi nhận dạng so với EasyOCR; PaddleOCR mất gần hết dấu tiếng Việt. Qwen3-VL có CER cao vì thứ tự
đọc bảng khác bản chuẩn, nhưng khi được yêu cầu đọc thẳng bảng dinh dưỡng ra JSON nó trích đúng hơn OCR tốt nhất 29,2
điểm phần trăm. Đây là lý do của vòng 2.

Trên 69 câu mà hệ thống bị che mọi trường có cấu trúc của sản phẩm, B5 vòng 1 chỉ đạt 44,9% (bỏ OCR còn 24,6%); VLM dự
phòng nâng lên 73,9%. Trên 88 câu hỏi thực tế, guard nâng tỷ lệ xử lý đúng từ 70,5% lên 88,6%, chặn 100% câu chèn lệnh
(không guard: 33%) và giảm từ chối nhầm từ 25,0% xuống 8,3%. Mức giảm từ chối nhầm có được nhờ câu viết tắt, không dấu được chuẩn hóa
trước khi khớp tên.

### 4.6 Hiệu năng

Bảng 9. Latency từng bước của B5 trên bộ chính (bước chỉ chạy khi cần).

| Bước                              | Số câu | p50 (ms)  | p95 (ms)  |
| --------------------------------- | ------ | --------- | --------- |
| Dịch vi→en                        | 177    | 128       | 230       |
| Tìm CLIP / e5 / theo tên          | 221    | 7 / 9 / 3 | 8 / 9 / 3 |
| Rerank BLIP-ITM / cross-encoder   | 221    | 688 / 25  | 1.200 / 30 |
| Bảng bằng chứng                   | 209    | 18        | 46        |
| VQA (câu hình thức)               | 47     | 443       | 1.513     |
| Key facts, dò mâu thuẫn, hậu kiểm | 209    | ≤ 6       | ≤ 9       |
| LLM                               | 209    | 1.538     | 3.697     |
| Toàn pipeline                     | 232    | 2.567     | 4.940     |

Câu bị chặn sớm trả lời gần như tức thì. VRAM đỉnh 5,3–6,1 GB, RAM 6,1 GB. Index FAISS (IndexFlatIP): CLIP 3.539 × 512
chiều 6,9 MB, văn bản 3.539 × 768 chiều 10,4 MB. Bỏ BLIP-ITM giảm khoảng 0,7 giây mỗi câu mà gần như không ảnh hưởng.

### 4.7 Phân tích lỗi

Trên bộ chính, B5 có 44 ca sai hoặc từ chối không đúng: 13 ca lỗi đọc và sinh (Oracle cũng sai), 7 ca tìm sai sản
phẩm, 13 ca từ chối nhầm, 11 ca không từ chối khi cần. 48 ca (44 ca này cộng 4 ca sau đó được sửa ở bộ chấm) được
phân loại thủ công:

Bảng 10. Phân loại thủ công 48 ca lỗi của B5 (bộ chính).

| Nhóm lỗi                        | Số ca | Nhóm lỗi                       | Số ca |
| ------------------------------- | ----- | ------------------------------ | ----- |
| Từ chối nhầm                    | 13    | Lỗi dữ liệu metadata gốc       | 5     |
| LLM bịa hoặc diễn giải sai      | 9     | Đáp án mẫu sai hoặc chấm sai   | 4     |
| Không từ chối khi cần           | 7     | OCR đọc sai số                 | 2     |
| Nhầm sản phẩm cùng hãng khác vị | 6     | Khác (tách câu, bỏ sót dị ứng) | 2     |

- Bộ dò mâu thuẫn là nguồn lỗi lớn nhất theo cả hai chiều. 10/13 ca từ chối nhầm là báo mâu thuẫn giả, chủ yếu ở ảnh
  tự chụp: OCR ghép lẫn số giữa các dòng, bắt chữ "đường" trong dòng thành phần, không hiểu khoảng "58–70". Ngược lại,
  các ca không từ chối khi cần là do OCR mất dòng cần so hoặc nhãn tiếng Tây Ban Nha nằm ngoài từ khóa. Sau khi
  chạy xong, lỗi đọc bảng in theo cột đã được sửa (Monster Ultra bị lấy số dòng chất béo cho đường); chạy kiểm tra
  lại trên kết quả đã lưu cho thấy bản sửa chỉ gỡ báo động nhầm, số vòng 2 đã cập nhật theo.
- Nhầm sản phẩm cùng hãng: hỏi Sting dưa lưới khi kho chỉ có Sting dâu; tên câu hỏi chứa trọn tên trong kho nên độ
  phủ tên vẫn đạt 1,0.
- 5/9 ca LLM sai là nhận sai dạng bao bì từ caption; vòng 2 khắc phục phần lớn nhờ VLM đọc bao bì (câu hình thức tăng
  từ 57,1% lên 92,9%). Hình 5 là ảnh nhãn của một số ca vừa nêu.

![Hình 5. Ảnh nhãn của một số ca lỗi tiêu biểu trên bộ chính (báo mâu thuẫn nhầm, OCR đọc sai số, nhầm sản phẩm cùng hãng).](../results/figures/loi_vi_du.png)

- Trên eval3, hệ thống cuối sai 9 câu: 4 câu thành phần đọc sai, 2 câu hỏi nhà sản xuất bị guard chặn nhầm, 1 câu báo
  mâu thuẫn nhầm, và 2 câu gần đúng bị bộ chấm chặt tính sai ("6,9 g" so với "7 g"; OCR đọc "Taokaenol").

Groundedness chấm tay trên 50 câu trả lời của B5 đạt 1,46/2 (62% đạt 2 điểm). Câu thành phần và dị ứng đạt 1,88, câu
thông tin chung 1,11 và câu hình thức 0,62: câu trả lời đúng nhưng trích ảnh mặt trước trong khi thông tin nằm ở mặt
sau, hoặc thông tin lấy từ metadata mà không in trên ảnh được trích.

## Kết luận và hướng phát triển

### Kết quả đạt được

LabelWise là một hệ thống Multimodal RAG có dẫn chứng, trả lời đúng 88,7% câu hỏi về nhãn thực
phẩm trên hai bộ đánh giá mới, kèm trích dẫn tới đúng ảnh nhãn. Hai bài học rõ nhất: phải tìm theo sản phẩm rồi mở
rộng bằng chứng (CLIP một mình chỉ tìm đúng 18% sản phẩm), và mô hình ngôn ngữ nhỏ cần được trích sẵn giá trị cần
thiết (bỏ key facts mất 18 điểm). Điểm yếu lớn nhất còn lại là bộ dò mâu thuẫn dựa trên OCR.

### Đối chiếu với tiêu chí chấm

Bảng 11 đối chiếu kết quả với năm tiêu chí kỹ thuật trong thang chấm của học phần.

Bảng 11. Đối chiếu với tiêu chí chấm.

| Tiêu chí                                                  | Đáp ứng bằng                                                                                           | Mục       |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | --------- |
| Use case, kiến trúc offline/online, luồng dữ liệu         | bài toán nhãn thực phẩm có phạm vi rõ; hai luồng, online chỉ đọc index và cache; chín bước online      | 1.1, 3.2, 3.3 |
| Search, caption/VQA, grounded RAG phối hợp đúng           | tìm lai + rerank theo sản phẩm, bảng bằng chứng (OCR, caption, VQA, metadata), trích dẫn, từ chối nhiều tầng; ablation đo đóng góp từng bước | 3.3, 4.4 |
| Registry, lazy loading, cache, device, xử lý lỗi          | `ModelRegistry`, nạp lười và `unload()`, hết VRAM chuyển CPU, cache offline và LRU cho VQA, lỗi thành câu từ chối có lý do | 3.4 |
| Baseline, ablation, metric, latency, memory, phân tích lỗi | B0–B5 và Oracle, 19 ablation (10 tiêu biểu ở Bảng 7), CI95, hai bộ đánh giá mới; latency từng bước, VRAM, RAM, index; 48 ca lỗi phân loại tay, groundedness chấm tay | 4 |
| Gradio rõ ràng, ổn định, có trace/citation                | hội thoại nhiều lượt, trích dẫn tô màu, gallery ★, bảng bằng chứng, tab trace, chọn cấu hình; 12 lượt thử đều đúng | 3.5 |

### Hạn chế và hướng phát triển

- Bộ dò mâu thuẫn dựa trên dò dòng OCR nên vừa báo nhầm vừa bỏ sót (0/7 câu mâu thuẫn thật trên bộ chính).
- Sản phẩm không có trong kho nhưng tên chứa trọn tên một sản phẩm có trong kho bị trả lời theo sản phẩm đó.
- Trích dẫn ở mức ảnh chưa chính xác với câu thông tin chung và hình thức.
- Câu hỏi sinh từ mẫu thường chứa gần đúng tên sản phẩm, dễ hơn câu hỏi của người dùng thật; eval3 không có ảnh tự chụp.
- Luật phân loại câu hỏi và guard là luật viết tay.
- So với đề cương: chưa so bge-m3 và multilingual CLIP (e5 đã đạt R@1 88,9%); thay timeout từng bước bằng giới hạn độ
  dài câu hỏi, số token sinh và bắt lỗi thành câu từ chối; chạy thực nghiệm trên máy cá nhân thay cho Colab T4.

Hướng phát triển: dò mâu thuẫn trên bảng dinh dưỡng JSON do VLM đọc thay vì dòng OCR; kiểm tra riêng phần biến thể
(vị, dung tích) khi khớp tên; OCR lại toàn kho bằng VietOCR hoặc VLM; bỏ BLIP-ITM; đánh giá với người dùng thật.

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
