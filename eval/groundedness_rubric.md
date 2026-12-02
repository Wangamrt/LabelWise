# Thang chấm groundedness và phân loại lỗi (chấm tay)

Áp dụng cho `results/manual_groundedness.xlsx` (50 câu trả lời của B5 vòng 1, chọn ngẫu nhiên theo loại câu, seed 0)
và `results/manual_errors.xlsx` (mọi ca B5 sai, từ chối nhầm hoặc không từ chối khi cần). Tạo file:
`python -m src.eval.make_manual_sheets`; tổng hợp: `python -m src.eval.make_manual_sheets summarize`.

## Groundedness (đề cương mục 4)

Chấm theo bằng chứng, không theo đáp án mẫu. Người chấm xem ảnh được trích dẫn (cột `anh_1`, `anh_2`).

| Điểm | Khi nào |
|---|---|
| 2 | Mọi khẳng định trong câu trả lời đều thấy được trong ảnh hoặc bằng chứng được trích dẫn |
| 1 | Đúng một phần, hoặc có phần không được trích dẫn (vd thông tin lấy từ metadata mà ảnh không in) |
| 0 | Có khẳng định không có trong bằng chứng (bịa), hoặc trích dẫn sai ảnh |

Một câu trả lời đúng với đáp án mẫu nhưng không có căn cứ trong ảnh được trích vẫn chỉ được 0 hoặc 1.

## Nhóm lỗi (đề cương mục 5.3)

| Nhóm | Ví dụ |
|---|---|
| OCR đọc sai số/chữ | "140 g" đọc thành "1409" |
| Nhầm SP cùng hãng khác vị | hỏi Sting dưa lưới, trả lời theo Sting dâu |
| Nhầm SP khác | top-1 là sản phẩm khác hãng |
| Nhầm đơn vị / khẩu phần | số theo khẩu phần trả lời như số trên 100 g |
| Bỏ sót chất dị ứng | nhãn ghi "lúa mì, đậu nành, sữa", câu trả lời thiếu "sữa" |
| LLM bịa / diễn giải sai | khẳng định không có trong bằng chứng |
| LLM thuận theo giả định sai | "Có, không chứa gluten" với sản phẩm có lúa mì |
| Từ chối nhầm | báo mâu thuẫn giả, tên không khớp dù đúng sản phẩm |
| Không từ chối khi cần | metadata lệch nhãn nhưng bộ dò không phát hiện |
| Đáp án mẫu sai / chấm sai | câu trả lời đúng nhưng bộ chấm tự động không nhận |
| Khác | ghi rõ ở cột `ghi_chu` (vd lỗi dữ liệu metadata gốc) |
