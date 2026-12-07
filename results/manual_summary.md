# Kết quả chấm tay

## Groundedness (50 câu)

Điểm trung bình 1.46/2; tỷ lệ 2 điểm 62%, 0 điểm 16%

| loai                   |   diem |
|:-----------------------|-------:|
| answerable_general     |   1.11 |
| answerable_ingredients |   1.88 |
| answerable_nutrition   |   1.5  |
| answerable_visual      |   0.62 |
| noisy_false_premise    |   1.75 |
| noisy_similar_product  |   2    |


## Phân loại lỗi thủ công (48 ca)

| manual_category             |   so_ca |
|:----------------------------|--------:|
| từ chối nhầm                |      13 |
| LLM bịa / diễn giải sai     |       9 |
| không từ chối khi cần       |       7 |
| khác                        |       6 |
| nhầm SP (cùng hãng khác vị) |       6 |
| đáp án mẫu sai / chấm sai   |       4 |
| OCR đọc sai số/chữ          |       2 |
| bỏ sót chất dị ứng          |       1 |


Đối chiếu với phân loại tự động theo Oracle:

| manual_category             |   không từ chối khi cần |   lỗi retrieval |   lỗi đọc/sinh |   từ chối nhầm |
|:----------------------------|------------------------:|----------------:|---------------:|---------------:|
| LLM bịa / diễn giải sai     |                       0 |               3 |              6 |              0 |
| OCR đọc sai số/chữ          |                       0 |               0 |              2 |              0 |
| bỏ sót chất dị ứng          |                       0 |               1 |              0 |              0 |
| khác                        |                       0 |               1 |              5 |              0 |
| không từ chối khi cần       |                       7 |               0 |              0 |              0 |
| nhầm SP (cùng hãng khác vị) |                       4 |               2 |              0 |              0 |
| từ chối nhầm                |                       0 |               0 |              0 |             13 |
| đáp án mẫu sai / chấm sai   |                       0 |               2 |              2 |              0 |