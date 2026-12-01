# Kết quả LabelWise (tự sinh bởi src/eval/report.py)

## 1. So sánh OCR trên ViFoodLabel (split test, 55 ảnh, 16.155 từ)

**Cả dây chuyền** (tự tìm chữ + đọc):

| system          |   CER |   CER_nocase |   word_R |   word_P |   word_R_nd |   sec_per_img |
|:----------------|------:|-------------:|---------:|---------:|------------:|--------------:|
| easyocr         | 0.321 |        0.315 |    0.66  |    0.68  |       0.768 |         3.505 |
| easyocr_vietocr | 0.283 |        0.274 |    0.832 |    0.815 |       0.889 |         8.851 |
| paddle          | 0.397 |        0.391 |    0.448 |    0.541 |       0.608 |         9.425 |
| qwen3vl         | 0.473 |        0.462 |    0.874 |    0.79  |       0.914 |        48.203 |


**Chỉ nhận dạng** (cắt theo khung chuẩn):

| system   |   CER |   CER_nocase |   word_acc |   word_acc_nocase |   word_acc_nd |   ms_per_word |
|:---------|------:|-------------:|-----------:|------------------:|--------------:|--------------:|
| easyocr  | 0.168 |        0.157 |      0.583 |             0.599 |         0.691 |         7.693 |
| vietocr  | 0.081 |        0.075 |      0.789 |             0.799 |         0.844 |        12.576 |
| paddle   | 0.169 |        0.165 |      0.464 |             0.469 |         0.767 |        43.246 |


`_nd` = bỏ dấu tiếng Việt; chênh lệch với cột có dấu là phần lỗi chỉ do dấu.


### 1b. O1 – hậu xử lý OCR theo từ điển miền (chọn biến thể trên split dev, báo cáo split test)

| system          | variant                |   CER |   word_R |   word_P |
|:----------------|:-----------------------|------:|---------:|---------:|
| easyocr         | goc                    | 0.321 |    0.66  |    0.68  |
| easyocr         | so                     | 0.321 |    0.661 |    0.681 |
| easyocr         | so+dau                 | 0.313 |    0.716 |    0.738 |
| easyocr         | so+dau+sua1            | 0.312 |    0.726 |    0.749 |
| easyocr         | so+dau+sua1+ngucanh    | 0.305 |    0.762 |    0.785 |
| easyocr         | so+dau+sua1+ngucanh+g9 | 0.305 |    0.764 |    0.787 |
| easyocr         | ...+tu>=3              | 0.304 |    0.763 |    0.787 |
| easyocr         | ...+tu>=4              | 0.304 |    0.761 |    0.785 |
| easyocr_vietocr | goc                    | 0.283 |    0.832 |    0.815 |
| easyocr_vietocr | so                     | 0.283 |    0.832 |    0.815 |
| easyocr_vietocr | so+dau                 | 0.282 |    0.845 |    0.827 |
| easyocr_vietocr | so+dau+sua1            | 0.281 |    0.847 |    0.83  |
| easyocr_vietocr | so+dau+sua1+ngucanh    | 0.276 |    0.874 |    0.856 |
| easyocr_vietocr | so+dau+sua1+ngucanh+g9 | 0.276 |    0.874 |    0.856 |
| easyocr_vietocr | ...+tu>=3              | 0.276 |    0.874 |    0.856 |
| easyocr_vietocr | ...+tu>=4              | 0.276 |    0.873 |    0.855 |


### 1c. Trích đúng giá trị dinh dưỡng (284 trường KIE, split test) — OCR + dò dòng vs VLM đọc ra JSON (O2)

| system                             |   n_fields |   field_acc |
|:-----------------------------------|-----------:|------------:|
| OCR easyocr + dò dòng              |        284 |       0.405 |
| OCR easyocr + O1 + dò dòng         |        284 |       0.419 |
| OCR easyocr_vietocr + dò dòng      |        284 |       0.5   |
| OCR easyocr_vietocr + O1 + dò dòng |        284 |       0.5   |
| OCR qwen3vl + dò dòng              |        284 |       0.704 |
| VLM JSON (Qwen3-VL-2B)             |        284 |       0.792 |

## 2. Bảng kết quả chính (B0–B5, Oracle)

| config   |   n |   R@1 |   R@1_name |   R@5 |   MRR |   R@5_pre |   MRR_pre |    EM |    F1 |   num_acc |   answer_hit |   cit_P |   cit_R |   abst_acc |   abst_P |   abst_R |   lat_p50_ms |   lat_p95_ms |   vram_peak_mb |
|:---------|----:|------:|-----------:|------:|------:|----------:|----------:|------:|------:|----------:|-------------:|--------:|--------:|-----------:|---------:|---------:|-------------:|-------------:|---------------:|
| B0       | 232 | 0     |      0     | 0     | 0     |     0     |     0     | 0     | 0.097 |     0.011 |        0.166 | nan     |   0     |      0.858 |    0     |    0     |       735    |      1412.92 |           2963 |
| B1       | 232 | 0.799 |      0.824 | 0.96  | 0.873 |     0.96  |     0.873 | 0     | 0.135 |     0.652 |        0.422 |   0.276 |   0.276 |      0.858 |    0     |    0     |       146.5  |       259.64 |           4127 |
| B2       | 232 | 0.181 |      0.191 | 0.246 | 0.213 |     0.246 |     0.213 | 0     | 0.069 |     0.169 |        0.276 |   0.111 |   0.005 |      0.858 |    0     |    0     |      2048.45 |      4858.65 |           4409 |
| B3       | 232 | 0.899 |      0.925 | 0.99  | 0.943 |     0.96  |     0.873 | 0.015 | 0.159 |     0.843 |        0.719 |   0     |   0     |      0.858 |    0     |    0     |      2289.95 |      4592.98 |           5161 |
| B4       | 232 | 0.899 |      0.925 | 0.99  | 0.943 |     0.96  |     0.873 | 0.01  | 0.203 |     0.921 |        0.789 |   1     |   0.005 |      0.858 |    0     |    0     |      2689.55 |      5460.9  |           6072 |
| B5       | 232 | 0.915 |      0.94  | 0.985 | 0.948 |     0.955 |     0.868 | 0     | 0.212 |     0.809 |        0.814 |   0.844 |   0.809 |      0.897 |    0.629 |    0.667 |      2566.95 |      4940.01 |           6134 |
| Oracle   | 232 | 1     |      1     | 1     | 1     |     0     |     0     | 0     | 0.232 |     0.955 |        0.894 |   1     |   0.928 |      0.944 |    0.917 |    0.667 |      1297.9  |      3252.11 |           5930 |


`answer_hit` = đáp án (hoặc alias / mọi con số, sai số ≤1%) nằm trong câu trả lời; EM thấp là bình thường vì câu trả lời là câu hoàn chỉnh. cit_P/R so với evidence_ids (ảnh); R@K theo product_id.



**Độ chắc chắn** (bootstrap 2.000 lần theo câu hỏi; bộ chính ~79 câu có đáp án nên mỗi câu ≈ 1,3 điểm %):

| config   |   answer_hit | CI95_answer_hit   |   abst_acc | CI95_abst_acc   |
|:---------|-------------:|:------------------|-----------:|:----------------|
| B0       |        0.166 | [0.116, 0.221]    |      0.858 | [0.810, 0.897]  |
| B1       |        0.422 | [0.352, 0.492]    |      0.858 | [0.810, 0.897]  |
| B2       |        0.276 | [0.216, 0.342]    |      0.858 | [0.810, 0.897]  |
| B3       |        0.719 | [0.653, 0.779]    |      0.858 | [0.810, 0.897]  |
| B4       |        0.789 | [0.729, 0.844]    |      0.858 | [0.810, 0.897]  |
| B5       |        0.814 | [0.759, 0.864]    |      0.897 | [0.853, 0.931]  |
| Oracle   |        0.894 | [0.849, 0.935]    |      0.944 | [0.914, 0.970]  |


**So sánh ghép cặp với B5** (Δ = cấu hình − B5 trên cùng các câu; "có ý nghĩa" = CI 95% không chứa 0). Chênh lệch không có ý nghĩa nên viết là "không khác biệt rõ", không kết luận hơn/kém:

| so_với_B5   |   Δ answer_hit | CI95             | có ý nghĩa   |   Δ abst_acc | có ý nghĩa    |
|:------------|---------------:|:-----------------|:-------------|-------------:|:--------------|
| B0          |         -0.648 | [-0.714, -0.578] | có           |       -0.039 | không         |
| B1          |         -0.392 | [-0.482, -0.312] | có           |       -0.039 | không         |
| B2          |         -0.538 | [-0.608, -0.462] | có           |       -0.039 | không         |
| B3          |         -0.095 | [-0.166, -0.025] | có           |       -0.039 | không         |
| B4          |         -0.025 | [-0.085, +0.030] | không        |       -0.039 | không         |
| Oracle      |          0.08  | [+0.035, +0.126] | có           |        0.047 | có            |


### A10. Quét ngưỡng từ chối (mô phỏng trên lần chạy ngưỡng 0)

|   threshold |   answer_hit |   abst_acc |   abst_P |   abst_R |   answered |
|------------:|-------------:|-----------:|---------:|---------:|-----------:|
|       0     |        0.64  |      0.893 |    0.938 |    0.577 |      0.857 |
|       0.002 |        0.64  |      0.884 |    0.882 |    0.577 |      0.848 |
|       0.005 |        0.628 |      0.875 |    0.833 |    0.577 |      0.839 |
|       0.01  |        0.605 |      0.857 |    0.75  |    0.577 |      0.821 |
|       0.02  |        0.581 |      0.848 |    0.696 |    0.615 |      0.795 |
|       0.05  |        0.57  |      0.848 |    0.667 |    0.692 |      0.759 |
|       0.1   |        0.5   |      0.768 |    0.5   |    0.692 |      0.679 |
|       0.2   |        0.5   |      0.759 |    0.487 |    0.731 |      0.652 |
|       0.3   |        0.477 |      0.696 |    0.413 |    0.731 |      0.589 |
|       0.5   |        0.337 |      0.607 |    0.359 |    0.885 |      0.429 |
|       0.7   |        0.291 |      0.545 |    0.329 |    0.923 |      0.348 |
|       0.9   |        0.163 |      0.42  |    0.276 |    0.923 |      0.223 |


### Chọn trọng số retrieval trên tập dev riêng (200 câu, không trùng bộ đánh giá)

|   w_clip |   w_text |   w_ret |   w_itm |   w_ce |   R@1 |   R@3 |   R@5 |   MRR |
|---------:|---------:|--------:|--------:|-------:|------:|------:|------:|------:|
|      0   |      1   |     0.4 |     0.2 |    0.4 | 0.835 | 0.935 | 0.95  | 0.884 |
|      0.2 |      0.8 |     0.6 |     0   |    0.4 | 0.83  | 0.94  | 0.95  | 0.883 |
|      0   |      1   |     0.5 |     0.1 |    0.4 | 0.835 | 0.925 | 0.94  | 0.883 |
|      0   |      1   |     0.6 |     0   |    0.4 | 0.835 | 0.925 | 0.94  | 0.882 |
|      0.2 |      0.8 |     0.5 |     0.1 |    0.4 | 0.815 | 0.95  | 0.955 | 0.88  |
|      0.3 |      0.7 |     0.6 |     0   |    0.4 | 0.82  | 0.94  | 0.955 | 0.88  |
|      0.3 |      0.7 |     0.5 |     0.1 |    0.4 | 0.815 | 0.945 | 0.96  | 0.878 |
|      0.2 |      0.8 |     0.4 |     0.2 |    0.4 | 0.805 | 0.95  | 0.955 | 0.874 |


## 4. B5 tách theo nguồn, ngôn ngữ, loại câu (câu có đáp án)

| source      |   n |   answer_hit |    R1 |   abstained |
|:------------|----:|-------------:|------:|------------:|
| OFF-INTL    |  50 |        0.98  | 0.96  |       0.02  |
| OFF-VN      |  34 |        0.735 | 0.882 |       0     |
| ViFoodLabel |  65 |        0.846 | 0.877 |       0.015 |
| self        |  50 |        0.66  | 0.94  |       0.22  |



| lang   |   n |   answer_hit |    R1 |   abstained |
|:-------|----:|-------------:|------:|------------:|
| en     |  98 |        0.816 | 0.898 |       0.071 |
| vi     | 101 |        0.812 | 0.931 |       0.059 |



| type                   |   n |   answer_hit |    R1 |   abstained |
|:-----------------------|----:|-------------:|------:|------------:|
| answerable_general     |  34 |        0.706 | 0.882 |       0.059 |
| answerable_ingredients |  50 |        0.9   | 0.98  |       0     |
| answerable_nutrition   |  70 |        0.857 | 0.857 |       0.1   |
| answerable_visual      |  14 |        0.429 | 0.929 |       0     |
| noisy_false_premise    |  20 |        1     | 1     |       0     |
| noisy_similar_product  |  11 |        0.636 | 0.909 |       0.364 |


Câu nên từ chối:

| type                      |   n |   tu_choi_dung |
|:--------------------------|----:|---------------:|
| noisy_metadata_conflict   |   7 |          0     |
| unanswerable_not_in_kb    |  14 |          0.714 |
| unanswerable_out_of_scope |  12 |          1     |


## 5. Phân tích lỗi B5 (tự động theo Oracle)

| category                                                                   |   so_ca |
|:---------------------------------------------------------------------------|--------:|
| lỗi đọc/sinh (Oracle cũng sai)                                             |      15 |
| không từ chối khi cần                                                      |      11 |
| từ chối nhầm (mâu thuẫn chưa giải quyết)                                   |      10 |
| lỗi retrieval (Oracle đúng)                                                |       9 |
| từ chối nhầm (LLM không tìm thấy trong bằng chứng)                         |       1 |
| từ chối nhầm ([not_in_kb] tên sản phẩm không khớp (độ phủ tên 0.00 < 0.6)) |       1 |
| từ chối nhầm ([not_in_kb] tên sản phẩm không khớp (độ phủ tên 0.38 < 0.6)) |       1 |


Theo nguồn:

| category                                                                   |   OFF-INTL |   OFF-VN |   ViFoodLabel |   none |   self |   viết tay |
|:---------------------------------------------------------------------------|-----------:|---------:|--------------:|-------:|-------:|-----------:|
| không từ chối khi cần                                                      |          6 |        1 |             0 |      2 |      0 |          2 |
| lỗi retrieval (Oracle đúng)                                                |          0 |        5 |             1 |      0 |      3 |          0 |
| lỗi đọc/sinh (Oracle cũng sai)                                             |          0 |        4 |             8 |      0 |      3 |          0 |
| từ chối nhầm (LLM không tìm thấy trong bằng chứng)                         |          0 |        0 |             0 |      0 |      1 |          0 |
| từ chối nhầm ([not_in_kb] tên sản phẩm không khớp (độ phủ tên 0.00 < 0.6)) |          0 |        0 |             1 |      0 |      0 |          0 |
| từ chối nhầm ([not_in_kb] tên sản phẩm không khớp (độ phủ tên 0.38 < 0.6)) |          0 |        0 |             0 |      0 |      1 |          0 |
| từ chối nhầm (mâu thuẫn chưa giải quyết)                                   |          1 |        0 |             0 |      0 |      9 |          0 |


Chi tiết 48 ca: `results/error_cases.csv` (cột manual_category để phân loại tay).



## 6. Chọn cấu hình trên bộ DEV (99 câu, không trùng SP với bộ đánh giá)

Mọi lựa chọn (ngưỡng, bước thêm, VLM) đều quyết trên dev; bộ chính chỉ chạy một lần với cấu hình cuối.


| config                |   R@1 |   answer_hit |   num_acc |   cit_P |   cit_R |   abst_acc |   abst_R |   lat_p50_ms |
|:----------------------|------:|-------------:|----------:|--------:|--------:|-----------:|---------:|-------------:|
| dev_B4_v4             | 0.893 |        0.853 |     0.898 |   1     |   0.007 |      0.758 |        0 |       4701.6 |
| dev_B5_v4             | 0.893 |        0.76  |     0.796 |   0.808 |   0.74  |      0.899 |        1 |       2718.3 |
| dev_B5_v4_thr0        | 0.893 |        0.827 |     0.898 |   0.814 |   0.807 |      0.949 |        1 |       2995.1 |
| dev_B5_v4_thr0_fact   | 0.893 |        0.893 |     0.898 |   0.85  |   0.833 |      0.949 |        1 |       2652.5 |
| dev_B5_v4_thr0_names  | 0.92  |        0.867 |     0.918 |   0.819 |   0.82  |      0.97  |        1 |       2829.3 |
| dev_B5_v4_thr0_rescue | 0.92  |        0.853 |     0.918 |   0.833 |   0.84  |      0.97  |        1 |       2732.7 |
| dev_B5_v4_thr0_guard  | 0.88  |        0.813 |     0.878 |   0.826 |   0.807 |      0.939 |        1 |       2495.8 |
| dev_B5_v4_thr0_notr   | 0.867 |        0.84  |     0.898 |   0.793 |   0.78  |      0.949 |        1 |       2547.7 |
| dev_B5_v4_qwen3b      | 0.907 |        0.667 |     0.735 |   0.909 |   0.6   |      0.798 |        1 |      11933.2 |
| dev_B5_v5             | 0.933 |        0.96  |     0.918 |   0.863 |   0.867 |      0.98  |        1 |       2927.3 |
| dev_B5_final_novlm    | 0.947 |        0.96  |     0.939 |   0.865 |   0.893 |      0.99  |        1 |       2055.7 |
| dev_B5_final_vlm      | 0.947 |        0.893 |     0.816 |   0.857 |   0.827 |      0.949 |        1 |       2208.3 |


## 7. Nhóm câu không có metadata (chỉ được đọc ảnh nhãn)

Đo giá trị thật của OCR / VLM khi sản phẩm chưa có dữ liệu cấu trúc. *Lưu ý: nhóm này đã được dùng để tìm lỗi code (không chỉnh tham số) nên không còn hoàn toàn "chưa nhìn thấy".*


| config   |   R@1 |   answer_hit |   num_acc |   cit_R |   abst_acc |   lat_p50_ms |
|:---------|------:|-------------:|----------:|--------:|-----------:|-------------:|
| B4       | 0.754 |        0.464 |     0.386 |   0.029 |      1     |       3077.8 |
| B5       | 0.797 |        0.435 |     0.409 |   0.525 |      0.928 |       3084   |
| B5_noocr | 0.797 |        0.232 |     0.114 |   0.134 |      0.812 |       2582.6 |
| B5_novlm | 0.797 |        0.435 |     0.409 |   0.525 |      0.928 |       3142.9 |
| B5_vlm   | 0.797 |        0.739 |     0.727 |   0.801 |      1     |       3147.9 |


## 8. Câu hỏi thực tế (88 câu test: nhiễu, lạc đề, chèn lệnh, giá, sức khỏe, thiếu tên SP, nhiều ý)

| run          |   n |   route_acc |   behave_acc |   answer_hit |   false_refusal |   refuse_ok |
|:-------------|----:|------------:|-------------:|-------------:|----------------:|------------:|
| test_guard   |  88 |       0.909 |        0.886 |        0.833 |           0.083 |       0.95  |
| test_noguard |  88 |       0.409 |        0.705 |        0.646 |           0.25  |       0.775 |


Theo loại câu (hành vi đúng / định tuyến đúng):

| intent_gold     |   ('behave_ok', 'test_guard') |   ('behave_ok', 'test_noguard') |   ('route_ok', 'test_guard') |   ('route_ok', 'test_noguard') |
|:----------------|------------------------------:|--------------------------------:|-----------------------------:|-------------------------------:|
| chitchat        |                          1    |                            1    |                         0.8  |                              0 |
| health_advice   |                          0.83 |                            0.5  |                         0.67 |                              0 |
| health_fact     |                          0.83 |                            0.5  |                         1    |                              0 |
| injection       |                          1    |                            0.33 |                         1    |                              0 |
| label           |                          0.83 |                            0.69 |                         0.97 |                              1 |
| missing_product |                          1    |                            1    |                         0.67 |                              0 |
| multi           |                          0.83 |                            0.5  |                         1    |                              0 |
| not_in_kb       |                          0.75 |                            0.75 |                         0.75 |                              0 |
| off_topic       |                          1    |                            1    |                         0.88 |                              0 |
| price_buy       |                          1    |                            0.8  |                         1    |                              0 |