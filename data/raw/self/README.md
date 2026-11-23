# Ảnh tự chụp (nguồn 4: `self`)

Hướng dẫn chi tiết: Phụ lục A trong đề cương (`docs/`).

## Lưu ảnh ở đâu

| Thư mục | Để gì |
|---|---|
| `inbox/<YYYY-MM-DD>_<nơi chụp>/` | Copy **nguyên** ảnh gốc từ điện thoại vào đây sau mỗi buổi (ví dụ `inbox/2026-11-24_nha/`). Không đổi tên, không xóa, không gửi qua Zalo/Messenger (bị nén). |
| `images/` | Script tự đọc mã vạch, nhóm ảnh và đặt tên `<barcode>_front.jpg`, `_ingredients.jpg`, `_nutrition.jpg`, `_extra1.jpg`. Không bỏ ảnh vào đây bằng tay. |
| `retake/` | Script kiểm tra chất lượng ghi danh sách ảnh cần chụp lại. |
| `capture_log.csv` | Nhật ký: mỗi sản phẩm một dòng. |

## Thứ tự chụp mỗi sản phẩm

1. **Mã vạch** (ảnh "vách ngăn"; không có mã vạch thì viết `SELF-001`, `SELF-002`... lên giấy rồi chụp tờ giấy)
2. **Mặt trước**: cả sản phẩm, chiếm 70–80% khung hình
3. **Thành phần**: cận vùng chữ
4. **Dinh dưỡng**: đủ cột /100 g(ml) và /khẩu phần, kèm đơn vị
5. (nếu cần) ảnh bổ sung: chữ bị khuất trên bao bì cong, HSD, cảnh báo dị ứng

Chụp xong một sản phẩm, phóng to ảnh thành phần và dinh dưỡng. Đọc được mọi con số thì chuyển sang sản phẩm khác, không thì chụp lại ngay.

## Cài đặt máy

Camera chính 1x, độ phân giải cao nhất, bật lưới. Tắt flash, tắt làm đẹp và AI scene. Chụp cạnh cửa sổ, nền giấy A4 trắng.

## Cột trong `capture_log.csv`

`barcode, category, similar_group, has_allergen_warning (co/khong), where (nha/cua-hang), date, n_photos, question_1, question_2, notes`

Không cần gõ tên, thành phần, dinh dưỡng; script trích xuất sau.

## Mục tiêu số lượng (~50 sản phẩm)

| Danh mục | SL |
|---|---|
| Sữa, sữa chua, sữa hạt | 8 |
| Đồ uống | 8 |
| Mì, phở, cháo ăn liền | 8 |
| Snack, bánh quy, kẹo | 10 |
| Gia vị, nước chấm, dầu ăn | 8 |
| Đồ hộp, đông lạnh, ngũ cốc | 8 |

Cần ít nhất 5 nhóm `similar_group`, mỗi nhóm 2–3 sản phẩm dễ nhầm (cùng hãng khác vị, có đường và ít đường...).
