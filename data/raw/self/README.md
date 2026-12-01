# Hướng dẫn tự chụp ảnh sản phẩm (nguồn `self`)

**Mục tiêu:** 60 sản phẩm Việt Nam, khoảng 240 ảnh, chụp tại cửa hàng.
**Thời gian:** chụp ~2–2,5 giờ (2–3 phút/sản phẩm) + xử lý và duyệt ~1,5 giờ.

Tóm tắt một dòng: **chụp mã vạch, mặt trước, thành phần, dinh dưỡng của từng sản phẩm; ghi một dòng nhật ký;
về nhà chép nguyên ảnh vào `inbox/`; chạy 3 lệnh; duyệt 2 file.** Không cần đổi tên hay phân loại ảnh.

---

## 1. Chuẩn bị (làm tối nay hoặc trước khi đi)

**Điện thoại**
- iPhone: *Cài đặt > Camera > Định dạng > **Tương thích nhất*** (lưu JPG thay vì HEIC) và
  *Cài đặt > Ảnh > Truyền sang Mac hoặc PC > **Giữ bản gốc***. Quên cũng không sao, script đọc được HEIC.
- Camera chính **1x**, độ phân giải cao nhất, **bật lưới (grid)**. **Tắt flash**, tắt chế độ làm đẹp/AI scene.
- Lau ống kính, sạc đầy pin, còn trống ≥ 2 GB.

**Nhật ký** (khuyên dùng Google Sheets trên điện thoại, tên `LabelWise – Nhật ký tự chụp`)
- Dòng đầu là tên cột, gõ y hệt:
  `barcode, product_name, category, similar_group, has_allergen_warning, where, date, n_photos, question_1, question_2, notes`
- **Định dạng cột `barcode` là Văn bản thuần** (*Định dạng > Số > Văn bản thuần*). Nếu không, Sheets đổi
  `8934941010052` thành `8.93494E+12` và mất số.

**Tại cửa hàng:** xin phép nhân viên trước; không bóc sản phẩm; đặt lại đúng chỗ; không chụp mặt người.

---

## 2. Chọn sản phẩm nào (60 sản phẩm)

Phân bổ theo chỗ dữ liệu đang thiếu (hàng Việt có sẵn trên Open Food Facts: đồ uống 24, snack 17, sữa 9,
bánh kẹo 8, mì 5, đồ hộp 1, gia vị 0).

| Danh mục | Số SP | Gợi ý |
|---|---|---|
| **Mì, phở, cháo ăn liền** | **12** | 3–4 vị cùng một dòng (Hảo Hảo, Omachi, Kokomi...) |
| **Gia vị, nước chấm, dầu ăn** | **10** | bột ngọt, hạt nêm, nước mắm, tương ớt, nước tương, dầu ăn |
| **Sữa, sữa chua, sữa hạt** | **10** | có đường / ít đường / không đường của cùng hãng |
| **Đồ hộp, đông lạnh, ngũ cốc** | **8** | cá hộp, thịt hộp, ngũ cốc; lon/hộp tròn là ca khó, nên có |
| Bánh quy, kẹo | 8 | ưu tiên loại có cảnh báo dị ứng (đậu phộng, sữa, gluten) |
| Snack | 6 | khác vị cùng hãng |
| Đồ uống | 6 | trà, cà phê lon cùng hãng khác vị |

Điều kiện chọn:
- Có **cả bảng thành phần và bảng dinh dưỡng** in rõ, nhãn tiếng Việt (hàng nhập có nhãn phụ tiếng Việt cũng được).
- Ít nhất **6 nhóm sản phẩm dễ nhầm**, mỗi nhóm 2–3 sản phẩm (cùng hãng khác vị, có đường/ít đường...).
  Ghi chung một mã ở cột `similar_group`, vd `hao-hao`, `vinamilk-sua`.
- Ít nhất **10 sản phẩm có cảnh báo dị ứng** in trên bao bì.

---

## 3. Chụp một sản phẩm

### Thứ tự

| Tình huống | Chụp | Số ảnh |
|---|---|---|
| Mỗi thứ một mặt | **mã vạch → mặt trước → thành phần → dinh dưỡng** | 4 |
| Mã vạch, thành phần, dinh dưỡng **chung một mặt**, chữ đủ to | cả mặt nhãn đó → mặt trước | 2 |
| Chung một mặt nhưng **chữ nhỏ** | cả mặt nhãn → mặt trước → cận thành phần → cận dinh dưỡng | 3–4 |
| Bao bì cong (lon, chai), chữ chạy vòng | thêm 2–3 ảnh xoay dần, các ảnh chồng nhau một ít | +2–3 |
| Không có mã vạch | viết `SELF-001`, `SELF-002`... lên giấy, chụp tờ giấy thay ảnh mã vạch | |

Chụp mặt trước trước rồi mới chụp mã vạch **cũng được** (script tự ghép theo độ giống ảnh).
Điều duy nhất phải giữ: **chụp xong hết ảnh của sản phẩm này mới sang sản phẩm khác**, không xen kẽ.
Lỡ chụp hỏng thì chụp lại ngay, không cần xóa ảnh hỏng.

### Kỹ thuật

- **Mặt trước:** sản phẩm đứng thẳng, chiếm 70–80% khung hình, thấy rõ tên, hãng, vị. Nền gọn càng tốt.
- **Thành phần / dinh dưỡng:** đưa máy lại gần (không dùng zoom số) cho vùng chữ chiếm gần hết khung;
  giữ máy song song mặt nhãn (dòng chữ nằm ngang theo lưới); **chạm vào vùng chữ để lấy nét**, giữ yên 1 giây.
- Bảng dinh dưỡng phải thấy **đủ cột "trên 100 g/ml"** (và "khẩu phần" nếu có) **kèm đơn vị**.

| Gặp | Xử lý |
|---|---|
| Bao bì bóng, bị lóa | nghiêng máy 10–15° hoặc xoay sản phẩm cho đốm sáng ra khỏi vùng chữ |
| Túi mềm nhăn (snack, mì) | vuốt phẳng nhẹ vùng nhãn bằng tay |
| Chữ quá nhỏ | chia vùng chữ thành 2 ảnh cận hơn |
| Thiếu sáng, ảnh nhiễu hạt | ra chỗ sáng hơn, không bật flash |
| Chữ in trên nền trong suốt | chèn tay hoặc tờ giấy trắng phía sau |

### Kiểm tra tại chỗ (quan trọng nhất)

Sau mỗi sản phẩm: **phóng to ảnh thành phần và dinh dưỡng trên điện thoại. Đọc được mọi con số và đơn vị bằng mắt
thì đạt**, không thì chụp lại ngay.

---

## 4. Ghi nhật ký (mỗi sản phẩm một dòng, ~20 giây)

| Cột | Bắt buộc? | Ghi gì | Ví dụ |
|---|---|---|---|
| `barcode` | **có** | dãy số dưới mã vạch; không có mã thì `SELF-001` | `8934941010052` |
| `n_photos` | **có** | số ảnh đã chụp cho sản phẩm này | `4` |
| `product_name` | nên | tên ngắn như trên bao bì (OCR hay đọc sai tên in kiểu chữ trang trí) | `Bánh đậu xanh Rồng Vàng` |
| `category` | nên | `mi`, `gia-vi`, `sua`, `do-hop`, `banh-keo`, `snack`, `do-uong` | `mi` |
| `similar_group` | nếu có | mã nhóm sản phẩm dễ nhầm | `hao-hao` |
| `has_allergen_warning` | nên | `co` / `khong` | `co` |
| `where` | nên | `cua-hang` / `nha` | `cua-hang` |
| `date` | nên | | `2026-11-24` |
| `question_1`, `question_2` | nên | câu bạn thật sự muốn hỏi về sản phẩm này (dùng làm câu hỏi đánh giá) | `Mì này có bột ngọt không?` |
| `notes` | tùy | `nhan-chung` nếu nhãn chung một mặt; bao bì cong, lóa... | `nhan-chung` |

`barcode` + `n_photos` giúp script phát hiện khi ảnh bị ghép nhầm sản phẩm. Không cần gõ thành phần
hay dinh dưỡng: script tự trích.

---

## 5. Về nhà: chuyển ảnh và nhật ký vào máy

**Ảnh** → chép **nguyên ảnh gốc** vào `D:\LabelWise\data\raw\self\inbox\2026-11-24_cua-hang\`
- **iPhone:** cắm cáp, mở khóa, bấm **Tin cậy** → File Explorer → **Apple iPhone > Internal Storage > DCIM** →
  mở thư mục mới nhất (vd `100APPLE`), chế độ *Details*, xếp theo *Date modified*, chọn ảnh hôm nay → copy.
- **Android:** cắm cáp, chọn **Truyền tệp** → **Bộ nhớ trong > DCIM > Camera** → copy ảnh hôm nay.
- Không cáp: Google Drive, tải lên **chất lượng gốc** rồi tải về.
- **Không** gửi qua Zalo/Messenger, **không** cắt/chỉnh ảnh, **không** đổi tên. Script xếp ảnh theo giờ chụp.

**Nhật ký** → Google Sheets: *Tệp > Tải xuống > CSV* → lưu đè lên `D:\LabelWise\data\raw\self\capture_log.csv`.

---

## 6. Chạy xử lý

Mở PowerShell tại `D:\LabelWise`:

```powershell
.venv\Scripts\activate
python -m src.data.organize_self     # 1. nhóm ảnh theo mã vạch, phân loại, đặt tên -> images/, manifest.csv
python -m src.data.quality_check self # 2. chấm chất lượng -> retake/retake.csv (ảnh cần chụp lại)
python -m src.data.review_self       # 3. trang duyệt nhóm ảnh (xem mục 7a), duyệt xong --apply-review
python -m src.data.extract_self      # 4. tra Open Food Facts + LLM đọc OCR -> products_self.csv
```

Bước 1 mất ~3 giây/ảnh (đọc mã vạch, OCR, CLIP), bước 3 ~10 giây/sản phẩm. Chạy lại bao nhiêu lần cũng được:
ảnh đã phân tích không phân tích lại, dòng đã duyệt không bị ghi đè.

---

## 7. Duyệt kết quả

**a. Nhóm ảnh: dùng trang duyệt** (~20–30 phút cho ~350 ảnh). Chụp ở cửa hàng thường không theo
thứ tự cố định (mặt sau trước, mặt trước sau, quay lại sản phẩm cũ), nên script chỉ nhóm đúng khoảng 70–80%.

```powershell
python -m src.data.review_self                  # tạo data/raw/self/review/index.html
```
Mở `index.html` bằng trình duyệt (bấm đúp). Ảnh xếp theo giờ chụp, mỗi sản phẩm một màu viền:
- **✂** trên một ảnh: sản phẩm mới bắt đầu từ ảnh đó (bấm lại để bỏ).
- Ô đầu mỗi nhóm: **mã vạch**. Ô đỏ `NOBC-...` = chưa đọc được mã, gõ dãy số dưới mã vạch (bấm ảnh để phóng to).
  Cùng một sản phẩm chụp ở 2 đoạn khác nhau thì gõ cùng mã cho cả 2 nhóm.
- Ô chọn dưới ảnh: loại ảnh; `bỏ` = không dùng ảnh này (mờ, trùng, chụp nhầm).
- Xong bấm **Tải file sửa** rồi chạy `python -m src.data.organize_self --apply-review`
  (tự tìm `review_fix.csv` trong Downloads). Trang tự lưu nháp, đóng mở lại không mất.

Cách khác (ít ảnh): xem mục **CẦN XEM LẠI** mà bước 1 in ra và sửa thẳng `manifest.csv`.

| Cảnh báo | Nghĩa là | Làm gì |
|---|---|---|
| thiếu ảnh mặt trước / thành phần, dinh dưỡng | script không nhận ra ảnh đó, hoặc quên chụp | mở `images/`, xem ảnh `_extra`; sửa `type` trong manifest hoặc chụp bù |
| nhật ký ghi N ảnh nhưng nhóm có M ảnh | ảnh bị ghép nhầm sang sản phẩm bên cạnh | sửa `product_id` của ảnh sai trong manifest |
| chưa chắc ảnh X thuộc sản phẩm này | ảnh nằm giữa 2 sản phẩm, độ giống sát nhau | mở ảnh X kiểm tra; sai thì sửa `product_id` |
| trước ảnh mã vạch đầu tiên | ảnh chụp trước sản phẩm đầu tiên có mã | gán `product_id` hoặc bỏ qua |

Sửa xong chạy `python -m src.data.organize_self --apply-manifest`.
Cột `type` nhận: `front`, `label`, `ingredients`, `nutrition`, `barcode`, `extra`, `unassigned`.

**b. Chụp bù:** ảnh trong `retake/retake.csv` (mờ, tối, lóa, chữ quá nhỏ) nếu sản phẩm còn ở cửa hàng.

**c. Thông tin sản phẩm** (`products_self.csv`, mở bằng Excel; ~1–3 phút/sản phẩm):
- Mọi dòng: kiểm tra **tên, hãng, danh mục**.
- Sản phẩm sẽ dùng cho câu hỏi đánh giá: đối chiếu **từng số dinh dưỡng và thành phần với ảnh**. Ưu tiên xem
  các trường ghi trong cột `unverified` (số LLM đưa ra mà không tìm thấy trong chữ OCR).
- `meta_source = off+ocr`: lấy từ Open Food Facts, thường đúng hơn. `ocr+llm`: đọc từ ảnh, cần xem kỹ hơn.
- Sửa ô sai, ghi **`ok`** vào cột `review_status` cho dòng đã duyệt.
- Dễ hơn: `python -m src.data.review_xlsx export` tạo `products_self_review.xlsx` (ảnh mặt trước thu nhỏ,
  link mở ảnh nhãn, tô màu ô cần xem). Sửa trong Excel, lưu, rồi `python -m src.data.review_xlsx import`
  để ghi ngược vào CSV. Chạy lại `export` sẽ ghi đè file Excel.

---

## Thư mục

| Đường dẫn | Là gì | Ai ghi |
|---|---|---|
| `inbox/<ngày>_<nơi>/` | ảnh gốc từ điện thoại | bạn |
| `capture_log.csv` | nhật ký chụp | bạn |
| `images/<mã vạch>_<loại>.jpg` | ảnh đã nhóm và đặt tên | script (đừng sửa tay) |
| `manifest.csv` | ảnh gốc nào → sản phẩm nào, loại gì, cảnh báo | script; bạn sửa khi cần |
| `retake/retake.csv` | ảnh cần chụp lại | script |
| `products_self.csv` | thông tin sản phẩm để duyệt | script; bạn duyệt |

Nguồn và giấy phép ghi trong `products_self.csv`: `source = self`, `license = Của nhóm LabelWise`,
`source_url = self:<ngày>_<nơi>`. Mã trích dẫn `IMG-xxxx` được gán khi gộp metadata 4 nguồn.
