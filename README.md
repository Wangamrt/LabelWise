# LabelWise
Multimodal RAG for food-label question answering with grounded citations (CLIP, BLIP, OCR, FLAN-T5) — Vietnamese &amp; English.

## Cài đặt

Mọi thứ cài trong môi trường ảo `.venv/` của dự án; muốn gỡ sạch thì chỉ cần xóa thư mục này.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Git Bash: source .venv/Scripts/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU RTX 50xx; máy không GPU: bỏ --index-url
pip install -r requirements.txt
```

## Tái tạo dữ liệu

Ảnh và dữ liệu không đưa lên git (khác giấy phép); chạy các lệnh sau từ thư mục gốc repo.

| Bước | Lệnh | Kết quả |
|---|---|---|
| 1. ViFoodLabel (~2 GB) | `python -m src.data.download_vifoodlabel` | `data/raw/vifoodlabel/` |
| 2. Chuẩn hóa ViFoodLabel | `python -m src.data.load_vifoodlabel` | `data/processed/vifoodlabel.parquet` |
| 3. Open Food Facts dump (~7.7 GB) | `python -m src.data.download_off` | `data/raw/off/food.parquet` (ghim commit trong `data/raw/off/REVISION`) |
| 4. Lọc OFF | `python -m src.data.filter_off` | `data/processed/off_products.parquet` (đúng tập SP ghim trong `data/off_selection.csv`) |
| 5. Tải ảnh OFF | `python -m src.data.download_off_images` | `data/raw/off/images/` |
| 6. OCR (GPU) | `python -m src.offline.run_ocr {vifoodlabel,off,self}` | `cache/ocr/*.parquet` |
| 7. Kiểm tra chất lượng ảnh | `python -m src.data.quality_check {vifoodlabel,off,self}` | `data/processed/quality_*.csv` |
| 8. Kiểm chứng + làm sạch OFF | `python -m src.data.clean_off` | `data/processed/off_clean.parquet` |

`off_clean.parquet` gắn cho mỗi sản phẩm: ảnh nào dùng được (`usable_*`, loại ảnh kém và ảnh sai loại),
số liệu metadata có khớp nhãn không (`nut_*`, `label_basis`, `ing_overlap`), và sản phẩm nào đủ tin cậy
làm đáp án câu hỏi đánh giá (`eval_nutrition`, `eval_ingredients`). Các ngưỡng được hiệu chỉnh bằng xem
ảnh mẫu; lý do ghi ngay trong code.

Test: `python -m pytest tests`

Ảnh tự chụp: chép ảnh gốc từ điện thoại vào `data/raw/self/inbox/<ngày>_<nơi>/` rồi chạy
`organize_self` (nhóm ảnh theo mã vạch, phân loại, đặt tên) → `quality_check self` → `extract_self`
(tra Open Food Facts + LLM đọc OCR → `products_self.csv` để duyệt tay). Hướng dẫn chụp và duyệt:
[data/raw/self/README.md](data/raw/self/README.md).

## Nguồn dữ liệu và giấy phép

- **ViFoodLabel**: Huynh Thi Cam Dung et al., Mendeley Data, [doi:10.17632/v97x4ys84h.1](https://doi.org/10.17632/v97x4ys84h.1). CC BY-NC 4.0, chỉ dùng phi thương mại.
- **Open Food Facts**: [openfoodfacts/product-database](https://huggingface.co/datasets/openfoodfacts/product-database). Dữ liệu ODbL, ảnh CC BY-SA 3.0.
- **Ảnh tự chụp**: của nhóm.

Hệ thống chỉ cung cấp thông tin in trên nhãn, không phải tư vấn y tế.
