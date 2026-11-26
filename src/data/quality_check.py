"""Kiểm tra chất lượng ảnh nhãn: độ nét, độ sáng, lóa, độ phân giải -> good / medium / poor.

(Độ tin cậy OCR được bổ sung ở bước offline sau khi chạy OCR.)

    python -m src.data.quality_check vifoodlabel
    python -m src.data.quality_check off
    python -m src.data.quality_check self     # ảnh tự chụp; ghi danh sách chụp lại vào retake/
    python -m src.data.quality_check path/to/folder

Kết quả: data/processed/quality_<nguồn>.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "vifoodlabel": ROOT / "data" / "raw" / "vifoodlabel" / "images",
    "off": ROOT / "data" / "raw" / "off" / "images",
    "self": ROOT / "data" / "raw" / "self" / "images",
}
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# Ngưỡng tính trên ảnh đã thu về cạnh dài 1024px để so sánh được giữa các nguồn.
# Phương sai Laplacian. Ảnh cắt sát chữ to cho giá trị thấp dù vẫn đọc rõ, nên ngưỡng
# đặt thấp; với ảnh chữ, khả năng đọc do OCR quyết định (xem grade_with_ocr).
SHARP_POOR, SHARP_MED = 20.0, 60.0
DARK, BRIGHT = 60.0, 225.0  # độ sáng trung bình (0-255)
GLARE_POOR, GLARE_MED = 0.08, 0.03  # tỉ lệ điểm ảnh cháy sáng (>= 250)
# Độ phân giải. Ảnh chữ của OFF thường là dải cắt sát vùng chữ (vd 2240x872) nên xét cạnh dài
# là chính; ảnh mặt trước của OFF được tải ở bản 400px theo thiết kế.
TEXT_LONG_POOR, TEXT_LONG_MED = 640, 1000  # cạnh dài ảnh chữ
TEXT_SHORT_POOR = 200  # cạnh ngắn ảnh chữ (dải quá mỏng thì không đọc được)
FRONT_LONG_POOR = 150  # cạnh dài ảnh mặt trước (CLIP chỉ dùng 224px)
FRONT_DARK = 35.0  # ảnh mặt trước tối hẳn mới loại; hơi tối vẫn nhận ra sản phẩm


def image_type(name: str) -> str:
    # <mã>_<loại>.jpg hoặc <mã>_<loại>_2.jpg (ảnh tự chụp trùng loại)
    m = re.search(r"_(front|ingredients|nutrition|label|barcode|extra)(?:_\d+)?$", Path(name).stem.lower())
    return m.group(1) if m else "label"  # ViFoodLabel: một ảnh nhãn chứa cả thành phần + dinh dưỡng


def glare_fraction(gray: np.ndarray) -> float:
    """Tỉ lệ diện tích vệt cháy sáng (>= 250) nằm bên trong ảnh.

    Vùng trắng chạm mép ảnh là nền tách sẵn (ảnh sản phẩm OFF) hoặc giấy nhãn
    được cắt sát, không phải lóa, nên bị loại.
    """
    mask = (gray >= 250).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = gray.shape
    area = 0
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue
        area += a
    return area / (h * w)


def measure(path: Path) -> dict:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"file": path.name, "error": "unreadable"}
    h, w = img.shape
    scale = 1024 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    return {
        "file": path.name,
        "image_type": image_type(path.name),
        "width": w,
        "height": h,
        "sharpness": float(cv2.Laplacian(small, cv2.CV_64F).var()),
        "brightness": float(small.mean()),
        "glare": glare_fraction(small),
        "size_kb": path.stat().st_size // 1024,
        "error": None,
    }


def grade(r: pd.Series) -> tuple[str, str]:
    if r["error"]:
        return "poor", r["error"]
    issues_poor, issues_med = [], []
    long_side, short_side = max(r["width"], r["height"]), min(r["width"], r["height"])
    if r["image_type"] == "front":
        # Ảnh mặt trước chỉ cần nhận ra sản phẩm. Ảnh studio OFF có mảng trắng lớn
        # nên lóa chỉ là cảnh báo.
        if long_side < FRONT_LONG_POOR:
            issues_poor.append("low_res")
        if r["brightness"] < FRONT_DARK:
            issues_poor.append("dark")
        elif r["brightness"] < DARK:
            issues_med.append("dim")
        if r["sharpness"] < SHARP_POOR:
            issues_poor.append("blurry")
        if r["glare"] > GLARE_MED:
            issues_med.append("some_glare")
        q = "poor" if issues_poor else "medium" if issues_med else "good"
        return q, ",".join(issues_poor + issues_med)
    if long_side < TEXT_LONG_POOR or short_side < TEXT_SHORT_POOR:
        issues_poor.append("low_res")
    elif long_side < TEXT_LONG_MED:
        issues_med.append("small")
    if r["sharpness"] < SHARP_POOR:
        issues_poor.append("blurry")
    elif r["sharpness"] < SHARP_MED:
        issues_med.append("soft")
    if r["brightness"] < DARK:
        issues_poor.append("dark")
    elif r["brightness"] > BRIGHT:
        issues_med.append("overexposed")
    if r["glare"] > GLARE_POOR:
        issues_poor.append("glare")
    elif r["glare"] > GLARE_MED:
        issues_med.append("some_glare")
    q = "poor" if issues_poor else "medium" if issues_med else "good"
    return q, ",".join(issues_poor + issues_med)


# Ngưỡng theo OCR cho ảnh chữ, hiệu chỉnh bằng xem ảnh mẫu (23/11/2026):
# - conf 0.20-0.35 của EasyOCR (vi+en) phần lớn là ảnh ĐỌC RÕ bằng mắt (font hẹp, chữ in hoa,
#   nhãn không phải tiếng Việt) -> conf thấp một mình KHÔNG đủ để loại ảnh.
# - Ảnh hỏng thật: chụp cả bao bì nên chữ nhỏ (dòng chữ < ~30px), hoặc mờ/nhỏ khiến OCR gần như không ra gì.
OCR_MIN_CHARS = 40  # OCR ra ít hơn số ký tự này thì gần như không đọc được
OCR_CONF_VERYLOW, OCR_CONF_MED = 0.20, 0.35
TEXT_H_POOR, TEXT_H_SMALL = 12.0, 30.0  # chiều cao dòng chữ trung vị (px, ảnh gốc)

OCR_DIR = ROOT / "cache" / "ocr"


def grade_with_ocr(r: pd.Series) -> tuple[str, str]:
    """Ảnh chữ: khả năng đọc do OCR quyết định; giữ các lỗi ảnh nặng (tối, lóa, quá nhỏ)."""
    # low_res không còn là lỗi nặng: dải chữ hẹp vẫn đọc rõ; kích thước chữ do text_h_med đo.
    issues = str(r["issues"] or "").split(",")
    poor = [i for i in issues if i in ("dark", "glare")]
    med = ["small"] if ("low_res" in issues or "small" in issues) else []
    small_text = r["text_h_med"] < TEXT_H_SMALL
    if r["n_chars"] < OCR_MIN_CHARS:
        poor.append("ocr_little_text")
    if 0 < r["text_h_med"] < TEXT_H_POOR:
        poor.append("text_tiny")
    if r["ocr_conf"] < OCR_CONF_VERYLOW and small_text:
        poor.append("ocr_unreadable")  # chữ nhỏ và OCR không đọc nổi: thường là ảnh chụp cả gói
    elif r["ocr_conf"] < OCR_CONF_MED:
        med.append("ocr_low_conf")
    if small_text and "text_tiny" not in poor:
        med.append("text_small")
    q = "poor" if poor else "medium" if med else "good"
    return q, ",".join(poor + med)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="vifoodlabel | off | self | đường dẫn thư mục")
    args = ap.parse_args()

    folder = SOURCES.get(args.source, Path(args.source))
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"Không có ảnh trong {folder}")

    df = pd.DataFrame([measure(p) for p in tqdm(files, unit="img")])
    df[["quality", "issues"]] = df.apply(grade, axis=1, result_type="expand")

    name = args.source if args.source in SOURCES else folder.name
    ocr_file = OCR_DIR / f"{name}.parquet"
    if ocr_file.exists():
        ocr = pd.read_parquet(ocr_file, columns=["file", "n_chars", "ocr_conf", "text_h_med"])
        df = df.merge(ocr, on="file", how="left")
        has = df["n_chars"].notna() & (df["image_type"] != "front")
        df.loc[has, ["quality", "issues"]] = df[has].apply(
            grade_with_ocr, axis=1, result_type="expand").values
        print(f"Đã dùng OCR cho {int(has.sum())} ảnh chữ ({ocr_file.relative_to(ROOT)})")
    else:
        print(f"Chưa có {ocr_file.relative_to(ROOT)}: ảnh chữ chỉ được chấm bằng chỉ số ảnh.")

    out = ROOT / "data" / "processed" / f"quality_{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")

    print(f"\n{len(df)} ảnh từ {folder}")
    print(pd.crosstab(df["image_type"], df["quality"], margins=True))
    print("\nĐộ nét / độ sáng / lóa (trung vị):",
          f"{df.sharpness.median():.0f} / {df.brightness.median():.0f} / {df.glare.median():.3f}")
    print("Độ phân giải (trung vị):", f"{df.width.median():.0f} x {df.height.median():.0f}")
    issues = df["issues"].str.split(",").explode()
    issues = issues[issues.astype(bool)]
    if len(issues):
        print("\nLỗi hay gặp:\n" + issues.value_counts().to_string())
    print(f"\nChi tiết: {out.relative_to(ROOT)}")

    if name == "self":
        retake = ROOT / "data" / "raw" / "self" / "retake" / "retake.csv"
        df[df.quality == "poor"][["file", "issues"]].to_csv(retake, index=False, encoding="utf-8")
        print(f"Danh sách cần chụp lại: {retake.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
