"""Tách ảnh tự chụp theo sản phẩm và đặt tên tự động.

Đầu vào: ảnh gốc chép nguyên từ điện thoại vào data/raw/self/inbox/<ngày>_<nơi>/.
Quy tắc chụp: ảnh ĐẦU TIÊN của mỗi sản phẩm phải thấy mã vạch (hoặc tờ giấy ghi SELF-001...).

Cách làm:
  1. Xếp mọi ảnh theo thời điểm chụp (EXIF), không theo tên file.
  2. Đọc mã vạch trong từng ảnh: OpenCV; không được thì OCR dãy số dưới mã vạch
     (kiểm tra số kiểm tra EAN/UPC) hoặc mã SELF-xxx viết tay. Mã mới = sản phẩm mới.
  3. Phân loại ảnh trong mỗi sản phẩm bằng CLIP + từ khóa OCR:
       barcode     chỉ có mã vạch (ảnh vách ngăn, không dùng làm bằng chứng)
       front       mặt trước (ảnh giống mặt trước nhất)
       label       nhãn chung: có cả thành phần lẫn dinh dưỡng
       ingredients / nutrition   ảnh cận một phần
       extra       ảnh chữ khác (HSD, cảnh báo...)
  4. Chép (không di chuyển) sang data/raw/self/images/<barcode>_<loại>.jpg, ghi manifest.csv
     và cache OCR (cache/ocr/self.parquet) để bước sau không phải OCR lại.

    python -m src.data.organize_self                    # xử lý mọi thư mục trong inbox/
    python -m src.data.organize_self --apply-manifest   # sau khi sửa tay cột type/product_id trong manifest.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import ExifTags, Image, ImageOps

from src.data.clean_off import KW, TYPE_PROMPTS

ROOT = Path(__file__).resolve().parents[2]
_TEST_DIR = os.environ.get("LABELWISE_SELF_DIR")  # chạy thử trên thư mục khác, không đụng dữ liệu thật
SELF = Path(_TEST_DIR) if _TEST_DIR else ROOT / "data" / "raw" / "self"
INBOX, IMAGES = SELF / "inbox", SELF / "images"
MANIFEST = SELF / "manifest.csv"
LOG = SELF / "capture_log.csv"
_CACHE = SELF / "_cache" if _TEST_DIR else ROOT / "cache"
OCR_CACHE = _CACHE / "ocr" / "self.parquet"  # theo tên file mới, cho run_ocr/quality_check
INBOX_CACHE = _CACHE / "self_inbox.parquet"  # kết quả phân tích theo ảnh gốc (chạy lại không tốn)
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
TEXT_MIN_CHARS = 60  # ảnh có ít chữ hơn thì không coi là ảnh thành phần/dinh dưỡng
# Từ khóa "mạnh", chỉ đặc trưng cho một loại. KW của clean_off có "sugar/salt/đường/muối",
# những từ này cũng có trong danh sách thành phần nên không dùng để tách nhãn chung được.
STRONG_ING = (r"ingr|thành phần|thanh phan|zutat|ingrédi|contains|có chứa|composition|"
              r"složení|içindekiler|skład|ingrediënten|sastojci|ingredienser")
# "nutrition" chứ không phải "nutri": danh sách thành phần có "nutrients" (vd Cheerios)
STRONG_NUT = (r"energ|năng lượng|nang luong|kcal|\bkj\b|calor|nutrition|dinh dưỡng|dinh duong|"
              r"valeurs|nährwert|valori|giá trị dinh|per 100|trên 100|100 ?g\b|100 ?ml\b")

try:  # ảnh iPhone .HEIC
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass


# ---------------- mã vạch ----------------

def ean_ok(code: str) -> bool:
    """Số kiểm tra của EAN-8/EAN-13/UPC-A."""
    if not code.isdigit() or len(code) not in (8, 12, 13):
        return False
    d = [int(c) for c in code]
    body, check = d[:-1], d[-1]
    # trọng số 3,1,3,1... tính từ chữ số sát số kiểm tra sang trái
    s = sum(x * (3 if (len(body) - 1 - i) % 2 == 0 else 1) for i, x in enumerate(body))
    return (10 - s % 10) % 10 == check


def normalize_code(code: str) -> str:
    return "0" + code if len(code) == 12 else code  # UPC-A -> EAN-13 (OFF lưu dạng 13 số)


_detector = cv2.barcode.BarcodeDetector()


def opencv_codes(bgr: np.ndarray) -> list[str]:
    """Mọi mã hợp lệ OpenCV đọc được: thử nhiều tỉ lệ, và khi thấy vùng mã vạch mà không giải
    được thì cắt riêng vùng đó, phóng to, tăng tương phản rồi đọc lại (ảnh điện thoại 4032px,
    mã vạch chỉ chiếm một góc nhỏ: IMG_0753, IMG_0758)."""
    found: list[str] = []
    h, w = bgr.shape[:2]
    for scale in (1.0, 0.5, 0.25):
        img = bgr if scale == 1.0 else cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, infos, pts = _detector.detectAndDecodeMulti(img)[:3]
        found += [s for s in (infos if ok else []) if s and ean_ok(s)]
        if pts is None:
            continue
        for quad in np.asarray(pts).reshape(-1, 4, 2) / scale:
            x0, y0 = np.maximum(quad.min(0) - 0.15 * np.ptp(quad, 0), 0).astype(int)
            x1, y1 = np.minimum(quad.max(0) + 0.15 * np.ptp(quad, 0), [w, h]).astype(int)
            crop = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            if crop.size == 0:
                continue
            for f in (1.0, 2.0, 3.0):
                c = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC) if f > 1 else crop
                for variant in (c, cv2.createCLAHE(2.0, (8, 8)).apply(c)):
                    s = _detector.detectAndDecode(cv2.cvtColor(variant, cv2.COLOR_GRAY2BGR))[0]
                    if s and ean_ok(s):
                        found.append(s)
        if found:
            break
    return found


def ocr_codes(text: str) -> list[str]:
    """Dãy số in dưới mã vạch, có thể bị OCR tách bởi dấu cách ("8 935217 464166")."""
    compact = re.sub(r"(?<=\d)[ \t]+(?=\d)", "", text)
    return [c for c in re.findall(r"(?<!\d)(\d{13}|\d{12}|\d{8})(?!\d)", compact) if ean_ok(c)]


def pick_code(cv_codes: list[str], text: str) -> tuple[str | None, str | None]:
    """Chọn mã sản phẩm. Ưu tiên mã 12-13 số. Mã 8 số rất dễ trùng ngẫu nhiên (OpenCV giải sai
    mã 13 số của TH true NUT thành "28870319"; OCR bắt dãy số dinh dưỡng thành "10111864")
    nên chỉ nhận khi cả OpenCV lẫn OCR cùng đọc ra."""
    m = re.search(r"SELF\s*[-_]?\s*(\d{1,4})", text, re.I)
    if m:
        return f"SELF-{int(m.group(1)):03d}", "self-code"
    oc = ocr_codes(text)
    for c in cv_codes:
        if len(c) >= 12:
            return normalize_code(c), "opencv"
    for c in oc:
        if len(c) >= 12:
            return normalize_code(c), "ocr"
    for c in cv_codes:
        if len(c) == 8 and c in oc:
            return c, "opencv+ocr"
    return None, None


def read_log() -> pd.DataFrame:
    """capture_log.csv (điền tay, có thể xuất từ Google Sheets/Excel) với cột `code` đã chuẩn hóa."""
    if not LOG.exists():
        return pd.DataFrame(columns=["code"])
    log = pd.read_csv(LOG, dtype=str, encoding="utf-8-sig").fillna("")
    log.columns = [c.strip().lower() for c in log.columns]
    if "barcode" not in log:
        return pd.DataFrame(columns=["code"])
    raw = log.barcode.str.strip().str.replace(r"\s", "", regex=True)
    sci = raw.str.contains(r"[eE]\+")
    if sci.any():
        print(f"CẢNH BÁO capture_log: {int(sci.sum())} mã vạch bị Excel/Sheets đổi thành dạng số mũ "
              f"(vd {raw[sci].iloc[0]}). Định dạng cột barcode là 'Văn bản thuần' rồi gõ lại.")
    log["code"] = [normalize_code(c) if c.isdigit() else c.upper() for c in raw]
    return log[(log.code != "") & ~sci].reset_index(drop=True)


# ---------------- đọc ảnh ----------------

def capture_time(path: Path, im: Image.Image) -> datetime:
    try:
        exif = im.getexif()
        sub = exif.get_ifd(ExifTags.IFD.Exif)
        raw = sub.get(ExifTags.Base.DateTimeOriginal) or exif.get(ExifTags.Base.DateTime)
        if raw:
            return datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S")
    except Exception:  # noqa: BLE001
        pass
    return datetime.fromtimestamp(path.stat().st_mtime)


def load(path: Path) -> tuple[Image.Image, np.ndarray, datetime]:
    im = Image.open(path)
    t = capture_time(path, im)
    im = ImageOps.exif_transpose(im).convert("RGB")  # xoay đúng chiều như trên điện thoại
    return im, cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR), t


# ---------------- phân loại ----------------

class Models:
    def __init__(self):
        import easyocr
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.reader = easyocr.Reader(["vi", "en"], gpu=self.dev == "cuda", verbose=False)
        name = "openai/clip-vit-base-patch32"
        self.clip = CLIPModel.from_pretrained(name).to(self.dev).eval()
        self.proc = CLIPProcessor.from_pretrained(name)
        with torch.no_grad():
            self.text_emb = self._norm(self.clip.get_text_features(
                **self.proc(text=list(TYPE_PROMPTS.values()), return_tensors="pt",
                            padding=True).to(self.dev)))

    def _norm(self, o):
        o = o if self.torch.is_tensor(o) else o.pooler_output
        return self.torch.nn.functional.normalize(o, dim=-1)

    def clip_features(self, im: Image.Image) -> tuple[dict[str, float], list[float]]:
        """Xác suất loại ảnh + embedding ảnh (để so ảnh nào cùng sản phẩm)."""
        with self.torch.no_grad():
            e = self._norm(self.clip.get_image_features(
                **self.proc(images=[im], return_tensors="pt").to(self.dev)))
            p = (100 * e @ self.text_emb.T).softmax(-1)[0].cpu().numpy()
        return dict(zip(TYPE_PROMPTS, map(float, p))), e[0].cpu().numpy().round(5).tolist()

    def ocr(self, bgr: np.ndarray) -> list:
        h, w = bgr.shape[:2]
        s = min(1.0, 2560 / max(h, w))
        img = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
        res = self.reader.readtext(img, detail=1, paragraph=False, batch_size=16)
        return [{"box": (np.array(b) / s).round(1).tolist(), "text": t, "conf": round(float(c), 4)}
                for b, t, c in res]


def analyse(paths: list[Path]) -> pd.DataFrame:
    m = Models()
    rows = []
    for i, p in enumerate(paths, 1):
        im, bgr, t = load(p)
        ocr = m.ocr(bgr)
        text = "\n".join(x["text"] for x in ocr)
        code, method = pick_code(opencv_codes(bgr), text)
        probs, emb = m.clip_features(im)
        low = text.lower()
        rows.append({
            "src_file": str(p.relative_to(SELF)), "time": t, "barcode_in_image": code,
            "barcode_method": method, "n_chars": len(re.sub(r"\s", "", text)),
            "kw_ingredients": bool(re.search(KW["ingredients"], low)),
            "kw_nutrition": bool(re.search(KW["nutrition"], low)),
            **{f"p_{k}": v for k, v in probs.items()}, "clip_emb": emb,
            "ocr_text": text, "ocr_json": json.dumps(ocr, ensure_ascii=False),
            "width": bgr.shape[1], "height": bgr.shape[0],
        })
        print(f"  [{i}/{len(paths)}] {p.name}: mã={code or '-'} chữ={rows[-1]['n_chars']}", flush=True)
    return pd.DataFrame(rows)


# Tách sản phẩm (hiệu chỉnh trên 354 ảnh chụp tại cửa hàng 24/11/2026: trong một sản phẩm hai
# ảnh liên tiếp cách nhau ~5 s (trung vị), giữa hai sản phẩm thường >= 30 s; ảnh cầm tay trên nền kệ hàng)
GAP_NEW = 25.0        # giây: khoảng nghỉ đủ dài để có thể là sản phẩm mới...
SIM_KEEP = 0.85       # ...trừ khi ảnh vẫn rất giống đoạn đang chụp
SIM_BREAK = 0.70      # khác hẳn đoạn đang chụp thì tách dù không nghỉ
SIM_MERGE = 0.86      # đoạn không mã vạch gộp vào đoạn kề bên nếu giống đến mức này và chụp liền


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def segment(df: pd.DataFrame) -> tuple[list, list]:
    """Chia dãy ảnh (theo giờ chụp) thành từng sản phẩm.

    Mã vạch khác -> sản phẩm khác. Không có mã vạch thì dựa vào khoảng nghỉ giữa hai lần chụp và
    độ giống ảnh (CLIP). Đoạn không đọc được mã vạch thành sản phẩm riêng "NOBC-<ảnh đầu>" để người
    duyệt điền mã, không bị ép vào sản phẩm có mã gần nhất (chai xốt IMG_0890 bị gán nhầm sang
    nước mắm IMG_0932 ở thuật toán cũ).
    """
    codes = [c if isinstance(c, str) and c else None for c in df.barcode_in_image]
    E = np.array(df.clip_emb.tolist(), dtype=float)
    t = pd.to_datetime(df.time).astype("int64").to_numpy() / 1e9
    segs: list[dict] = []
    for i in range(len(df)):
        cur = segs[-1] if segs else None
        new = cur is None
        if cur is not None:
            s = float(E[i] @ _unit(E[cur["m"]].mean(0)))
            gap = t[i] - t[cur["m"][-1]]
            if codes[i] and cur["code"] and codes[i] != cur["code"]:
                new = True
            elif (gap > GAP_NEW and s < SIM_KEEP) or s < SIM_BREAK:
                new = True
        if new:
            segs.append({"m": [i], "code": codes[i]})
        else:
            cur["m"].append(i)
            cur["code"] = cur["code"] or codes[i]

    # Ở ranh giới hai sản phẩm có mã: ảnh cuối đoạn trước (thường là mặt trước của sản phẩm sau,
    # chụp trước mã vạch) chuyển sang đoạn sau nếu giống đoạn sau hơn.
    for a, b in zip(segs, segs[1:]):
        while len(a["m"]) > 1 and not codes[a["m"][-1]] and b["code"]:
            j = a["m"][-1]
            sa = float(E[j] @ _unit(E[a["m"][:-1]].mean(0)))
            sb = float(E[j] @ _unit(E[b["m"]].mean(0)))
            if sb > sa + 0.02 and t[b["m"][0]] - t[j] <= GAP_NEW:
                b["m"].insert(0, a["m"].pop())
            else:
                break

    # Đoạn không mã: gộp vào đoạn kề bên có mã nếu rất giống và chụp liền, không thì để riêng.
    merged: list[dict] = []
    for k, sg in enumerate(segs):
        if sg["code"] is None:
            best, best_s = None, SIM_MERGE
            for nb in ([merged[-1]] if merged else []) + ([segs[k + 1]] if k + 1 < len(segs) else []):
                if nb["code"] is None:
                    continue
                gap = min(abs(t[sg["m"][0]] - t[nb["m"][-1]]), abs(t[nb["m"][0]] - t[sg["m"][-1]]))
                s = float(_unit(E[sg["m"]].mean(0)) @ _unit(E[nb["m"]].mean(0)))
                if s >= best_s and gap <= GAP_NEW:
                    best, best_s = nb, s
            if best is not None:
                best["m"] = sorted(best["m"] + sg["m"])
                continue
        merged.append(sg)

    # Đoạn không mã chỉ gồm ảnh ít chữ (mặt trước) + đoạn có mã ngay sau nó không có ảnh nào ít chữ
    # (chỉ có mặt sau) -> cùng một sản phẩm: chụp mặt trước rồi mới lật ra sau (24/11/2026:
    # NOBC-IMG0807 + 8935311110761, NOBC-IMG0813 + 8935311110600...). Mặt trước và mặt sau của cùng
    # bao bì trông khác nhau nên bước trên không gộp được.
    def fronty(i):
        return not codes[i] and df.n_chars.iloc[i] < 150

    out: list[dict] = []
    k = 0
    while k < len(merged):
        sg = merged[k]
        nxt = merged[k + 1] if k + 1 < len(merged) else None
        if (sg["code"] is None and nxt is not None and nxt["code"]
                and all(fronty(i) for i in sg["m"]) and not any(fronty(i) for i in nxt["m"])
                and t[nxt["m"][0]] - t[sg["m"][-1]] <= 90):
            nxt["m"] = sg["m"] + nxt["m"]
            k += 1
            continue
        out.append(sg)
        k += 1
    merged = out

    pid, notes = [None] * len(df), [""] * len(df)
    for sg in merged:
        first = Path(str(df.src_file.iloc[sg["m"][0]])).stem
        code = sg["code"] or f"NOBC-{re.sub(r'[^0-9A-Za-z]', '', first)}"
        for i in sg["m"]:
            pid[i] = code
            if not sg["code"]:
                notes[i] = "KHÔNG ĐỌC ĐƯỢC MÃ VẠCH"
    return pid, notes


def assign(df: pd.DataFrame) -> pd.DataFrame:
    """Chia ảnh thành sản phẩm rồi đặt loại cho từng ảnh."""
    df = df.sort_values("time").reset_index(drop=True)
    # OpenCV đôi khi giải sai mà vẫn đúng số kiểm tra (IMG_0791 in 8934563182144, OpenCV ra
    # 0112121121127; IMG_0837 ra 0779661110549). Không tự sửa bằng OCR: OCR cũng ghép nhầm số điện
    # thoại thành mã "hợp lệ" (IMG_0797: 8193456517061, ghi đè mã đúng). Chỉ gắn cờ để người duyệt
    # xem: mã ngoài đầu số Việt Nam (893), chỉ ở 1 ảnh, OCR không đọc ra cùng dãy số.
    counts = df.barcode_in_image.value_counts()
    doubt = [""] * len(df)
    for i, (code, text) in enumerate(zip(df.barcode_in_image, df.ocr_text.fillna(""))):
        if (isinstance(code, str) and not code.startswith("893") and counts.get(code, 0) == 1
                and code not in {normalize_code(c) for c in ocr_codes(text)}):
            doubt[i] = f"mã {code} có thể đọc sai (không phải đầu số 893, OCR không xác nhận): đối chiếu với ảnh"
    pid, notes = segment(df)
    notes = [d or n for d, n in zip(doubt, notes)]
    df["product_id"] = pid
    df["assign_note"] = notes
    df["type"], df["warning"] = None, ""
    n_photos = {}
    if LOG.exists():
        log = read_log()
        for code, n in zip(log.code, log.get("n_photos", pd.Series(dtype=str))):
            if str(n).strip().isdigit():
                n_photos[code] = int(str(n).strip())

    for prod, g in df.groupby("product_id", dropna=False, sort=False):
        idx = g.index
        if pd.isna(prod):
            df.loc[idx, "type"] = "unassigned"
            df.loc[idx, "warning"] = "trước ảnh mã vạch đầu tiên"
            continue
        low = g.ocr_text.fillna("").str.lower()
        s_ing = low.str.contains(STRONG_ING, regex=True)
        s_nut = low.str.contains(STRONG_NUT, regex=True)
        # Ảnh có mã vạch: nếu cũng chứa bảng/danh sách rõ ràng thì giữ làm bằng chứng
        # (cạnh hộp có cả mã vạch lẫn bảng dinh dưỡng: IMG_0754), không thì chỉ là ảnh vách ngăn.
        has_code = g.barcode_in_image.notna()
        texty_code = has_code & (g.n_chars >= 100)
        for i in g.index[has_code.values]:
            if texty_code[i] and s_ing[i] and s_nut[i]:
                df.loc[i, "type"] = "label"
            elif texty_code[i] and s_nut[i]:
                df.loc[i, "type"] = "nutrition"
            elif texty_code[i] and s_ing[i]:
                df.loc[i, "type"] = "ingredients"
            elif g.n_chars[i] >= 150:  # mặt sau mì gói: mã vạch + chữ nhỏ OCR không ra từ khóa
                df.loc[i, "type"] = "label"
            else:
                df.loc[i, "type"] = "barcode"
        rest = g[~has_code]
        # mặt trước: ảnh CLIP thấy giống mặt trước nhất, không phải ảnh chữ rõ ràng
        front_cands = rest[~(s_ing | s_nut)[~has_code]]
        if len(front_cands):
            fi = front_cands.p_front.idxmax()
            if df.loc[fi, "p_front"] >= 0.3 or df.loc[fi, "n_chars"] < TEXT_MIN_CHARS:
                df.loc[fi, "type"] = "front"
        for i in rest.index:
            if df.loc[i, "type"]:
                continue
            if s_ing[i] or s_nut[i]:
                t = "label" if s_ing[i] and s_nut[i] else "ingredients" if s_ing[i] else "nutrition"
            else:  # OCR không đọc ra từ khóa (chữ nhỏ, ngôn ngữ khác): dựa vào CLIP
                pi, pn = df.loc[i, "p_ingredients"], df.loc[i, "p_nutrition"]
                t = ("ingredients" if pi >= pn else "nutrition") if max(pi, pn) >= 0.35 else "extra"
            df.loc[i, "type"] = t
        types = df.loc[idx, "type"].tolist()
        warn = []
        if "front" not in types:
            warn.append("thiếu ảnh mặt trước")
        if not {"label", "ingredients", "nutrition"} & set(types):
            warn.append("thiếu ảnh thành phần/dinh dưỡng")
        dnote = df.loc[idx, "assign_note"].str.extract(r"(mã \d+ có thể đọc sai.*)")[0].dropna()
        if len(dnote):
            warn.append(dnote.iloc[0])
        if str(prod).startswith("NOBC-"):
            warn.append("không đọc được mã vạch: điền mã vào cột product_id trong manifest")
        if len(g) > 10:
            warn.append(f"{len(g)} ảnh: có thể gộp 2 sản phẩm")
        expected = n_photos.get(prod)
        if expected and expected != len(g):
            warn.append(f"nhật ký ghi {expected} ảnh nhưng nhóm có {len(g)} ảnh")
        if warn:
            df.loc[idx, "warning"] = "; ".join(warn)

    # tên file: <mã>_<loại>.jpg, trùng loại thì _2, _3
    names, seen = [], {}
    for r in df.itertuples():
        if r.type == "unassigned":
            names.append(None)
            continue
        key = f"{r.product_id}_{r.type}"
        seen[key] = seen.get(key, 0) + 1
        names.append(f"{key}.jpg" if seen[key] == 1 else f"{key}_{seen[key]}.jpg")
    df["out_file"] = names
    return df


def write_outputs(df: pd.DataFrame) -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    for r in df.itertuples():
        if pd.isna(r.out_file) or not r.out_file:
            continue
        src, dst = SELF / r.src_file, IMAGES / r.out_file
        if src.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copy2(src, dst)  # giữ nguyên file gốc (EXIF, chất lượng)
        else:  # HEIC/PNG -> JPEG
            im, _, _ = load(src)
            im.save(dst, quality=95)
    # cache OCR theo tên file mới để run_ocr / quality_check dùng luôn
    ocr = df[df.out_file.notna()].copy()
    ocr["ocr_json"] = ocr.ocr_json.fillna("[]")
    ocr["ocr_text"] = ocr.ocr_text.fillna("")
    js = ocr.ocr_json.map(json.loads)
    ocr = pd.DataFrame({
        "file": ocr.out_file, "width": ocr.width, "height": ocr.height,
        "n_boxes": js.map(len), "n_chars": ocr.n_chars,
        "ocr_conf": js.map(lambda b: float(np.average([x["conf"] for x in b],
                                                      weights=[len(x["text"]) for x in b]))
                           if b and sum(len(x["text"]) for x in b) else 0.0),
        "frac_conf_ok": js.map(lambda b: float(np.mean([x["conf"] >= 0.5 for x in b])) if b else 0.0),
        "text_h_med": js.map(lambda b: float(np.median([np.linalg.norm(np.subtract(x["box"][3], x["box"][0]))
                                                        for x in b])) if b else 0.0),
        "ocr_text": ocr.ocr_text, "ocr_json": ocr.ocr_json, "ocr_ms": None, "error": None,
    })
    OCR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    ocr.to_parquet(OCR_CACHE, index=False)


def report(df: pd.DataFrame) -> None:
    prods = df[df.product_id.notna()].groupby("product_id")
    print(f"\n{len(df)} ảnh -> {prods.ngroups} sản phẩm")
    print("Loại ảnh:", df.type.value_counts().to_dict())
    print("Đọc mã vạch bằng:", df.barcode_method.value_counts().to_dict())
    bad = df[df.warning != ""].drop_duplicates("product_id")
    if len(bad):
        print(f"\nCẦN XEM LẠI ({len(bad)} sản phẩm):")
        for r in bad.itertuples():
            print(f"  {r.product_id}: {r.warning}")
    if LOG.exists():
        log = read_log()
        if len(log):
            logged = set(log.code)
            found = set(prods.groups)
            if logged - found:
                print("Có trong capture_log nhưng không thấy ảnh:", sorted(logged - found))
            if found - logged:
                print("Có ảnh nhưng chưa ghi capture_log:", sorted(found - logged))
    print(f"\nChi tiết: {MANIFEST}  (sửa cột type/product_id rồi chạy --apply-manifest)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply-manifest", action="store_true")
    ap.add_argument("--apply-review", nargs="?", const=str(SELF / "review_fix.csv"), default=None,
                    help="file tải từ trang duyệt (mặc định data/raw/self/review_fix.csv)")
    args = ap.parse_args()

    if args.apply_review:
        path = Path(args.apply_review)
        if not path.exists():  # trình duyệt lưu file tải về vào Downloads
            cands = sorted(Path.home().joinpath("Downloads").glob("review_fix*.csv"),
                           key=lambda p: p.stat().st_mtime)
            if not cands:
                raise SystemExit(f"Không thấy {path} hay Downloads/review_fix*.csv")
            path = cands[-1]
        args.apply_review = str(path)
        fix = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
        man = pd.read_csv(MANIFEST, dtype=str)
        man = man.drop(columns=["product_id", "type"]).merge(fix, on="src_file", how="left")
        man["product_id"] = man.product_id.str.strip().map(
            lambda c: normalize_code(c) if c.isdigit() else c)
        man["type"] = man["type"].replace({"bỏ": "unassigned", "": "unassigned"})
        man.to_csv(MANIFEST, index=False, encoding="utf-8-sig")
        print(f"Đã áp dụng {args.apply_review} vào manifest ({fix.product_id.nunique()} sản phẩm)")
        args.apply_manifest = True

    if args.apply_manifest:
        df = pd.read_csv(MANIFEST, dtype={"product_id": str, "barcode_in_image": str})
        df = df.drop(columns=["out_file", "warning"], errors="ignore")
        ocr = pd.read_parquet(INBOX_CACHE, columns=["src_file", "ocr_text", "ocr_json"])
        df = df.merge(ocr, on="src_file", how="left")
        df["time"] = pd.to_datetime(df.time)
        df = assign_from_manual(df)
    else:
        paths = sorted(p for p in INBOX.rglob("*") if p.suffix.lower() in EXTS)
        if not paths:
            raise SystemExit(f"Chưa có ảnh trong {INBOX}")
        done = pd.read_parquet(INBOX_CACHE) if INBOX_CACHE.exists() else pd.DataFrame(columns=["src_file"])
        todo = [p for p in paths if str(p.relative_to(SELF)) not in set(done.src_file)]
        print(f"{len(paths)} ảnh trong inbox ({len(todo)} ảnh mới), đang đọc mã vạch + OCR + CLIP...")
        if todo:
            done = pd.concat([done, analyse(todo)], ignore_index=True)
            INBOX_CACHE.parent.mkdir(parents=True, exist_ok=True)
            done.to_parquet(INBOX_CACHE, index=False)
        keep = {str(p.relative_to(SELF)) for p in paths}
        df = assign(done[done.src_file.isin(keep)].copy())

    # Xóa ảnh do lần chạy trước tạo ra (theo manifest cũ) để không sót file cũ khi loại/tên thay đổi.
    if MANIFEST.exists():
        for f in pd.read_csv(MANIFEST, dtype=str).get("out_file", pd.Series(dtype=str)).dropna():
            (IMAGES / f).unlink(missing_ok=True)
    write_outputs(df)
    df.drop(columns=["ocr_text", "ocr_json"]).to_csv(MANIFEST, index=False, encoding="utf-8-sig")
    report(df)


def assign_from_manual(df: pd.DataFrame) -> pd.DataFrame:
    """Giữ nguyên product_id/type đã sửa tay, chỉ đặt lại tên file."""
    df = df.sort_values("time").reset_index(drop=True)
    df["warning"] = ""
    names, seen = [], {}
    for r in df.itertuples():
        if r.type == "unassigned" or pd.isna(r.product_id):
            names.append(None)
            continue
        key = f"{r.product_id}_{r.type}"
        seen[key] = seen.get(key, 0) + 1
        names.append(f"{key}.jpg" if seen[key] == 1 else f"{key}_{seen[key]}.jpg")
    df["out_file"] = names
    return df


if __name__ == "__main__":
    main()
