"""So sánh các bộ OCR trên ViFoodLabel bằng nhãn chuẩn từng từ (Label Studio: khung + văn bản).

Hai kiểu đo:
  e2e  Cả dây chuyền: hệ thống tự tìm vùng chữ và đọc cả ảnh. So văn bản cả trang với nhãn chuẩn.
  rec  Chỉ nhận dạng: cắt đúng khung từ của nhãn chuẩn rồi cho từng bộ đọc. Tách lỗi đọc khỏi lỗi tìm chữ.

    python -m src.eval.ocr_cer e2e easyocr           # dùng lại cache/ocr/vifoodlabel.parquet
    python -m src.eval.ocr_cer e2e easyocr_vietocr
    python -m src.eval.ocr_cer e2e paddle
    python -m src.eval.ocr_cer e2e qwen3vl
    python -m src.eval.ocr_cer rec easyocr|vietocr|paddle
    python -m src.eval.ocr_cer report                # -> results/ocr_cer.csv, results/ocr_cer.md

Mặc định chạy trên split test (55 ảnh); --split dev|train|all để đổi.
Dự đoán được lưu ở cache/ocr_bench/; chạy lại thì bỏ qua ảnh đã có.

Chỉ số (văn bản chuẩn hóa NFC, gộp khoảng trắng):
  CER        khoảng cách Levenshtein ký tự / số ký tự nhãn chuẩn, trên văn bản xếp theo thứ tự đọc
             (gom từ thành dòng theo tọa độ y, trong dòng xếp theo x). Nhạy với thứ tự đọc.
  word_R/P   recall/precision theo túi từ (không phân biệt hoa thường, bỏ dấu câu), không phụ thuộc
             thứ tự đọc. Recall thấp = thiếu chữ, precision thấp = đọc thừa hoặc sai.
  word_R_nd  recall khi bỏ dấu tiếng Việt: chênh lệch với word_R là phần lỗi chỉ do dấu.
Nhãn chuẩn chỉ gồm chữ được người gán nhãn khoanh, nên precision của mọi hệ thống đều bị kéo xuống
như nhau (chữ trong logo, hoa văn...); dùng để so tương đối giữa các hệ thống.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
VFL = ROOT / "data" / "raw" / "vifoodlabel"
GT_JSON = VFL / "label_studio" / "label_studio_exported_data.json"
IMG_DIR = VFL / "images"
CACHE = ROOT / "cache" / "ocr_bench"
RESULTS = ROOT / "results"
MAX_SIDE = 2560  # giống run_ocr: ảnh 4032px thu nhỏ cho bước tìm chữ

E2E_SYSTEMS = ["easyocr", "easyocr_vietocr", "paddle", "qwen3vl"]
REC_SYSTEMS = ["easyocr", "vietocr", "paddle"]
QWEN = "Qwen/Qwen3-VL-2B-Instruct"
QWEN_PROMPT = ("Chép lại chính xác toàn bộ chữ in trên ảnh nhãn thực phẩm này theo thứ tự đọc, "
               "giữ nguyên dấu tiếng Việt, chữ hoa/thường và con số. Mỗi dòng chữ trên nhãn là một dòng. "
               "Chỉ in ra văn bản, không giải thích, không dùng markdown.")


# ---------- nhãn chuẩn ----------

def load_gt(split: str) -> dict[str, list[tuple[float, float, float, float, str]]]:
    """file ảnh -> danh sách từ (x0, y0, x1, y1, text) theo pixel của ảnh gốc."""
    splits = pd.read_parquet(ROOT / "data" / "processed" / "vifoodlabel.parquet",
                             columns=["file", "split"]).set_index("file").split
    # git chỉ giữ bản nén .json.gz (bản gốc 151 MB vượt giới hạn 100 MB/file của GitHub)
    if GT_JSON.exists():
        tasks = json.loads(GT_JSON.read_text(encoding="utf-8"))
    else:
        with gzip.open(GT_JSON.with_suffix(".json.gz"), "rt", encoding="utf-8") as f:
            tasks = json.load(f)
    out = {}
    for t in tasks:
        file = Path(t["data"]["image"]).name
        if split != "all" and splits.get(file) != split:
            continue
        words = []
        for r in t["annotations"][0]["result"]:
            if r["type"] != "textarea":
                continue
            v, W, H = r["value"], r["original_width"], r["original_height"]
            text = " ".join(v["text"]).strip()
            if not text:
                continue
            x0, y0 = v["x"] * W / 100, v["y"] * H / 100
            words.append((x0, y0, x0 + v["width"] * W / 100, y0 + v["height"] * H / 100, text))
        out[file] = words
    return dict(sorted(out.items()))


# ---------- văn bản & chỉ số ----------

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def strip_diacritics(s: str) -> str:
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in s if unicodedata.category(c) != "Mn"))


def words_of(s: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", s).lower())


def reading_order(items) -> str:
    """Gom khung chữ thành dòng (chồng lấn theo y > 50% chiều cao nhỏ hơn), dòng xếp theo y, trong dòng theo x."""
    items = sorted(items, key=lambda b: (b[1] + b[3]) / 2)
    lines: list[list] = []
    for b in items:
        if lines:
            cur = lines[-1]
            ly0 = np.median([c[1] for c in cur])
            ly1 = np.median([c[3] for c in cur])
            ov = min(ly1, b[3]) - max(ly0, b[1])
            if ov > 0.5 * min(ly1 - ly0, b[3] - b[1]):
                cur.append(b)
                continue
        lines.append([b])
    return "\n".join(" ".join(c[4] for c in sorted(ln, key=lambda c: c[0])) for ln in lines)


def bag_match(gt: list[str], pred: list[str]) -> int:
    return sum((Counter(gt) & Counter(pred)).values())


def page_metrics(gt_text: str, pred_text: str) -> dict:
    g, p = norm(gt_text), norm(pred_text)
    gw, pw = words_of(g), words_of(p)
    gwn, pwn = [strip_diacritics(w) for w in gw], [strip_diacritics(w) for w in pw]
    return {
        "gt_chars": len(g),
        "edits": Levenshtein.distance(p, g),
        "edits_nocase": Levenshtein.distance(p.lower(), g.lower()),
        "gt_words": len(gw), "pred_words": len(pw),
        "match": bag_match(gw, pw), "match_nd": bag_match(gwn, pwn),
        "wedits": Levenshtein.distance(pw, gw),  # WER: khoảng cách sửa theo chuỗi từ (phụ thuộc thứ tự đọc)
    }


# ---------- đọc ảnh ----------

def imread(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def crop(img: np.ndarray, x0, y0, x1, y1, pad: float = 0.08) -> np.ndarray:
    h = y1 - y0
    H, W = img.shape[:2]
    x0, x1 = int(max(0, x0 - pad * h)), int(min(W, x1 + pad * h))
    y0, y1 = int(max(0, y0 - pad * h)), int(min(H, y1 + pad * h))
    return img[y0:y1, x0:x1]


def _easyocr_reader():
    import easyocr
    return easyocr.Reader(["vi", "en"], gpu=True, verbose=False)


def _vietocr():
    import torch
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor
    cfg = Cfg.load_config_from_name("vgg_transformer")
    cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["predictor"]["beamsearch"] = False
    return Predictor(cfg)


def _vietocr_batch(pred, crops: list[np.ndarray], bs: int = 64) -> list[str]:
    from PIL import Image
    out = []
    for i in range(0, len(crops), bs):
        ims = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops[i:i + bs]]
        out += pred.predict_batch(ims)
    return out


def _paddle_ocr():
    from paddleocr import PaddleOCR
    return PaddleOCR(lang="vi", use_doc_orientation_classify=False, use_doc_unwarping=False,
                     use_textline_orientation=False, device="cpu")


def _paddle_rec():
    from paddleocr import TextRecognition
    # cùng mô hình nhận dạng mà PaddleOCR(lang="vi") tự chọn ở e2e, để hai kiểu đo so được với nhau
    return TextRecognition(model_name="PP-OCRv6_medium_rec", device="cpu")


# ---------- e2e: mỗi hàm trả về (văn bản theo thứ tự đọc, số khung) cho một ảnh ----------

class E2E:
    def __init__(self, system: str):
        self.system = system
        if system == "easyocr":
            o = pd.read_parquet(ROOT / "cache" / "ocr" / "vifoodlabel.parquet",
                                columns=["file", "ocr_json", "ocr_ms"])
            self.cache = dict(zip(o.file, o.ocr_json))
            self.ms = dict(zip(o.file, o.ocr_ms))  # thời gian đo lúc chạy run_ocr
        elif system == "easyocr_vietocr":
            self.reader, self.viet = _easyocr_reader(), _vietocr()
        elif system == "paddle":
            self.paddle = _paddle_ocr()
        elif system == "qwen3vl":
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            self.torch = torch
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                QWEN, dtype=torch.bfloat16, device_map="cuda").eval()
            # ~1600 token ảnh: đủ đọc chữ nhãn mà vẫn vừa 8 GB VRAM
            self.proc = AutoProcessor.from_pretrained(QWEN, min_pixels=256 * 32 * 32,
                                                      max_pixels=1600 * 32 * 32)
        else:
            raise ValueError(system)

    def __call__(self, file: str) -> tuple[str, int]:
        return getattr(self, "_" + self.system)(file)

    def _easyocr(self, file):
        items = []
        for d in json.loads(self.cache[file]):
            pts = np.array(d["box"])
            items.append((*pts.min(0), *pts.max(0), d["text"]))
        items = [(b[0], b[1], b[2], b[3], b[4]) for b in items]
        return reading_order(items), len(items)

    def _easyocr_vietocr(self, file):
        img = imread(IMG_DIR / file)
        s = min(1.0, MAX_SIDE / max(img.shape[:2]))
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        hor, free = self.reader.detect(small)
        boxes = [(b[0], b[2], b[1], b[3]) for b in hor[0]]  # [x_min, x_max, y_min, y_max] -> xyxy
        boxes += [(*np.array(p).min(0), *np.array(p).max(0)) for p in free[0]]
        boxes = [tuple(v / s for v in b) for b in boxes if b[2] > b[0] and b[3] > b[1]]
        crops = [crop(img, *b, pad=0.0) for b in boxes]
        keep = [i for i, c in enumerate(crops) if c.size and min(c.shape[:2]) >= 4]
        texts = _vietocr_batch(self.viet, [crops[i] for i in keep])
        items = [(*boxes[i], t) for i, t in zip(keep, texts)]
        return reading_order(items), len(items)

    def _paddle(self, file):
        img = imread(IMG_DIR / file)
        s = min(1.0, MAX_SIDE / max(img.shape[:2]))
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        res = self.paddle.predict(small)[0]
        items = []
        for poly, t in zip(res["rec_polys"], res["rec_texts"]):
            p = np.array(poly) / s
            items.append((*p.min(0), *p.max(0), t))
        return reading_order(items), len(items)

    def _qwen3vl(self, file):
        from PIL import Image
        im = Image.open(IMG_DIR / file)
        from PIL import ImageOps
        im = ImageOps.exif_transpose(im).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": im},
                                             {"type": "text", "text": QWEN_PROMPT}]}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=2048, do_sample=False,
                                      repetition_penalty=1.05)
        text = self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return text.strip(), text.count("\n") + 1


def run_e2e(system: str, split: str, limit: int | None) -> None:
    gt = load_gt(split)
    files = list(gt)[:limit] if limit else list(gt)
    out = CACHE / f"e2e_{system}.parquet"
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["file", "text", "n_items", "secs"])
    todo = [f for f in files if f not in set(done.file)]
    if not todo:
        print("Đã có đủ dự đoán.")
        return
    runner = E2E(system)
    rows = []
    for i, f in enumerate(tqdm(todo, desc=system)):
        t = time.time()
        text, n = runner(f)
        secs = runner.ms[f] / 1000 if system == "easyocr" else time.time() - t
        rows.append({"file": f, "text": text, "n_items": n, "secs": round(secs, 2)})
        if (i + 1) % 10 == 0 or i + 1 == len(todo):  # lưu dần, dừng giữa chừng không mất kết quả
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            rows = []
            CACHE.mkdir(parents=True, exist_ok=True)
            done.to_parquet(out, index=False)
    print(f"{len(done)} ảnh -> {out.relative_to(ROOT)}")


# ---------- rec: đọc từng từ đã cắt theo khung chuẩn ----------

def run_rec(system: str, split: str, limit: int | None) -> None:
    gt = load_gt(split)
    files = list(gt)[:limit] if limit else list(gt)
    out = CACHE / f"rec_{system}.parquet"
    if out.exists() and set(files) <= set(pd.read_parquet(out, columns=["file"]).file):
        print("Đã có đủ dự đoán.")
        return
    if system == "easyocr":
        model = _easyocr_reader()
    elif system == "vietocr":
        model = _vietocr()
    elif system == "paddle":
        model = _paddle_rec()
    else:
        raise ValueError(system)
    rows = []
    for f in tqdm(files, desc=f"rec {system}"):
        img = imread(IMG_DIR / f)
        words = gt[f]
        t = time.time()
        if system == "easyocr":
            grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            preds = []
            for w in words:  # recognize() gộp nhiều khung theo dòng nên gọi từng khung một
                c = crop(grey, *w[:4])
                r = model.recognize(c, detail=0, batch_size=1) if c.size else []
                preds.append(" ".join(r))
        else:
            crops = [crop(img, *w[:4]) for w in words]
            ok = [i for i, c in enumerate(crops) if c.size and min(c.shape[:2]) >= 2]
            preds = [""] * len(words)
            if system == "vietocr":
                res = _vietocr_batch(model, [crops[i] for i in ok])
            else:
                res = [r["rec_text"] for r in model.predict(input=[crops[i] for i in ok], batch_size=32)]
            for i, r in zip(ok, res):
                preds[i] = r
        secs = (time.time() - t) / max(1, len(words))
        rows += [{"file": f, "idx": k, "gt": w[4], "pred": p, "secs": secs} for k, (w, p) in enumerate(zip(words, preds))]
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"{len(rows)} từ -> {out.relative_to(ROOT)}")


# ---------- báo cáo ----------

def report(split: str) -> pd.DataFrame:
    gt = load_gt(split)
    gt_text = {f: reading_order(w) for f, w in gt.items()}
    rows = []
    for s in E2E_SYSTEMS:
        p = CACHE / f"e2e_{s}.parquet"
        if not p.exists():
            continue
        pred = pd.read_parquet(p)
        pred = pred[pred.file.isin(gt)]
        if pred.empty:
            continue
        m = pd.DataFrame([page_metrics(gt_text[r.file], r.text) for r in pred.itertuples()])
        rows.append({
            "mode": "e2e", "system": s, "n_images": len(pred),
            "CER": m.edits.sum() / m.gt_chars.sum(),
            "CER_nocase": m.edits_nocase.sum() / m.gt_chars.sum(),
            "WER": m.wedits.sum() / m.gt_words.sum(),
            "word_R": m.match.sum() / m.gt_words.sum(),
            "word_P": m.match.sum() / max(1, m.pred_words.sum()),
            "word_R_nd": m.match_nd.sum() / m.gt_words.sum(),
            "sec_per_img": pred.secs.mean(),
        })
    for s in REC_SYSTEMS:
        p = CACHE / f"rec_{s}.parquet"
        if not p.exists():
            continue
        r = pd.read_parquet(p)
        r = r[r.file.isin(gt)]
        g, pr = r["gt"].map(norm), r["pred"].fillna("").map(norm)  # r.gt là phép so sánh của pandas
        edits = [Levenshtein.distance(a, b) for a, b in zip(pr, g)]
        edits_nc = [Levenshtein.distance(a.lower(), b.lower()) for a, b in zip(pr, g)]
        nd = [strip_diacritics(a.lower()) == strip_diacritics(b.lower()) for a, b in zip(pr, g)]
        rows.append({
            "mode": "rec", "system": s, "n_images": r.file.nunique(), "n_words": len(r),
            "CER": sum(edits) / g.str.len().sum(),
            "CER_nocase": sum(edits_nc) / g.str.len().sum(),
            "WER": 1 - float(np.mean(pr.values == g.values)),  # từng từ đơn lẻ: WER = 1 − word_acc
            "word_acc": float(np.mean(pr.values == g.values)),
            "word_acc_nocase": float(np.mean(pr.str.lower().values == g.str.lower().values)),
            "word_acc_nd": float(np.mean(nd)),
            "ms_per_word": r.groupby("file").secs.first().mean() * 1000,
        })
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "ocr_cer.csv", index=False)
    (RESULTS / "ocr_cer.md").write_text(df.round(4).to_markdown(index=False), encoding="utf-8")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["e2e", "rec", "report"])
    ap.add_argument("system", nargs="?")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test", "all"])
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N ảnh đầu (thử)")
    a = ap.parse_args()
    if a.mode == "e2e":
        run_e2e(a.system, a.split, a.limit)
    elif a.mode == "rec":
        run_rec(a.system, a.split, a.limit)
    else:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(report(a.split).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
