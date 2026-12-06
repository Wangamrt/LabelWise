"""O2 — VLM đọc ảnh nhãn có mục tiêu, OFFLINE: ảnh dinh dưỡng / thành phần -> JSON có cấu trúc.

    python -m src.offline.vlm_extract run vfl-test     # 55 ảnh split test ViFoodLabel -> cache/vlm/vfl-test.parquet
    python -m src.offline.vlm_extract run kb           # ảnh nhãn/dinh dưỡng/thành phần trong kho -> cache/vlm/kb.parquet
    python -m src.offline.vlm_extract eval             # độ chính xác trích trường dinh dưỡng trên split test,
                                                       # so với OCR + dò dòng theo từ khóa (-> results/vlm_extract.csv)

Khác OCR chép toàn trang: VLM được hỏi đúng thứ hệ thống cần (bảng dinh dưỡng, thành phần, cảnh báo dị ứng,
khối lượng, nhà sản xuất) và trả JSON; bố cục bảng lộn xộn / chữ cong là điểm yếu của OCR truyền thống nhưng VLM
xử lý được. Chạy offline nên không ảnh hưởng độ trễ khi trả lời. Pipeline dùng bằng LABELWISE_VLM=1: các dòng
"[VLM] ..." được thêm vào đầu ocr_text của ảnh tương ứng (OCR gốc vẫn giữ để đối chiếu).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "cache" / "vlm"
MODEL = "Qwen/Qwen3-VL-2B-Instruct"
PROMPT = (
    "Đây là ảnh nhãn thực phẩm. Đọc nhãn và trả về DUY NHẤT một đối tượng JSON (không markdown) với các khóa:\n"
    '{"nutrition_basis": "khẩu phần mà bảng dinh dưỡng áp dụng, vd \\"100 g\\", \\"100 ml\\", \\"1 gói 30 g\\"",\n'
    ' "nutrients": [{"name": "tên chất như in trên nhãn", "value": "số", "unit": "đơn vị"}],\n'
    ' "ingredients": "danh sách thành phần như in trên nhãn",\n'
    ' "allergen_warning": "cảnh báo dị ứng như in trên nhãn",\n'
    ' "net_weight": "khối lượng tịnh", "manufacturer": "nhà sản xuất"}\n'
    "Chép số và chữ CHÍNH XÁC như trên nhãn, giữ dấu tiếng Việt. Thông tin không có trên ảnh thì để chuỗi rỗng "
    "hoặc danh sách rỗng. Nếu bảng có nhiều cột (trên 100 g và trên khẩu phần), lấy cột trên 100 g/100 ml.")


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    s = m.group(0)
    for attempt in (s, re.sub(r",\s*([}\]])", r"\1", s)):  # bỏ dấu phẩy thừa cuối danh sách
        try:
            d = json.loads(attempt)
            return d if isinstance(d, dict) else None
        except json.JSONDecodeError:
            continue
    return salvage(text)


def salvage(text: str) -> dict | None:
    """JSON bị cụt (VLM sinh lặp danh sách thành phần tới hết token — 3/20 ảnh đầu): cứu phần đã sinh trọn vẹn —
    khẩu phần và từng chất dinh dưỡng {name, value, unit} đóng ngoặc đầy đủ."""
    out: dict = {}
    m = re.search(r'"nutrition_basis"\s*:\s*"([^"]*)"', text or "")
    if m:
        out["nutrition_basis"] = m.group(1)
    nut = []
    for obj in re.findall(r"\{[^{}]*\"name\"[^{}]*\}", text or ""):
        try:
            nut.append(json.loads(obj))
        except json.JSONDecodeError:
            continue
    if nut:
        out["nutrients"] = nut
    return out or None


def to_lines(d: dict | None) -> str:
    """JSON -> các dòng chữ để đưa vào bằng chứng (đánh dấu [VLM] để LLM/người đọc biết nguồn)."""
    if not d:
        return ""
    out = []
    basis = str(d.get("nutrition_basis") or "").strip()
    for n in d.get("nutrients") or []:
        if isinstance(n, dict) and n.get("name") and str(n.get("value", "")).strip():
            out.append(f"[VLM] {n['name']}: {n['value']} {n.get('unit', '')}".strip()
                       + (f" (per {basis})" if basis else ""))
    for k, lab in (("ingredients", "Thành phần"), ("allergen_warning", "Cảnh báo dị ứng"),
                   ("net_weight", "Khối lượng tịnh"), ("manufacturer", "Nhà sản xuất")):
        v = d.get(k) or ""
        if isinstance(v, list):  # VLM đôi khi trả danh sách thay vì chuỗi; bỏ mục lặp
            v = ", ".join(dict.fromkeys(str(x).strip() for x in v if str(x).strip()))
        v = str(v).strip()
        if v:
            out.append(f"[VLM] {lab}: {v}")
    return "\n".join(out)


class VLM:
    def __init__(self, max_pixels: int = 1600 * 32 * 32):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
        self.proc = AutoProcessor.from_pretrained(MODEL, min_pixels=256 * 32 * 32, max_pixels=max_pixels)

    def __call__(self, path: Path, prompt: str = PROMPT, max_new_tokens: int = 1024) -> str:
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.05)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


PACK_OUT = ROOT / "cache" / "vlm_pack"
PACK_PROMPT = ("Sản phẩm trong ảnh được đóng gói dạng gì? Chọn đúng MỘT từ trong danh sách: lon, chai, hộp, gói, "
               "hũ, ly, khay, khác. Chỉ trả lời đúng một từ đó.")
PACK_MAP = {"lon": "can", "chai": "bottle", "hộp": "box", "hop": "box", "gói": "bag", "goi": "bag", "túi": "bag",
            "hũ": "jar", "hu": "jar", "ly": "cup", "cốc": "cup", "khay": "tray"}
PACK_VI = {"can": "lon", "bottle": "chai", "box": "hộp", "bag": "gói/túi", "jar": "hũ", "cup": "ly/cốc", "tray": "khay"}


def pack_label(raw: str) -> str | None:
    """Câu trả lời của VLM -> loại bao bì chuẩn (can/bottle/box/bag/jar/cup/tray) hoặc None."""
    w = (raw or "").strip().lower().split()
    return PACK_MAP.get(w[0].strip(".,:;")) if w else None


def run_pack(limit: int | None = None, all_fronts: bool = False) -> None:
    """Đọc dạng bao bì từ ảnh MẶT TRƯỚC của SP có câu hỏi bao bì trong mọi bộ câu hỏi (dev, dev2, bộ chính, eval2)."""
    meta = pd.read_parquet(ROOT / "data" / "processed" / "metadata.parquet")
    pids = set()
    for f in (ROOT / "eval").glob("questions*.jsonl"):
        if f.name.endswith("_draft.jsonl") and (ROOT / "eval" / f.name.replace("_draft", "")).exists():
            continue
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip() and json.loads(x).get("type") == "answerable_visual":
                pids.add(json.loads(x).get("product_id"))
    fr = meta[(meta.image_type == "front") & (meta.product_id.isin(pids) | all_fronts)]  # "pack all": mọi ảnh mặt trước (cho app)
    PACK_OUT.mkdir(parents=True, exist_ok=True)
    out = PACK_OUT / "pack.parquet"
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["img_id", "raw", "secs"])
    todo = fr[~fr.img_id.isin(set(done.img_id))].head(limit)
    print(f"{len(todo)} ảnh mặt trước cần đọc bao bì -> {out.relative_to(ROOT)}", flush=True)
    if todo.empty:
        return
    vlm, rows = VLM(), []
    for r in todo.itertuples():
        t = time.time()
        try:
            raw = vlm(ROOT / r.image_path, PACK_PROMPT, max_new_tokens=8)
        except Exception as ex:
            raw = f"ERROR {ex!r}"[:200]
        rows.append({"img_id": r.img_id, "raw": raw, "secs": time.time() - t})
    done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    done.to_parquet(out, index=False)
    print(f"xong: {len(done)} ảnh, nhãn: {done.raw.map(pack_label).value_counts(dropna=False).to_dict()}")


def targets(name: str) -> pd.DataFrame:
    meta = pd.read_parquet(ROOT / "data" / "processed" / "metadata.parquet")
    if name == "vfl-test":
        vfl = pd.read_parquet(ROOT / "data" / "processed" / "vifoodlabel.parquet", columns=["file", "split"])
        files = set(vfl[vfl.split == "test"].file)
        return meta[(meta.source == "ViFoodLabel") & meta.file.isin(files)]
    text_imgs = meta.image_type.isin(["label", "nutrition", "ingredients", "barcode"]) & meta.usable
    if name == "kb":  # ảnh có chữ cần đọc trong toàn kho (~2.500 ảnh, chạy qua đêm)
        # ưu tiên nguồn tiếng Việt (OCR yếu nhất) và ảnh dinh dưỡng/thành phần: dừng giữa chừng vẫn có phần quan trọng
        sel = meta[text_imgs]
        src = {"self": 0, "ViFoodLabel": 1, "OFF-VN": 2, "OFF-INTL": 3}
        typ = {"nutrition": 0, "ingredients": 0, "label": 1, "barcode": 2}
        return sel.assign(_s=sel.source.map(src), _t=sel.image_type.map(typ)).sort_values(
            ["_s", "_t", "img_id"]).drop(columns=["_s", "_t"])
    if name in ("round2", "eval3"):  # SP của dev2 / eval2 (vòng 2) hoặc eval3 (bộ mới sau khi chốt cấu hình)
        pids = set()
        files = ("questions_eval3_draft.jsonl",) if name == "eval3" else ("questions_dev2_draft.jsonl",
                                                                           "questions_eval2_draft.jsonl")
        for f in files:
            p = ROOT / "eval" / f
            if p.exists():
                pids |= {json.loads(x).get("product_id") for x in p.read_text(encoding="utf-8").splitlines() if x.strip()}
        return meta[text_imgs & meta.product_id.isin(pids)]
    if name == "gaps":  # SP thiếu bảng dinh dưỡng hoặc thành phần: nơi duy nhất chế độ VLM dự phòng dùng tới (~111 ảnh)
        p = meta.drop_duplicates("product_id")
        has = lambda c: p[c].fillna("").astype(str).str.strip().ne("") & p[c].astype(str).ne("{}")  # noqa: E731
        miss = set(p[~has("nutriments") | ~has("ingredients_text")].product_id)
        return meta[text_imgs & meta.product_id.isin(miss)]
    if name == "dec":  # đủ để QUYẾT ĐỊNH bật VLM + so công bằng: nhóm không-metadata + dev + dev không-metadata
        pids = set()
        for f in ("questions_nometa.jsonl", "questions_nometa_extra.jsonl", "questions_dev.jsonl",
                  "questions_nometa_dev.jsonl"):
            p = ROOT / "eval" / f
            if p.exists():
                pids |= {json.loads(x).get("product_id") for x in p.read_text(encoding="utf-8").splitlines() if x.strip()}
        return meta[text_imgs & meta.product_id.isin(pids)]
    if name == "nometa":  # chỉ SP của nhóm không-metadata (để so VLM bật/tắt công bằng trên nhóm này)
        pids = set()
        for f in ("questions_nometa.jsonl", "questions_nometa_extra.jsonl"):
            p = ROOT / "eval" / f
            if p.exists():
                pids |= {json.loads(x).get("product_id") for x in p.read_text(encoding="utf-8").splitlines() if x.strip()}
        return meta[text_imgs & meta.product_id.isin(pids)]
    if name == "qa":  # chỉ SP có trong các bộ câu hỏi (chính / dev / không-metadata): đủ để đo hiệu quả QA
        # thứ tự ưu tiên (dừng giữa chừng vẫn dùng được): nhóm không-metadata -> bộ chính -> dev
        prio: dict[str, int] = {}
        for k, f in enumerate(("questions_nometa_draft.jsonl", "questions_nometa.jsonl", "questions_draft.jsonl",
                               "questions.jsonl", "questions_dev.jsonl", "questions_nometa_dev.jsonl",
                               "questions_extra.jsonl", "questions_extra2.jsonl", "questions_nometa_extra.jsonl")):
            p = ROOT / "eval" / f
            if p.exists():
                for x in p.read_text(encoding="utf-8").splitlines():
                    pid = json.loads(x).get("product_id") if x.strip() else None
                    if pid:
                        prio.setdefault(pid, k)
        sel = meta[text_imgs & meta.product_id.isin(prio)]
        return sel.assign(_p=sel.product_id.map(prio)).sort_values(["_p", "img_id"]).drop(columns="_p")
    raise ValueError(name)


def run(name: str, limit: int | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{name}.parquet"
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["img_id", "raw", "secs"])
    todo = targets(name)
    # bỏ ảnh đã đọc ở bất kỳ phạm vi nào (vfl-test, qa, kb dùng chung kết quả)
    seen = set(done.img_id)
    for f in OUT.glob("*.parquet"):
        if f != out:
            seen |= set(pd.read_parquet(f, columns=["img_id"]).img_id)
    todo = todo[~todo.img_id.isin(seen)].head(limit)
    print(f"{len(todo)} ảnh cần đọc -> {out.relative_to(ROOT)}", flush=True)
    if todo.empty:
        return
    vlm, rows = VLM(), []
    for i, r in enumerate(todo.itertuples(), 1):
        t = time.time()
        try:
            raw = vlm(ROOT / r.image_path)
        except Exception as ex:  # ảnh hỏng / OOM: ghi lỗi, đi tiếp
            raw = f"ERROR {ex!r}"[:300]
        rows.append({"img_id": r.img_id, "raw": raw, "secs": time.time() - t})
        if i % 10 == 0 or i == len(todo):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            rows = []
            done.to_parquet(out, index=False)
            print(f"  {i}/{len(todo)}  {done.secs.tail(10).mean():.1f} s/ảnh", flush=True)


# ---------- đánh giá trích trường dinh dưỡng (split test ViFoodLabel) ----------

def _first_num(s: str) -> float | None:
    m = re.search(r"\d+(?:[.,]\d+)?", str(s or ""))
    return float(m.group(0).replace(",", ".")) if m else None


def gold_fields() -> list[dict]:
    """(file, khóa chất, giá trị) từ bảng dinh dưỡng do người gán nhãn (KIE) của split test."""
    from src.pipeline.rag import NUTRIENTS, has_kw
    vfl = pd.read_parquet(ROOT / "data" / "processed" / "vifoodlabel.parquet")
    rows = []
    for r in vfl[vfl.split == "test"].itertuples():
        for name, val in json.loads(r.nutrition_json or "{}").items():
            key = next((k for k, kws, _ in NUTRIENTS if has_kw(name, kws)), None)
            v = _first_num(val)
            if key and v is not None and not any(x["file"] == r.file and x["key"] == key for x in rows):
                rows.append({"file": r.file, "key": key, "value": v})
    return rows


def _match(pred: float | None, gold: float) -> bool:
    return pred is not None and abs(pred - gold) <= max(0.01 * abs(gold), 1e-6)


def from_ocr(text: str, key: str) -> float | None:
    """Đường cơ sở: dòng OCR đầu tiên có tên chất -> số đầu tiên sau tên chất (cùng dòng hoặc dòng kế)."""
    from src.pipeline.rag import NUTRIENTS, has_kw
    kws = next(kw for k, kw, _ in NUTRIENTS if k == key)
    lines = (text or "").split("\n")
    for i, ln in enumerate(lines):
        if has_kw(ln, kws):
            for cand in (ln, " ".join(lines[i:i + 2])):
                v = _first_num(cand)
                if v is not None:
                    return v
    return None


def from_vlm(d: dict | None, key: str) -> float | None:
    from src.pipeline.rag import NUTRIENTS, has_kw
    kws = next(kw for k, kw, _ in NUTRIENTS if k == key)
    for n in (d or {}).get("nutrients") or []:
        if isinstance(n, dict) and has_kw(str(n.get("name", "")), kws):
            return _first_num(n.get("value"))
    return None


def evaluate() -> pd.DataFrame:
    from src.eval.ocr_cer import CACHE
    from src.offline.ocr_postfix import fix_text
    gold = gold_fields()
    meta = pd.read_parquet(ROOT / "data" / "processed" / "metadata.parquet", columns=["img_id", "file", "source"])
    f2id = dict(zip(meta[meta.source == "ViFoodLabel"].file, meta[meta.source == "ViFoodLabel"].img_id))
    systems: dict[str, callable] = {}
    for s in ("easyocr", "easyocr_vietocr", "qwen3vl"):
        p = CACHE / f"e2e_{s}.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            txt = dict(zip(d.file, d.text))
            systems[f"OCR {s} + dò dòng"] = lambda f, k, txt=txt: from_ocr(txt.get(f, ""), k)
            if s != "qwen3vl":
                fixed = {f: fix_text(t, edit1=True, context=True, g9=True, min_len=3) for f, t in txt.items()}
                systems[f"OCR {s} + O1 + dò dòng"] = lambda f, k, txt=fixed: from_ocr(txt.get(f, ""), k)
    p = OUT / "vfl-test.parquet"
    if p.exists():
        v = pd.read_parquet(p)
        js = {r.img_id: parse_json(r.raw) for r in v.itertuples()}
        systems["VLM JSON (Qwen3-VL-2B)"] = lambda f, k: from_vlm(js.get(f2id.get(f)), k)
        print(f"VLM: JSON hợp lệ {sum(x is not None for x in js.values())}/{len(js)} ảnh, "
              f"{v.secs.mean():.1f} s/ảnh")
    rows = []
    for name, fn in systems.items():
        ok = [_match(fn(g["file"], g["key"]), g["value"]) for g in gold]
        rows.append({"system": name, "n_fields": len(ok), "field_acc": sum(ok) / max(1, len(ok))})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "vlm_extract.csv", index=False)
    print(df.round(3).to_string(index=False))
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["run", "eval", "pack"])
    ap.add_argument("name", nargs="?", default="vfl-test")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.action == "pack":
        return run_pack(a.limit, all_fronts=(a.name == "all"))
    run(a.name, a.limit) if a.action == "run" else evaluate()


if __name__ == "__main__":
    main()
