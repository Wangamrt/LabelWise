"""O1 — hậu xử lý OCR theo từ điển miền nhãn thực phẩm (không cần GPU).

    python -m src.offline.ocr_postfix build        # từ điển từ chữ GT split TRAIN ViFoodLabel -> cache/ocr_lexicon.json
    python -m src.offline.ocr_postfix eval dev     # chọn biến thể trên split DEV (EasyOCR từ cache)
    python -m src.offline.ocr_postfix eval test    # báo cáo cuối trên split TEST (EasyOCR, EasyOCR+VietOCR)

Ba bước, chỉ sửa khi chắc chắn:
  1. Số: trong token có chữ số, O/o -> 0 và I/l/| -> 1 ("1O0" -> "100", "Omg" -> "0mg").
  2. Đơn vị: "ng"/"rng" ngay sau một số -> "mg"; "9" dính sau số thập phân không sửa (dễ sai).
  3. Từ: token không có trong từ điển -> (a) khôi phục dấu: từ trong từ điển cùng dạng bỏ dấu, chọn từ xuất hiện
     nhiều nhất; (b) tùy chọn: sửa 1 ký tự với từ dài >= 5 nếu có đúng một ứng viên phổ biến.
Giữ kiểu chữ hoa/thường của token gốc. Từ điển chỉ lấy từ split train để không rò rỉ sang dev/test.

Lưu ý phương pháp: khôi phục dấu theo tần suất có thể sửa sai khi cùng dạng bỏ dấu có nhiều từ hợp lệ
("duong" -> "đường" hay "dương"); vì vậy chỉ sửa khi từ gốc KHÔNG có trong từ điển.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEX = ROOT / "cache" / "ocr_lexicon.json"
MIN_FREQ = 2  # từ phải xuất hiện >= 2 lần trong GT train mới được dùng làm đích sửa

# từ vựng nhãn bổ sung (tên chất, đơn vị) — luôn có trong từ điển
EXTRA = ("năng lượng chất béo bão hòa chuyển hóa đường tổng số đạm protein carbohydrate carbohydrat natri muối "
         "chất xơ cholesterol canxi sắt vitamin kcal kj mg mcg ml thành phần khối lượng tịnh sản xuất tại hạn sử dụng "
         "ngày bảo quản nơi khô ráo thoáng mát giá trị dinh dưỡng khẩu phần trong mỗi sữa bột mì trứng đậu nành "
         "nutrition facts serving size calories total fat saturated trans sodium sugars dietary fiber ingredients "
         "net weight energy").split()


def _nd(s: str) -> str:
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def build() -> dict:
    from src.eval.ocr_cer import load_gt
    from src.eval.ocr_cer import reading_order
    cnt, left, right = Counter(), Counter(), Counter()
    for words in load_gt("train").values():
        for line in reading_order(words).split("\n"):
            toks = re.findall(r"\w+", unicodedata.normalize("NFC", line).lower())
            cnt.update(w for w in toks if not w.isdigit())
            for x, y in zip(toks, toks[1:]):  # ngữ cảnh: từ bên cạnh ở dạng bỏ dấu (chịu được OCR sai dấu)
                left[_nd(x) + " " + y] += 1
                right[x + " " + _nd(y)] += 1
    for w in EXTRA:
        cnt[w] += MIN_FREQ
    lex = {w: c for w, c in cnt.items() if c >= MIN_FREQ}
    data = {"uni": lex, "left": {k: v for k, v in left.items() if v >= 2},
            "right": {k: v for k, v in right.items() if v >= 2}}
    LEX.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"{len(lex)} từ, {len(data['left'])}+{len(data['right'])} cặp ngữ cảnh -> {LEX.relative_to(ROOT)}")
    return data


@lru_cache(maxsize=1)
def _data() -> dict:
    d = json.loads(LEX.read_text(encoding="utf-8")) if LEX.exists() else {}
    return d if "uni" in d else build()


@lru_cache(maxsize=1)
def _variants() -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for w in _data()["uni"]:
        out[_nd(w)].append(w)
    return out


def _context_pick(prev: str, tok: str, nxt: str) -> str:
    """Chọn biến thể dấu của `tok` theo từ bên cạnh ("thanh phân" -> "phần"). Chỉ đổi khi ngữ cảnh ủng hộ rõ:
    điểm ngữ cảnh của ứng viên >= 2 và >= 3 lần điểm của từ gốc."""
    d = _data()
    low = tok.lower()
    cands = _variants().get(_nd(low), [])
    if not cands or cands == [low]:
        return tok

    def score(c: str) -> int:
        return ((d["left"].get(_nd(prev.lower()) + " " + c, 0) if prev else 0)
                + (d["right"].get(c + " " + _nd(nxt.lower()), 0) if nxt else 0))
    best = max(cands, key=score)
    if best != low and score(best) >= 2 and score(best) >= 3 * score(low):
        return _case_like(tok, best)
    return tok


def _fix_context(line: str) -> str:
    toks = list(re.finditer(r"\w+", line))
    out, last = [], 0
    for i, m in enumerate(toks):
        prev = toks[i - 1].group(0) if i else ""
        nxt = toks[i + 1].group(0) if i + 1 < len(toks) else ""
        t = m.group(0)
        out.append(line[last:m.start()] + (t if re.search(r"\d", t) else _context_pick(prev, t, nxt)))
        last = m.end()
    return "".join(out) + line[last:]


@lru_cache(maxsize=1)
def _lexicon() -> tuple[dict, dict, dict]:
    lex = _data()["uni"]
    by_skel: dict[str, str] = {}
    for w, c in sorted(lex.items(), key=lambda x: -x[1]):
        by_skel.setdefault(_nd(w), w)  # dạng bỏ dấu -> từ phổ biến nhất
    by_len: dict[int, list[str]] = defaultdict(list)
    for w in lex:
        by_len[len(w)].append(w)
    return lex, by_skel, by_len


def _case_like(src: str, dst: str) -> str:
    if src.isupper():
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def _fix_number(t: str) -> str:
    if not re.search(r"\d", t):
        m = re.fullmatch(r"[Oo](mg|g|kcal|kj|ml|%)", t)  # "Omg" -> "0mg"
        return "0" + m.group(1) if m else t
    # chỉ đổi chữ dễ nhầm khi nó nằm giữa/sát chữ số
    t = re.sub(r"(?<=\d)[Oo]|[Oo](?=\d)", "0", t)
    t = re.sub(r"(?<=\d)[Il|]|[Il|](?=\d)", "1", t)
    return t


def _fix_word(t: str, edit1: bool, min_len: int = 2) -> str:
    lex, by_skel, by_len = _lexicon()
    low = t.lower()
    if low in lex or len(low) < min_len or re.search(r"\d", low):
        return t
    cand = by_skel.get(_nd(low))
    if cand:
        return _case_like(t, cand)
    if edit1 and len(low) >= 5:
        from rapidfuzz.distance import Levenshtein
        best = [(lex[w], w) for n in (len(low) - 1, len(low), len(low) + 1) for w in by_len.get(n, ())
                if Levenshtein.distance(low, w, score_cutoff=1) <= 1]
        if best:
            best.sort(reverse=True)
            if len(best) == 1 or best[0][0] >= 3 * best[1][0]:  # chỉ sửa khi ứng viên áp đảo
                return _case_like(t, best[0][1])
    return t


def fix_text(text: str, words: bool = True, edit1: bool = False, units: bool = True, context: bool = False,
             g9: bool = False, min_len: int = 2) -> str:
    if not isinstance(text, str) or not text:
        return text
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\w|]+", lambda m: _fix_number(m.group(0)), text)
    if units:
        text = re.sub(r"(?<=\d)(\s?)(?:ng|rng)\b", r"\1mg", text)
    if g9:  # "5 9" -> "5 g": "9" đứng riêng ngay sau một số gần như luôn là chữ g đọc sai
        text = re.sub(r"(?<=\d) 9\b(?![.,]?\d)", " g", text)
    if words:
        text = re.sub(r"\w+", lambda m: _fix_word(m.group(0), edit1, min_len), text)
    if context:
        text = "\n".join(_fix_context(ln) for ln in text.split("\n"))
    return text


VARIANTS = {"goc": None, "so": dict(words=False), "so+dau": dict(words=True),
            "so+dau+sua1": dict(words=True, edit1=True),
            "so+dau+sua1+ngucanh": dict(words=True, edit1=True, context=True),
            "so+dau+sua1+ngucanh+g9": dict(words=True, edit1=True, context=True, g9=True),
            "...+tu>=3": dict(words=True, edit1=True, context=True, g9=True, min_len=3),
            "...+tu>=4": dict(words=True, edit1=True, context=True, g9=True, min_len=4)}


def evaluate(split: str) -> None:
    import pandas as pd

    from src.eval.ocr_cer import CACHE, E2E, load_gt, page_metrics, reading_order
    gt = load_gt(split)
    gt_text = {f: reading_order(w) for f, w in gt.items()}
    systems = {}
    if split == "test":
        for s in ("easyocr", "easyocr_vietocr"):
            p = CACHE / f"e2e_{s}.parquet"
            if p.exists():
                d = pd.read_parquet(p)
                systems[s] = dict(zip(d.file, d.text))
    else:  # dev: chỉ có EasyOCR từ cache OCR của kho
        e = E2E("easyocr")
        systems["easyocr"] = {f: e(f)[0] for f in gt if f in e.cache}
    rows = []
    for s, pred in systems.items():
        for v, kw in VARIANTS.items():
            m = pd.DataFrame([page_metrics(gt_text[f], t if kw is None else fix_text(t, **kw))
                              for f, t in pred.items()])
            rows.append({"split": split, "system": s, "variant": v, "n_images": len(m),
                         "CER": m.edits.sum() / m.gt_chars.sum(), "word_R": m.match.sum() / m.gt_words.sum(),
                         "word_P": m.match.sum() / max(1, m.pred_words.sum())})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "ocr_postfix.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    if not old.empty:
        old = old[old.split != split]
    pd.concat([old, df]).to_csv(out, index=False)
    print(df.round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "eval"])
    ap.add_argument("split", nargs="?", default="dev")
    a = ap.parse_args()
    build() if a.action == "build" else evaluate(a.split)


if __name__ == "__main__":
    main()
