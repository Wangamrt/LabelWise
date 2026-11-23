"""Chuẩn hóa ViFoodLabel thành một bảng: data/processed/vifoodlabel.parquet.

49/550 file trong processed/dataset/*.json của bản gốc không phải JSON hợp lệ
(dấu phẩy thừa, xuống dòng thô trong chuỗi, file rỗng). Hàm `parse_lenient` sửa
các lỗi đó; file nào vẫn không đọc được thì giữ meta và đánh dấu parse_status='failed'.

    python -m src.data.load_vifoodlabel
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "raw" / "vifoodlabel"
OUT = ROOT / "data" / "processed" / "vifoodlabel.parquet"

_TRAILING_COMMA = re.compile(r",(\s*[\]}])")
_KEY_LINE = re.compile(r'^"([^"]+)"\s*:\s*(.*)$')


def _string_body(s: str) -> str:
    """Nội dung chuỗi trên một dòng: bỏ nháy mở, dấu phẩy/nháy đóng ở cuối (kể cả khi thiếu)."""
    s = s[1:].rstrip().rstrip(",").rstrip()
    return s[:-1] if s.endswith('"') else s


def _rebuild_by_line(text: str) -> str:
    """File gốc được định dạng mỗi phần tử một dòng, nên sửa nháy/dấu phẩy sai theo từng dòng."""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.strip(",") == "":
            continue
        m = _KEY_LINE.match(s)
        if m:
            key, rest = m.groups()
            if rest.startswith('"'):
                out.append(f"{json.dumps(key)}: {json.dumps(_string_body(rest), ensure_ascii=False)},")
            else:
                out.append(f"{json.dumps(key)}: {rest}")
        elif s.startswith('"'):
            out.append(json.dumps(_string_body(s), ensure_ascii=False) + ",")
        else:
            out.append(re.sub(r",{2,}", ",", s))
    return _TRAILING_COMMA.sub(r"\1", "\n".join(out))


def parse_lenient(text: str) -> tuple[dict | None, str]:
    try:
        return json.loads(text), "ok"
    except json.JSONDecodeError:
        pass
    if not text.strip():
        return None, "failed"
    for fix in (lambda t: _TRAILING_COMMA.sub(r"\1", t), _rebuild_by_line):
        try:
            return json.loads(fix(text), strict=False), "repaired"
        except json.JSONDecodeError:
            continue
    return None, "failed"


def main() -> None:
    meta = json.loads((SRC / "processed" / "dataset_meta.json").read_text(encoding="utf-8"))
    splits = json.loads((SRC / "processed" / "splits.json").read_text(encoding="utf-8"))
    split_of = {i: s for s, ids in splits.items() if isinstance(ids, list) for i in ids}

    rows = []
    for vid, m in sorted(meta.items()):
        rec, status = parse_lenient(
            (SRC / "processed" / "dataset" / f"{vid}.json").read_text(encoding="utf-8"))
        kie = (rec or {}).get("kie", {})
        rows.append({
            "vfl_id": vid,
            "file": f"{vid}.jpeg",
            "split": split_of.get(vid),
            "category": m.get("product_category"),
            "width": m.get("image_width"),
            "height": m.get("image_height"),
            "material": m.get("material"),
            "product_name": kie.get("product_name") or None,
            "net_weight": kie.get("net_weight") or None,
            "manufacturer": kie.get("manufacturer") or None,
            "origin": kie.get("origin") or None,
            "mfg_date": kie.get("mfg_date") or None,
            "expiry_date": kie.get("expiry_date") or None,
            "ingredients": kie.get("ingredients") or [],
            "additives": kie.get("additives") or [],
            "warnings": kie.get("warnings") or [],
            "nutrition_json": json.dumps(kie.get("nutrition_value") or {}, ensure_ascii=False),
            "n_nutrition": len(kie.get("nutrition_value") or {}),
            "parse_status": status,
            "source": "ViFoodLabel",
            "license": "CC BY-NC 4.0",
            "source_url": "https://doi.org/10.17632/v97x4ys84h.1",
        })
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)

    print(f"{len(df)} ảnh -> {OUT.relative_to(ROOT)}")
    print("parse_status:", df.parse_status.value_counts().to_dict())
    if (df.parse_status == "failed").any():
        print("  failed:", df.loc[df.parse_status == "failed", "vfl_id"].tolist())
    print("\nDanh mục:\n" + df.category.value_counts().to_string())
    has = lambda c: int(df[c].map(lambda v: bool(v) if not isinstance(v, float) else False).sum())
    print("\nSố ảnh có trường:", {c: has(c) for c in
          ["product_name", "net_weight", "manufacturer", "origin", "mfg_date", "expiry_date",
           "ingredients", "additives", "warnings"]}, "| nutrition:", int((df.n_nutrition > 0).sum()))
    names = df.product_name.dropna().str.upper().str.strip()
    print(f"Tên sản phẩm khác nhau: {names.nunique()} / {len(names)}")


if __name__ == "__main__":
    main()
