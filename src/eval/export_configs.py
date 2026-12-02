"""Xuất mọi cấu hình thực nghiệm ra configs/experiments/*.yaml để đọc và đối chiếu (đề cương mục 8, cấu trúc thư mục).

    python -m src.eval.export_configs

Nguồn sự thật vẫn là code: preset B0–B5/Oracle trong src/pipeline/rag.py (preset) và ablation A1–A19 trong
src/eval/run_ablation.py (ABLATIONS). File YAML ghi ĐẦY ĐỦ mọi cờ của Config (preset) hoặc phần thay đổi so với B5
(ablation), kèm biến môi trường dữ liệu của cấu hình cuối.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "configs" / "experiments"


def main() -> None:
    from src.eval.run_ablation import ABLATIONS
    from src.pipeline.rag import preset
    OUT.mkdir(parents=True, exist_ok=True)
    env = {"LABELWISE_VLM": "fallback"}  # configs/final.env (vòng 2); vòng 1: LABELWISE_VLM=0, vlm_pack=false
    for name in ["B0", "B1", "B2", "B3", "B4", "B5", "Oracle"]:
        d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(preset(name)).items()}
        doc = {"name": name, "env": env if name in ("B5", "Oracle") else {}, "config": d}
        (OUT / f"{name}.yaml").write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    abl = {aid: {tag: dict(kw) for tag, kw in runs.items()} for aid, runs in ABLATIONS.items()}
    doc = {"base": "B5 vòng 1 (LABELWISE_VLM=0, vlm_pack=false)",
           "note": "mỗi mục: tag lần chạy -> các cờ đổi so với B5; A3–A6 retrieval_only (không gọi LLM)",
           "ablations": abl}
    (OUT / "ablations.yaml").write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"-> {OUT.relative_to(ROOT)}: {', '.join(sorted(p.name for p in OUT.glob('*.yaml')))}")


if __name__ == "__main__":
    main()
