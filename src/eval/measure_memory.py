"""Đo bộ nhớ đỉnh của pipeline B5 như khi chạy app (đề cương mục 4: RAM/VRAM đỉnh).

    python -m src.eval.measure_memory [--n 20]   # -> results/memory.json

Nạp cấu hình cuối (configs/final.env), chạy N câu đầu của bộ dev (không phải bộ đánh giá), lấy mẫu RAM tiến trình
(RSS) mỗi 0,2 s trong suốt quá trình nạp mô hình và trả lời; VRAM đỉnh theo torch.cuda.max_memory_allocated.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    for ln in (ROOT / "configs" / "final.env").read_text(encoding="utf-8").splitlines():
        if "=" in ln and not ln.lstrip().startswith("#"):
            k, v = ln.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    import psutil
    proc, peak, stop = psutil.Process(), [0], threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.2)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    from src.pipeline.rag import Pipeline, preset
    from src.pipeline.registry import REGISTRY
    qs = [json.loads(l) for l in (ROOT / "eval" / "questions_dev.jsonl").read_text(encoding="utf-8").splitlines()][:a.n]
    pipe, cfg = Pipeline(), preset("B5")
    t = time.time()
    for q in qs:
        pipe.answer(q["question"], cfg)
    stop.set()
    th.join()
    res = {"n_questions": len(qs), "ram_peak_mb": round(peak[0] / 2**20, 1),
           "vram_peak_mb": round(REGISTRY.vram_peak_mb(), 1), "sec": round(time.time() - t, 1),
           "models": {n: m.device for n, m in REGISTRY.loaded.items()}}
    (ROOT / "results" / "memory.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(res)


if __name__ == "__main__":
    main()
