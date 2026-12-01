"""ModelRegistry: nạp mô hình theo tên trong configs/models.yaml, lười (lần gọi đầu mới nạp), có unload().

    from src.pipeline.registry import REGISTRY
    m = REGISTRY.get("clip")      # -> Loaded(model, proc, device, dtype)
    REGISTRY.unload("clip")

Hết VRAM khi nạp -> thử lại trên CPU (fp32) và ghi lại lý do trong REGISTRY.events.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "models.yaml"
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


@dataclass
class Loaded:
    name: str
    model: Any
    proc: Any
    device: str
    dtype: torch.dtype
    load_ms: float


def _load(kind: str, ckpt: str, device: str, dtype: torch.dtype):
    import transformers as T
    if kind == "clip":
        return T.CLIPModel.from_pretrained(ckpt, dtype=dtype), T.CLIPProcessor.from_pretrained(ckpt)
    if kind == "e5":
        return T.AutoModel.from_pretrained(ckpt, dtype=dtype), T.AutoTokenizer.from_pretrained(ckpt)
    if kind == "blip_itm":
        return T.BlipForImageTextRetrieval.from_pretrained(ckpt, dtype=dtype), T.BlipProcessor.from_pretrained(ckpt)
    if kind == "blip_vqa":
        return T.BlipForQuestionAnswering.from_pretrained(ckpt, dtype=dtype), T.BlipProcessor.from_pretrained(ckpt)
    if kind == "blip_caption":
        return (T.BlipForConditionalGeneration.from_pretrained(ckpt, dtype=dtype),
                T.BlipProcessor.from_pretrained(ckpt))
    if kind == "cross_encoder":
        return (T.AutoModelForSequenceClassification.from_pretrained(ckpt, dtype=dtype),
                T.AutoTokenizer.from_pretrained(ckpt))
    if kind == "seq2seq":
        return T.AutoModelForSeq2SeqLM.from_pretrained(ckpt, dtype=dtype), T.AutoTokenizer.from_pretrained(ckpt)
    if kind == "causal":
        return T.AutoModelForCausalLM.from_pretrained(ckpt, dtype=dtype), T.AutoTokenizer.from_pretrained(ckpt)
    raise ValueError(f"loại mô hình lạ: {kind}")


class ModelRegistry:
    def __init__(self, config: Path = CONFIG):
        self.specs: dict[str, dict] = yaml.safe_load(config.read_text(encoding="utf-8"))
        self.loaded: dict[str, Loaded] = {}
        self.events: list[str] = []
        self.default_device = "cuda" if torch.cuda.is_available() else "cpu"

    def names(self) -> list[str]:
        return list(self.specs)

    def get(self, name: str) -> Loaded:
        if name in self.loaded:
            return self.loaded[name]
        if name not in self.specs:
            raise KeyError(f"'{name}' không có trong {CONFIG.name}")
        spec = self.specs[name]
        device = spec.get("device", self.default_device)
        dtype = DTYPES[spec.get("dtype", "fp32")] if device == "cuda" else torch.float32
        t = time.time()
        try:
            model, proc = _load(spec["kind"], spec["checkpoint"], device, dtype)
            model = model.to(device).eval()
        except torch.cuda.OutOfMemoryError:
            self.events.append(f"{name}: hết VRAM, chuyển CPU")
            torch.cuda.empty_cache()
            device, dtype = "cpu", torch.float32
            model, proc = _load(spec["kind"], spec["checkpoint"], device, dtype)
            model = model.to(device).eval()
        self.loaded[name] = Loaded(name, model, proc, device, dtype, (time.time() - t) * 1000)
        return self.loaded[name]

    def unload(self, name: str | None = None) -> None:
        for n in ([name] if name else list(self.loaded)):
            self.loaded.pop(n, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def vram_peak_mb() -> float:
        return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0


REGISTRY = ModelRegistry()
