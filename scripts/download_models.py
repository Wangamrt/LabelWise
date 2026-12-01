"""Tải mô hình vòng 2 về D:\LabelWise\models (không dùng cache ổ C)."""
from huggingface_hub import snapshot_download
for repo, sub in [("BAAI/bge-reranker-v2-m3", "bge-reranker-v2-m3"), ("Qwen/Qwen3-1.7B", "qwen3-1.7b")]:
    p = snapshot_download(repo, local_dir=f"models/{sub}",
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.jinja"])
    print("xong", repo, "->", p, flush=True)
