"""Tiện ích mạng dùng chung cho các script tải dữ liệu.

- Ép IPv4: mạng hiện tại treo ~43s mỗi kết nối khi thử IPv6 trước.
- User-Agent riêng: Mendeley trả 403 cho UA mặc định của urllib; OFF yêu cầu UA mô tả ứng dụng.
"""
from __future__ import annotations

import hashlib
import socket
import time
import urllib.request
from pathlib import Path

USER_AGENT = "LabelWise/0.1 (student research project; dataset downloader)"

_getaddrinfo = socket.getaddrinfo


def _ipv4_only(*args, **kwargs):
    return [x for x in _getaddrinfo(*args, **kwargs) if x[0] == socket.AF_INET]


socket.getaddrinfo = _ipv4_only
_opener = urllib.request.build_opener()
_opener.addheaders = [("User-Agent", USER_AGENT)]
urllib.request.install_opener(_opener)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, retries: int = 4, timeout: int = 60) -> None:
    """Tải url về dest (qua file .part, chỉ đổi tên khi tải xong). Ném lỗi sau `retries` lần."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            tmp.replace(dest)
            return
        except Exception:
            if i == retries - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(2 ** i)
