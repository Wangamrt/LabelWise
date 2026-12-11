"""Lựa chọn phụ cho bước sinh câu trả lời: gọi Gemini qua REST API (chỉ dùng trong app, không dùng trong đánh giá).

Mọi số liệu trong báo cáo đo trên Qwen2.5-1.5B chạy máy; Gemini chỉ là tùy chọn demo, cần mạng và khóa API.
Khóa: biến môi trường GEMINI_API_KEY (app đọc thêm từ file .env ở gốc repo, file này không đưa lên git).
Mô hình: GEMINI_MODEL (mặc định gemini-2.5-flash).
Lưu ý: câu hỏi và bằng chứng (văn bản nhãn) được gửi tới máy chủ Google.

Giới hạn lượt gọi (tôn trọng hạn mức của Google, không lách):
- tự giới hạn GEMINI_RPM request/phút (mặc định 8, dưới hạn mức gói miễn phí); request vượt mức thì chờ tối đa
  GEMINI_MAX_WAIT giây (mặc định 8), quá thì báo RateLimited để pipeline dùng Qwen thay;
- cache câu trả lời theo prompt (hỏi lại cùng câu không tốn request);
- HTTP 429/503: chờ theo thời gian Google yêu cầu (retryDelay / Retry-After) rồi thử lại, tối đa 2 lần, không chờ quá
  GEMINI_MAX_WAIT; hết hạn mức theo ngày hoặc vẫn 429 -> ngắt Gemini một thời gian (GEMINI_COOLDOWN giây, mặc định
  300) và báo RateLimited ngay, không gửi thêm request vô ích.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import OrderedDict, deque

import requests

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiError(RuntimeError):
    pass


class RateLimited(GeminiError):
    """Hết lượt (tự giới hạn hoặc Google trả 429): pipeline chuyển sang mô hình chạy máy."""


_lock = threading.Lock()
_sent: deque[float] = deque()          # thời điểm các request trong 60 s gần nhất
_cache: OrderedDict[str, str] = OrderedDict()
_CACHE_MAX = 256
_blocked_until = 0.0                   # ngắt tạm sau khi hết hạn mức


def model_name() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def _env_num(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def reset() -> None:
    """Xóa trạng thái giới hạn và cache (dùng trong test)."""
    global _blocked_until
    with _lock:
        _sent.clear()
        _cache.clear()
        _blocked_until = 0.0


def _acquire_slot(max_wait: float) -> None:
    """Chờ tới khi còn chỗ trong cửa sổ 60 s; quá max_wait -> RateLimited."""
    rpm = max(1, int(_env_num("GEMINI_RPM", 8)))
    deadline = time.monotonic() + max_wait
    while True:
        with _lock:
            now = time.monotonic()
            if now < _blocked_until:
                raise RateLimited(f"Gemini tạm ngừng do hết hạn mức (còn {int(_blocked_until - now)} s)")
            while _sent and now - _sent[0] >= 60:
                _sent.popleft()
            if len(_sent) < rpm:
                _sent.append(now)
                return
            wait = 60 - (now - _sent[0]) + 0.05
        if now + wait > deadline:
            raise RateLimited(f"vượt giới hạn tự đặt {rpm} request/phút")
        time.sleep(wait)


def _block(seconds: float) -> None:
    global _blocked_until
    with _lock:
        _blocked_until = max(_blocked_until, time.monotonic() + seconds)


def _retry_delay(r) -> float | None:
    """Thời gian chờ Google yêu cầu: header Retry-After hoặc RetryInfo.retryDelay ("12s") trong thân lỗi."""
    ra = r.headers.get("Retry-After") if getattr(r, "headers", None) else None
    if ra and ra.replace(".", "", 1).isdigit():
        return float(ra)
    try:
        for d in r.json().get("error", {}).get("details", []):
            m = re.fullmatch(r"([\d.]+)s", str(d.get("retryDelay", "")))
            if m:
                return float(m.group(1))
    except ValueError:
        pass
    return None


def _err_msg(r) -> str:
    try:
        return r.json().get("error", {}).get("message", "")[:200]
    except ValueError:
        return r.text[:200]


def generate(prompt: str, max_new_tokens: int = 160, timeout: float = 30.0) -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise GeminiError("chưa có GEMINI_API_KEY (đặt trong file .env ở gốc repo)")
    ck = f"{model_name()}|{max_new_tokens}|{prompt}"
    with _lock:
        if ck in _cache:
            _cache.move_to_end(ck)
            return _cache[ck]
    max_wait = _env_num("GEMINI_MAX_WAIT", 8)
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            # nhiệt độ 0 như Qwen (do_sample=False); thinking tắt để trả lời nhanh và không ăn hết token
            "generationConfig": {"temperature": 0, "maxOutputTokens": max_new_tokens,
                                 "thinkingConfig": {"thinkingBudget": 0}}}

    def post():
        _acquire_slot(max_wait)
        try:
            return requests.post(URL.format(model=model_name()), json=body, timeout=timeout,
                                 headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        except requests.RequestException as ex:
            raise GeminiError(f"không gọi được Gemini: {type(ex).__name__}") from None

    r = post()
    if r.status_code == 400 and "thinking" in r.text.lower():  # mô hình không cho tắt thinking -> để mặc định
        body["generationConfig"].pop("thinkingConfig")
        body["generationConfig"]["maxOutputTokens"] = max_new_tokens + 1024
        r = post()
    for _ in range(2):  # 429 / 503: chờ theo yêu cầu của Google rồi thử lại
        if r.status_code not in (429, 503):
            break
        msg = _err_msg(r)
        delay = _retry_delay(r)
        per_day = bool(re.search(r"per ?day|PerDay|daily", msg))
        if per_day or (delay or 0) > max_wait:
            _block(max(delay or 0, _env_num("GEMINI_COOLDOWN", 300)))
            raise RateLimited(f"Gemini hết hạn mức ({'theo ngày' if per_day else f'cần chờ {int(delay)} s'})")
        time.sleep(delay if delay is not None else 2.0)
        r = post()
    if r.status_code == 429:
        _block(_env_num("GEMINI_COOLDOWN", 300))
        raise RateLimited(f"Gemini trả 429: {_err_msg(r)}")
    if r.status_code != 200:
        raise GeminiError(f"Gemini trả lỗi HTTP {r.status_code}: {_err_msg(r)}")
    data = r.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError):
        reason = (data.get("promptFeedback") or {}).get("blockReason") or \
            (data.get("candidates") or [{}])[0].get("finishReason", "không rõ")
        raise GeminiError(f"Gemini không trả nội dung ({reason})") from None
    text = "".join(p.get("text", "") for p in parts).strip()
    with _lock:
        _cache[ck] = text
        while len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
    return text
