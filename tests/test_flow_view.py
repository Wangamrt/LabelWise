import math

import numpy as np

from app.flow_view import EXAMPLE_SPECS, IDX, STEPS, _clean, analyse, render, verdict


def test_clean_makes_json_safe():
    out = _clean({"a": np.float32(1.5), "b": [np.int64(2), float("nan")], "c": (1, "x")})
    assert out == {"a": 1.5, "b": [2, None], "c": [1, "x"]}
    assert not any(isinstance(v, float) and math.isnan(v) for v in out["b"] if v is not None)


def test_example_context_refers_to_earlier_example():
    ids = []
    for code, _label, q, ctx in EXAMPLE_SPECS:
        assert q and (ctx is None or ctx in ids)
        ids.append(code)


def test_catalog_ids_unique():
    assert len(IDX) == len(STEPS)


def test_guard_refusal_stops_at_route():
    d = {"question": "Hộp sữa này giá bao nhiêu?", "abstained": True, "intent": "price_buy", "guard": True,
         "reason": "[price_buy] không có giá", "secs": 0.01,
         "trace": [{"step": "guard", "ms": 1, "intent": "price_buy"}]}
    tmap, stop = analyse(d)
    assert verdict(d) == "refuse" and stop == "route" and "total" in tmap
    h = render(d)
    assert "Dừng ở bước 1" in h and "không tới bước này" in h


def test_render_escapes_question():
    d = {"question": "<script>x</script>", "answer": "ok [IMG-0001]", "abstained": False, "intent": "label",
         "guard": True, "secs": 0.1, "trace": [], "citations": ["IMG-0001"]}
    h = render(d)
    assert "<script>" not in h and '<span class="lw-cite">IMG-0001</span>' in h


def test_render_empty():
    assert "Hỏi một câu" in render(None)


def test_multi_question_sums_repeated_steps():
    tr = [{"step": "guard", "ms": 0, "intent": "multi", "subqs": ["a?", "b?"]}]
    for i in (1, 2):
        tr += [{"step": "llm", "ms": 800, "sub": i}, {"step": "total", "ms": 1000, "sub": i}]
    d = {"question": "a và b?", "answer": "1) x\n2) y", "abstained": False, "intent": "multi", "guard": True,
         "secs": 2.05, "trace": tr}
    tmap, stop = analyse(d)
    assert stop is None and tmap["llm"]["ms"] == 1600 and tmap["llm"]["runs"] == 2 and tmap["total"]["ms"] == 2050
    assert "câu nhiều ý" in render(d)


def test_unneeded_optional_steps_listed():
    d = {"question": "q", "answer": "a", "abstained": False, "intent": "label", "guard": True, "secs": 1,
         "trace": [{"step": "llm", "ms": 5}, {"step": "postcheck", "ms": 1}]}
    assert "22. Câu dựng từ dữ kiện nhãn" in render(d).split("câu này không cần")[-1]
