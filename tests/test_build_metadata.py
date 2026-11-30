import math

import pandas as pd

from src.data.build_metadata import assign_ids, parse_basis, per100


def test_parse_basis():
    assert parse_basis("100 ml") == (100.0, "ml")
    assert parse_basis("30g") == (30.0, "g")
    assert parse_basis("1 gói") is None
    assert parse_basis(None) is None


def test_per100():
    assert per100(12, "30g") == 40.0
    assert per100(4.4, "100ml") == 4.4
    assert math.isnan(per100(5, "1 gói"))
    assert math.isnan(per100(float("nan"), "100g"))


def test_assign_ids_keeps_old_and_appends_new():
    reg = pd.DataFrame({"img_id": ["IMG-0001", "IMG-0002"], "source": ["self", "self"],
                        "file": ["a.jpg", "gone.jpg"]})
    df = pd.DataFrame({"source": ["self", "self"], "file": ["b.jpg", "a.jpg"]})
    ids, new_reg = assign_ids(df, reg)
    assert ids.tolist() == ["IMG-0003", "IMG-0001"]  # id của ảnh đã bỏ (gone) không bị dùng lại
    assert len(new_reg) == 3


def test_assign_ids_empty_registry():
    df = pd.DataFrame({"source": ["x", "x"], "file": ["1", "2"]})
    ids, _ = assign_ids(df, pd.DataFrame(columns=["img_id", "source", "file"]))
    assert ids.tolist() == ["IMG-0001", "IMG-0002"]
