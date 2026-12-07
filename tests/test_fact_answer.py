from src.pipeline.rag import Pipeline


def _p(st):
    p = Pipeline.__new__(Pipeline)  # không nạp metadata/mô hình: chỉ thử phần dựng câu
    p._fstruct = {"X": st}
    return p


def test_premise_contains():
    p = _p({"kind": "allergen", "al": "gluten", "name": "Noodles", "cite": "IMG-0001", "words": ["wheat"],
            "contains": True})
    out, cite = p.fact_answer("Noodles không chứa gluten phải không?", "vi", "Có, không chứa gluten.", "X")
    assert out.startswith("Không. Noodles có chứa gluten") and cite == "IMG-0001"
    out, _ = p.fact_answer("Noodles is gluten-free, right?", "en", "Yes, it is gluten-free.", "X")
    assert out.startswith("No. Noodles contains gluten")
    out, _ = p.fact_answer("Does Noodles contain gluten?", "en", "Yes.", "X")
    assert out.startswith("Yes. Noodles contains gluten")


def test_warning_kept_when_copied():
    p = _p({"kind": "warning", "text": "Contains wheat, eggs, soybeans", "name": "Cookies", "cite": "IMG-0002"})
    assert p.fact_answer("What allergen warning?", "en", 'It says "Contains wheat, eggs, soybeans".', "X") is None
    out, _ = p.fact_answer("What allergen warning?", "en", "Thanks for reading the label.", "X")
    assert '"Contains wheat, eggs, soybeans"' in out


def test_fact_num_nutrient():
    st = {"kind": "nutrient", "key": "sugars", "num": 5.4, "text": "5.4 g per 100 g/ml", "name": "C2", "cite": "IMG-0009"}
    p = _p(st)
    assert p.fact_answer("C2 có bao nhiêu đường?", "vi", "C2 có 5,4 g đường [IMG-0009].", "X", allow_num=True) is None
    out, cite = p.fact_answer("C2 có bao nhiêu đường?", "vi", "C2 có 5.49 g đường.", "X", allow_num=True)
    assert out.startswith("Theo nhãn, C2 có đường: 5.4 g") and cite == "IMG-0009"
    assert p.fact_answer("C2 có bao nhiêu đường?", "vi", "C2 có 5.49 g đường.", "X", allow_num=False) is None


def test_pack_answer():
    p = _p({"kind": "pack", "lab": "can", "cite": "IMG-0003", "name": "Sting"})
    assert p.fact_answer("Sting được đóng gói dạng gì?", "vi", "Sting được đóng gói trong lon.", "X") is None
    out, _ = p.fact_answer("Sting được đóng gói dạng gì?", "vi", "Sting đựng trong chai hoặc lon.", "X")
    assert out == "Sting được đóng gói dạng lon [IMG-0003]."


def test_pack_label():
    from src.offline.vlm_extract import pack_label
    assert pack_label("Lon.") == "can" and pack_label("gói") == "bag" and pack_label("không rõ") is None
