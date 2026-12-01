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
