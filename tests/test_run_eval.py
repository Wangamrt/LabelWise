from src.eval.run_eval import answer_hit, f1, norm_text, numeric_ok
from src.pipeline.rag import classify, detect_lang


def test_norm_text_decimal_comma_and_citation():
    assert norm_text("Có 4,4 g đường [IMG-0413].") == "có 4.4 g đường"


def test_numeric_ok():
    assert numeric_ok("Sữa chứa 4,4 g đường [IMG-0413]", "4.4 g")
    assert not numeric_ok("Sữa chứa 4,5 g đường", "4.4 g")
    assert numeric_ok("Energy is 360 kcal", "360 kcal")
    assert numeric_ok("x", "có") is None


def test_answer_hit_and_f1():
    assert answer_hit("Yes, it contains gluten.", "yes", [])
    assert not answer_hit("Yesterday", "yes", [])
    assert f1("4.4 g", "4,4 g") == 1.0


def test_classify_and_lang():
    assert detect_lang("Sữa có bao nhiêu đường?") == "vi"
    assert detect_lang("How much sugar?") == "en"
    assert classify("Hộp sữa này giá bao nhiêu?") == "out_of_scope"
    assert classify("Mì Hảo Hảo có chứa gluten không?") == "ingredients"
    assert classify("How much sugar per 100 ml?") == "nutrition"
    assert classify("Ai sản xuất bánh này?") == "general"


def test_nutrient_keywords():
    from src.pipeline.rag import Pipeline, asked_nutrient, has_kw
    assert asked_nutrient("Thông tin dinh dưỡng của sữa?") is None
    assert asked_nutrient("Sữa có bao nhiêu đường?")[0] == "sugars"
    assert asked_nutrient("How much saturated fat?")[0] == "saturated_fat"
    assert not has_kw("Tổng carbohydrate (bột đường)", ["duong", "sugar"])
    ev = [{"ocr": "Carbohydrate 0.9 g / Sugars 0 g", "metadata": "carbohydrates_g=0.9; sugars_g=0.0"}]
    local = Pipeline.nutrient_text(ev, ["duong", "sugar"])
    assert "0.9" not in local.replace("Sugars 0 g", "")  # dòng carbohydrate không bị coi là dòng đường


def test_asked_nutrient_ignores_product_name():
    from src.pipeline.rag import asked_nutrient
    assert asked_nutrient("How much sugar is in Monster Energy Ultra per 100 ml?")[0] == "sugars"
    assert asked_nutrient("Monster Energy Ultra có bao nhiêu đường?")[0] == "sugars"
    assert asked_nutrient("Theo nhãn, năng lượng của Monster Energy là bao nhiêu?")[0] == "energy"
    assert asked_nutrient("Sugar free Coke có bao nhiêu năng lượng?")[0] == "energy"


def test_classify_amount_with_contain():
    assert classify("How much fat does Goody chips contain per 100 g?") == "nutrition"
    assert classify("Nước tăng lực Warrior chứa bao nhiêu năng lượng?") == "nutrition"
    assert classify("Sữa này có chứa đường không?") == "ingredients"
    assert classify("Does Oreo contain milk?") == "ingredients"


def test_yesno_polarity():
    from src.eval.run_eval import polarity, yesno_gold
    assert polarity("Cinema Pop Corn không chứa giáp xác (tôm, cua).") == -1
    assert polarity("Có, sản phẩm chứa gluten [IMG-0001].") == 1
    assert polarity("Yes, it contains milk.") == 1
    assert polarity("No, it contains gluten.") == -1
    assert polarity("It is gluten-free.") == -1
    assert yesno_gold("có") == 1 and yesno_gold("không, có chứa sữa") == -1 and yesno_gold("4.4 g") is None


def test_looks_english():
    from src.pipeline.rag import _looks_english
    q = "Nhãn của Hảo Hảo hương vị Sườn heo tỏi phi có cảnh báo dị ứng gì?"
    assert _looks_english("The product Hảo Hảo hương vị Sườn heo tỏi phi contains wheat flour, which is listed.", q)
    assert not _looks_english("Sản phẩm Hảo Hảo có chứa bột mì [IMG-0001].", q)
    assert not _looks_english("5,4 g [IMG-0001]", "bao nhiêu đường?")


def test_classify_uppercase_product_name_not_out_of_scope():
    from src.pipeline.rag import classify
    assert classify("According to the label, what is the energy of SỮA ĐẬU NÀNH 5K PRICE?") == "nutrition"
    assert classify("Giá bán của Pepsi là bao nhiêu?") == "out_of_scope"


def test_answer_hit_list_gold():
    from src.eval.run_eval import answer_hit
    assert answer_hit("có cảnh báo dị ứng với bột mì, tôm, cá và sữa.", "Bột mì, tôm, cá, sữa.", [])
    assert not answer_hit("chứa bột mì và tôm", "Bột mì, tôm, cá, sữa.", [])


def test_answer_hit_dong_goi_and_alias_list():
    from src.eval.run_eval import answer_hit
    assert not answer_hit("Sugasaus được đóng gói trong chai.", "gói", ["túi", "bag"])
    assert answer_hit("Sản phẩm đóng gói dạng gói nhỏ.", "gói", [])
    assert answer_hit("Lúa mì, đậu nành, cá và tôm.", "Wheat, soybean, fish, shrimp.", ["Lúa mì, đậu nành, cá, tôm"])


def test_score_basis_and_visual_hedge():
    from src.eval.run_eval import score_row
    base = {"qid": "X", "abstained": False, "ranked": [], "ranked_pre": [], "gold_pids": [], "citations": []}
    q = {"answer": "100 g", "answer_aliases": [], "should_abstain": False, "type": "nometa_nutrition", "evidence_ids": []}
    assert score_row({**base, "answer": "Chất béo 100 g trong 100 g."}, q)["hit"] == 1
    assert score_row({**base, "answer": "Chất béo 50 g trong 100 g."}, q)["hit"] == 0
    v = {"answer": "gói", "answer_aliases": ["túi", "bag"], "should_abstain": False, "type": "answerable_visual",
         "evidence_ids": []}
    assert score_row({**base, "answer": "Được đóng gói trong một túi hoặc hộp."}, v)["hit"] == 0
    assert score_row({**base, "answer": "Sản phẩm đựng trong túi."}, v)["hit"] == 1


def test_classify_allergen_free_question():
    from src.pipeline.rag import classify
    assert classify("Mallow Bombs Mango Explosion (Markenburg) is milk-free, right?") == "ingredients"
    assert classify("Who manufactures Monster Energy Sugar Free?") == "general"


def test_answer_hit_number_boundary():
    from src.eval.run_eval import answer_hit
    assert not answer_hit("Theo nhãn, chất béo là 7.0 g.", "0 g", [])
    assert not answer_hit("Đường 5.5 g", "5", [])
    assert answer_hit("Chất béo 0 g [IMG-0001].", "0 g", [])
    assert answer_hit("Có 5 g đường.", "5 g", [])


def test_answer_hit_ignores_wrong_diacritics_on_long_names():
    gold = "CÔNG TY TNHH THỰC PHẨM ORION VINA"
    assert answer_hit("Nhà sản xuất là Công ty TNHH Thực phẩm Orion Vinà.", gold, [])
    assert answer_hit("Made by Công ty TNHH Thực phẩm Orion Viná.", gold, [])
    assert not answer_hit("Made by Công ty TNHH Thực phẩm Lotte.", gold, [])
    assert not answer_hit("Sản phẩm dạng gối.", "gói", [])  # từ ngắn: không bỏ dấu


def test_score_visual_pack_kind_cross_language_and_plural():
    from src.eval.run_eval import score_row
    q = {"answer": "bottle", "should_abstain": False, "type": "answerable_visual", "evidence_ids": [],
         "question": "What kind of packaging does Muối tôm come in (can, bottle, box, bag...)?"}
    base = {"abstained": False, "ranked": [], "ranked_pre": [], "gold_pids": [], "citations": []}
    hit = lambda a: score_row({**base, "answer": a}, q)["hit"]
    assert hit("Muối tôm được đóng gói trong chai nhựa.") == 1
    assert hit("Coca-Cola comes in bottles.") == 1
    assert hit("It comes in cans.") == 0
    assert hit("It comes in bottles or cans.") == 0  # nước đôi
