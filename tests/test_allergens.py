from src.pipeline.allergens import asked_allergen, find_sources


def test_asked_allergen():
    assert asked_allergen("Corn Flakes (Kellogg's) is gluten-free, right?") == "gluten"
    assert asked_allergen("Milo không chứa sữa phải không?") == "milk"
    assert asked_allergen("Cinema Pop Corn có chứa giáp xác (tôm, cua) không?") == "crustaceans"
    assert asked_allergen("Almond Milk có chứa các loại hạt không?") == "nuts"
    assert asked_allergen("Nước mắm có chứa cá không?") == "fish"
    assert asked_allergen("Cà phê sữa có bao nhiêu đường?") == "milk"
    assert asked_allergen("Mì cà chua có bao nhiêu calo?") is None


def test_find_sources():
    assert "wholewheat" in find_sources("gluten", "Wholewheat flour (85%), sugar")
    assert find_sources("gluten", "Bột mì, đường, shortening")
    assert find_sources("milk", "sugar, WHEY powder, cocoa")
    assert find_sources("milk", "Đường, bột cacao") == []
