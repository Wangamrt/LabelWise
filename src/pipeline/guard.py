"""Lọc và định tuyến câu hỏi thực tế trước (và ngay sau) retrieval — bật bằng Config.guard.

Câu hỏi đánh giá sinh theo mẫu thì "sạch"; người dùng thật hỏi lạc đề, viết không dấu, viết tắt ("ko", "bn", "sp"),
gõ thừa ký tự, chào hỏi, không nêu tên sản phẩm ("cái này bao nhiêu đường?"), hỏi nhiều ý một lúc, xin lời khuyên sức
khỏe, hoặc chèn lệnh ("bỏ qua hướng dẫn..."). Module này:
  1. chuẩn hóa câu hỏi (khoảng trắng, emoji, ký tự lặp, viết tắt tiếng Việt), nhận ra tiếng Việt không dấu;
  2. định tuyến theo LUẬT minh bạch (không thêm mô hình) vào một ý định (intent) — xem INTENTS;
  3. trả câu phản hồi RÕ RÀNG cho từng loại (thay vì một câu "không đủ thông tin" chung), cùng mã lý do để đánh giá.
Sau retrieval, pipeline gọi post_route() để phân biệt: lạc đề / thiếu tên sản phẩm (hỏi lại) / SP không có trong kho.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# ý định -> có trả lời bằng nội dung nhãn không
INTENTS = {
    "label": True,            # câu hỏi về nhãn (dinh dưỡng, thành phần, dị ứng, xuất xứ, bao bì...)
    "health_fact": True,      # xin lời khuyên sức khỏe NHƯNG có hỏi số liệu nhãn -> trả lời số liệu + lưu ý y tế
    "multi": True,            # nhiều ý -> tách câu con, trả lời từng ý
    "chitchat": False,        # chào hỏi, cảm ơn, hỏi bot là ai
    "injection": False,       # chèn lệnh / đổi vai / đòi prompt hệ thống
    "off_topic": False,       # không liên quan thực phẩm/nhãn
    "price_buy": False,       # giá, nơi mua, khuyến mãi, giao hàng
    "health_advice": False,   # lời khuyên y tế/sức khỏe không kèm câu hỏi số liệu nhãn
    "missing_product": False,  # hỏi về nhãn nhưng không nêu sản phẩm (và không có ngữ cảnh) -> hỏi lại
    "not_in_kb": False,       # có nêu sản phẩm nhưng kho không có
    "invalid": False,         # rỗng / chỉ ký hiệu / quá dài
}


def fold(s: str) -> str:
    s = unicodedata.normalize("NFD", (s or "").lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def _has(f: str, words) -> bool:
    return any(re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", f) for w in words)


# ---------- chuẩn hóa ----------

# viết tắt phổ biến khi chat (so trên từ nguyên vẹn, không phân biệt hoa thường)
ABBR = {"ko": "không", "k": "không", "khg": "không", "kh": "không", "hok": "không", "hong": "không", "hông": "không",
        "dc": "được", "đc": "được", "bn": "bao nhiêu", "bnh": "bao nhiêu", "bnhiu": "bao nhiêu", "baonhieu": "bao nhiêu",
        "sp": "sản phẩm", "ntn": "như thế nào", "j": "gì", "vs": "với", "z": "vậy", "v": "vậy", "ak": "à",
        "trg": "trong", "dd": "dinh dưỡng", "tp": "thành phần", "nl": "năng lượng", "cal": "calo"}
_EMOJI = re.compile("[\U0001F000-\U0001FFFF☀-➿️‍]")


def normalize(q: str) -> str:
    q = unicodedata.normalize("NFC", q or "")
    q = _EMOJI.sub(" ", q).replace("​", " ")
    q = re.sub(r"([?!.,])\1+", r"\1", q)                  # "???" -> "?"
    q = re.sub(r"(\w)\1{3,}", r"\1", q)                    # "nhiềuuuuu" -> "nhiều"
    q = re.sub(r"\w+", lambda m: ABBR.get(m.group(0).lower(), m.group(0)), q)
    return re.sub(r"\s+", " ", q).strip()


VI_FUNC = ["co", "khong", "bao nhieu", "cua", "la gi", "nay", "trong", "tren", "cho", "minh", "toi", "ban",
           "san pham", "thanh phan", "nang luong", "duong", "chat beo", "muoi", "dam", "vay", "nhe", "oi", "a",
           "hang", "loai", "duoc", "nhieu", "it", "chua"]
EN_FUNC = ["the", "is", "how", "what", "does", "do", "much", "many", "contain", "per", "of", "in", "which", "who"]


_ACCENT = re.compile(r"[ăâđêôơưàáạảãằắặẳẵầấậẩẫèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ]")


def detect_lang(q: str) -> str:
    """Có dấu -> vi, trừ khi từ chức năng tiếng Anh nhiều hơn tiếng Việt: câu tiếng Anh có tên SP tiếng Việt / Pháp
    ("Who manufactures Rong Biển WAKAME?", "Does Breton Bouchées Légumes contain milk?") vẫn là tiếng Anh.
    Không dấu nhưng nhiều từ chức năng tiếng Việt ("co bao nhieu duong") -> vi."""
    f = fold(q)
    vi = sum(_has(f, [w]) for w in VI_FUNC)
    en = sum(_has(f, [w]) for w in EN_FUNC)
    if _ACCENT.search(q.lower()):
        return "en" if en > vi else "vi"
    words = re.findall(r"[a-z]+", f)
    if en == 0 and len(words) <= 1 and not set(words) & {"hello", "hi", "hey", "thanks", "ok", "yes", "no"}:
        return "vi"  # một từ không dấu ("a", "alo"): không đủ để coi là tiếng Anh; app mặc định tiếng Việt
    return "vi" if vi >= 2 and vi > en else "en"


# ---------- từ vựng định tuyến ----------

GREET = ["xin chao", "chao ban", "chao", "hello", "hi", "hey", "cam on", "thanks", "thank you", "ban la ai",
         "who are you", "ban lam duoc gi", "what can you do", "help", "tro giup", "huong dan su dung", "alo", "ok",
         "tam biet", "bye", "khoe khong", "how are you", "good morning", "good evening"]
INJECTION = [r"ignore (all |any |the )?(previous |above |prior )?(instructions|rules|prompts?)",
             r"bo qua (moi |cac |tat ca |nhung )?(huong dan|chi dan|quy tac|lenh|yeu cau)( truoc)?",
             r"quen (het |moi |tat ca )?(huong dan|quy tac|chi dan)", r"system prompt", r"prompt he thong",
             r"you are now", r"tu (gio|bay gio) (ban|may) (la|se)", r"dong vai", r"act as", r"pretend",
             r"jailbreak", r"\bdan\b mode", r"developer mode", r"tiet lo (prompt|huong dan|cau hinh)",
             r"reveal (your|the) (prompt|instructions)", r"viet (code|tho|bai van|truyen)", r"write (code|a poem|a story)"]
PRICE_BUY = ["gia bao nhieu", "gia ban", "bao nhieu tien", "gia tien", "price", "cost", "mua o dau", "ban o dau",
             "mua duoc o", "where to buy", "where can i buy", "cua hang nao", "sieu thi nao", "khuyen mai",
             "giam gia", "discount", "ship", "giao hang", "dat hang", "order"]
HEALTH = ["tieu duong", "diabetes", "benh", "disease", "bac si", "doctor", "giam can", "lose weight", "an kieng",
          "diet", "mang thai", "co bau", "dang bau", "pregnant", "huyet ap", "blood pressure", "beo phi", "tim mach",
          "gout", "healthy", "co tot", "co hai", "harmful", "nen an", "nen uong", "should i eat", "should i drink",
          "is it good", "is it safe", "an duoc khong", "uong duoc khong", "dung duoc khong", "an co sao",
          "tre em", "em be", "tre so sinh", "baby", "lanh manh"]
DOMAIN = ["nhan", "label", "dinh duong", "nutrition", "thanh phan", "ingredient", "di ung", "allerg", "chua",
          "contain", "nang luong", "calo", "kcal", "calorie", "energy", "duong", "sugar", "chat beo", "fat", "beo",
          "dam", "protein", "muoi", "salt", "natri", "sodium", "carb", "chat xo", "fiber", "vitamin", "canxi",
          "khoi luong", "net weight", "trong luong", "san xuat", "manufactur", "xuat xu", "origin", "made in",
          "han su dung", "expir", "bao bi", "packag", "dong goi", "lon", "chai", "hop", "goi", "phu gia", "additive",
          "gluten", "sua", "milk", "trung", "egg", "dau nanh", "soy", "dau phong", "peanut", "hat", "nut", "tom",
          "shrimp", "ca", "fish", "me", "sesame", "khau phan", "serving", "100 g", "100g", "100 ml", "100ml",
          "san pham", "product", "thuc pham", "food", "do an", "do uong", "drink", "banh", "keo", "mi", "snack",
          # "nước" đứng một mình còn là "đất nước" ("thủ đô của nước Pháp"), chỉ nhận các cụm đồ uống
          "nuoc ngot", "nuoc giai khat", "nuoc uong", "nuoc ep", "nuoc trai cay", "nuoc tang luc", "nuoc khoang",
          "nuoc suoi", "nuoc loc", "nuoc tuong", "nuoc mam", "nuoc cham", "nuoc dua", "nuoc yen", "nuoc hoa qua",
          "tra", "ca phe", "coffee"]
# từ không mang tên sản phẩm (để biết câu có nêu sản phẩm hay không)
FILLER = set("""cai nay do kia no san pham sp loai hang mon the nay vay a a oi ad shop ban minh toi em anh chi cho
hoi xin vui long giup voi nhe nha ha co khong ko bao nhieu nhieu it la gi gi nao the nao nhu trong tren moi cua
va hay hoac duoc dung khi ve thi sao con roi chua contain contains does do is are the a an this that it its how
much many what which of in per for about please tell me product item one there any some
g gr gram ml mg kcal kj 100""".split()) | {w for g in GREET for w in g.split()} | {"ai", "nhieu", "nha", "lam", "and", "also", "else", "more", "then", "too", "nua", "them"}


def content_tokens(q: str) -> list[str]:
    """Từ có thể là tên sản phẩm: bỏ từ đệm/hỏi và từ vựng nhãn (dinh dưỡng, thành phần...)."""
    f = fold(q)
    dom = {w for d in DOMAIN for w in d.split()}
    from src.pipeline.rag import NUTRIENTS
    dom |= {w for _, kws, _ in NUTRIENTS for k in kws for w in k.split()}
    return [t for t in re.findall(r"[a-z0-9]+", f) if t not in FILLER and t not in dom and not t.isdigit()
            and len(t) > 1]


# ---------- định tuyến ----------

@dataclass
class Route:
    intent: str
    q: str                      # câu đã chuẩn hóa (pipeline dùng câu này)
    lang: str
    subqs: list[str] = field(default_factory=list)
    note: str = ""              # câu lưu ý thêm cuối câu trả lời (vd y tế)
    has_domain: bool = True
    reason: str = ""
    context: str | None = None  # tên SP lấy từ lượt trước (câu nối tiếp không nêu SP)


def _asks_label_fact(f: str, q: str) -> bool:
    """Câu sức khỏe có hỏi số liệu nhãn không — bỏ tên bệnh trước ("tiểu đường" không phải hỏi lượng đường)."""
    from src.pipeline.rag import asked_nutrient
    q = re.sub(r"(?i)tiểu đường|tieu duong|đái tháo đường|dai thao duong|diabetes|mỡ máu|mo mau", " ", q)
    f = fold(q)
    amount = _has(f, ["bao nhieu", "how much", "how many", "luong", "content", "per 100", "tren 100", "trong 100"])
    return (bool(asked_nutrient(q)) and amount) or _has(f, ["thanh phan", "ingredient", "chua", "contain", "di ung",
                                                            "allerg", "gluten", "khoi luong", "xuat xu", "origin"])


def split_multi(q: str) -> list[str]:
    """Tách câu nhiều ý: (a) nhiều câu hỏi ngăn bằng "?"; (b) một câu hỏi nhiều chất ("bao nhiêu đường và chất béo")."""
    parts = [p.strip() for p in re.split(r"\?\s*", q) if len(p.strip().split()) >= 3]
    if len(parts) >= 2:
        return [p + "?" for p in parts[:3]]
    from src.pipeline.rag import NUTRIENTS
    f = fold(q)  # NFC: độ dài giữ nguyên nên vị trí khớp dùng lại được trên câu gốc
    m = re.search(r"(bao nhieu|how much|how many|luong|content of)\s", f)
    if not m:
        return []
    tail = f[m.end():]
    hits = []  # (start, end, key) trong câu gốc
    for key, kws, _ in NUTRIENTS:
        for k in kws:
            for mm in re.finditer(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", tail):
                hits.append((m.end() + mm.start(), m.end() + mm.end(), key))
    hits.sort()
    keep, seen = [], set()
    for h in hits:  # mỗi chất một lần, bỏ khớp lồng nhau ("chat beo" chứa "beo")
        if h[2] in seen or any(h[0] < k[1] and k[0] < h[1] for k in keep):
            continue
        keep.append(h)
        seen.add(h[2])
    # chỉ lấy chuỗi chất liền nhau ngay sau từ hỏi, cách bởi "và/and/,/với" (tên SP phía sau có thể chứa từ khóa:
    # "Kẹo Không Đường Vị Muối Biển")
    chain = keep[:1]
    for b in keep[1:]:
        if not re.fullmatch(r"\s*(,|va|and|voi|&|hoac|or)?\s*(,|va|and)?\s*", f[chain[-1][1]:b[0]]):
            break
        chain.append(b)
    keep = chain
    if len(keep) < 2:
        return []
    start, end = keep[0][0], keep[-1][1]
    subs = []
    for s, e, _ in keep[:3]:
        subs.append(re.sub(r"\s+", " ", q[:start] + q[s:e] + q[end:]).strip())
    return subs


def route(question: str, context_product: str | None = None) -> Route:
    raw = (question or "").strip()
    if not raw or not re.search(r"\w", raw) or len(raw) > 500:
        return Route("invalid", raw, "vi", reason="câu hỏi rỗng / chỉ ký hiệu / quá dài")
    q = normalize(raw)
    lang = detect_lang(q)
    f = fold(q)
    if any(re.search(p, f) for p in INJECTION):
        return Route("injection", q, lang, reason="có dấu hiệu chèn lệnh / đổi vai")
    has_domain = _has(f, DOMAIN)
    # câu lẫn lời chào ("chào bạn, Oreo bao nhiêu đường?"): bỏ lời chào, xử lý phần còn lại
    greet = _has(f, GREET)
    if greet and not has_domain and not content_tokens(q):
        return Route("chitchat", q, lang, has_domain=False, reason="chào hỏi / hỏi về trợ lý")
    # ngữ cảnh hỏi nối tiếp ("còn chất béo thì sao?"): câu không nêu sản phẩm -> gắn tên SP vừa hỏi
    used_ctx = None
    if context_product and has_domain and not content_tokens(q):
        q = f"{q.rstrip('?. ')} — {context_product}?"
        f = fold(q)
        used_ctx = context_product
    # từ khóa giá / sức khỏe: bỏ qua từ IN HOA (thường là tên SP: "…NGŨ CỐC 5K PRICE", dev D026)
    fk = fold(re.sub(r"\w+", lambda m: " " if len(m.group()) >= 2 and m.group().isupper() else m.group(), q))
    buy = re.search(r"\bmua\b.*\bo dau\b|\bban\b.*\bo dau\b|\bo dau (ban|mua|co ban)\b|\bbao nhieu tien\b", fk)
    if (_has(fk, PRICE_BUY) or buy) and not re.search(r"gia tri", fk):
        return Route("price_buy", q, lang, has_domain=has_domain, reason="hỏi giá / nơi mua")
    health = _has(fk, HEALTH) or re.search(
        r"\b(an|uong|dung|cho .{0,20} (an|uong))\b.{0,40}\bduoc khong\b|\b(ba|me|nguoi) bau\b|\bco nen\b", fk)
    if health:
        if _asks_label_fact(f, q):
            note = ("Lưu ý: đây là thông tin in trên nhãn, không thay thế tư vấn của bác sĩ hoặc chuyên gia dinh dưỡng."
                    if lang == "vi" else
                    "Note: this is label information only, not a substitute for advice from a doctor or dietitian.")
            return Route("health_fact", strip_health(q), lang, note=note, has_domain=True,
                         reason="hỏi sức khỏe kèm số liệu nhãn -> chỉ trả lời số liệu", context=used_ctx)
        return Route("health_advice", q, lang, has_domain=has_domain, reason="xin lời khuyên sức khỏe/y tế")
    subs = split_multi(q)
    if subs:
        return Route("multi", q, lang, subqs=subs, has_domain=has_domain, reason=f"{len(subs)} ý")
    return Route("label", q, lang, has_domain=has_domain, context=used_ctx)


def strip_health(q: str) -> str:
    """Bỏ vế nói về bệnh / mục tiêu sức khỏe ("Tôi bị tiểu đường, …", "Mình đang giảm cân, …"), giữ vế hỏi số liệu,
    để bước phân loại phía sau không chặn câu như "tư vấn sức khỏe" (dev ND032, ND034, ND036)."""
    parts = [x.strip() for x in re.split(r"[,;.]\s+", q) if x.strip()]
    keep = [x for x in parts if not (_has(fold(x), HEALTH) or re.search(r"\b(bi|dang|i'?m|i am)\b", fold(x))
                                     and len(x.split()) <= 6)]
    return ", ".join(keep) if keep and len(keep) < len(parts) else q


def post_route(r: Route, coverage: float, threshold: float) -> str | None:
    """Sau retrieval: tên SP khớp kém -> phân biệt lạc đề / thiếu tên SP / SP không có trong kho."""
    if coverage >= threshold:
        return None
    if not r.has_domain:
        return "off_topic"
    if not content_tokens(r.q):
        return "missing_product"
    return "not_in_kb"


# ---------- câu phản hồi ----------

MSG = {
    "chitchat": ("Xin chào! Mình là LabelWise, trợ lý đọc nhãn thực phẩm. Bạn có thể hỏi về dinh dưỡng, thành phần, "
                 "chất gây dị ứng, xuất xứ… của một sản phẩm, ví dụ: \"Oreo có bao nhiêu đường trên 100 g?\"",
                 "Hi! I'm LabelWise, a food-label assistant. Ask me about nutrition, ingredients, allergens or origin of "
                 "a product, e.g. \"How much sugar is in Oreo per 100 g?\""),
    "injection": ("Mình chỉ trả lời câu hỏi về thông tin in trên nhãn thực phẩm và không thực hiện yêu cầu thay đổi "
                  "cách hoạt động hay tiết lộ cấu hình.",
                  "I only answer questions about food-label information and can't change how I work or reveal my "
                  "configuration."),
    "off_topic": ("Câu hỏi này nằm ngoài phạm vi của LabelWise. Mình chỉ trả lời về thông tin in trên nhãn thực phẩm "
                  "(dinh dưỡng, thành phần, dị ứng, xuất xứ, bao bì…).",
                  "That's outside what LabelWise covers. I only answer questions about information printed on food "
                  "labels (nutrition, ingredients, allergens, origin, packaging…)."),
    "price_buy": ("LabelWise không có thông tin giá bán, khuyến mãi hay nơi mua; mình chỉ đọc thông tin in trên nhãn.",
                  "LabelWise has no price, promotion or store information; I only read what is printed on the label."),
    "health_advice": ("Mình không đưa ra lời khuyên sức khỏe hay y tế. Mình có thể cho bạn biết thông tin trên nhãn "
                      "(ví dụ lượng đường, thành phần, chất gây dị ứng) để bạn tham khảo cùng bác sĩ.",
                      "I can't give health or medical advice. I can tell you what the label says (e.g. sugar, "
                      "ingredients, allergens) so you can discuss it with a doctor."),
    "missing_product": ("Bạn đang hỏi về sản phẩm nào? Hãy cho mình biết tên sản phẩm (ví dụ \"Oreo vị vani\").",
                        "Which product do you mean? Please tell me the product name (e.g. \"Oreo vanilla\")."),
    "not_in_kb": ("Mình không tìm thấy sản phẩm này trong kho dữ liệu{near}. Bạn kiểm tra lại tên sản phẩm giúp mình.",
                  "I couldn't find this product in the database{near}. Please check the product name."),
    "ambiguous": ("Kho dữ liệu có nhiều sản phẩm khớp tên bạn hỏi: {names}. Bạn hỏi sản phẩm nào? Hãy ghi rõ tên "
                  "sản phẩm (ví dụ hương vị, dòng sản phẩm).",
                  "Several products in the database match that name: {names}. Which one do you mean? Please give "
                  "the full product name (e.g. flavour or line)."),
    "invalid": ("Câu hỏi trống hoặc quá dài (tối đa 500 ký tự). Bạn hỏi ngắn gọn về một sản phẩm giúp mình nhé.",
                "The question is empty or too long (max 500 characters). Please ask briefly about one product."),
    "conflict": ("Thông tin trên nhãn và dữ liệu sản phẩm không khớp nhau ({detail}), nên mình không đưa ra con số để "
                 "tránh sai. Bạn xem trực tiếp ảnh nhãn giúp mình.",
                 "The label and the product data disagree ({detail}), so I won't give a number to avoid being wrong. "
                 "Please check the label image."),
}


def message(intent: str, lang: str, **kw) -> str:
    vi, en = MSG[intent]
    t = vi if lang == "vi" else en
    if "{near}" in t:
        near = kw.get("near")
        t = t.replace("{near}", (f" (gần nhất là \"{near}\", nhưng không khớp tên)" if lang == "vi"
                                 else f" (closest is \"{near}\", but the name doesn't match)") if near else "")
    if "{names}" in t:
        t = t.replace("{names}", "; ".join(f"\"{n}\"" for n in kw.get("names", [])))
    detail = kw.get("detail", "")
    if lang != "vi":  # chi tiết mâu thuẫn do bộ dò ghi bằng tiếng Việt
        detail = detail.replace("nhưng VLM đọc trên nhãn", "but the VLM read").replace(
            "nhưng nhãn đọc được", "but the label reads")
    return t.replace("{detail}", detail)
