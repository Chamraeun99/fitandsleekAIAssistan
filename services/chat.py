"""Chat orchestration: language, FAQ/product fast-path, LLM replies."""
from __future__ import annotations

import os
import re
import threading

import torch

import config
from services.db import get_db_products, get_top_sellers
from services.rag import retrieve_rag_context
from services.store import (
    fill_store_answer,
    load_json_products,
    load_store_info,
    match_faq_answer,
    store_template_vars,
)
from services.text_analytics import clean_text
from services.utils import (
    has_khmer,
    is_bestseller_question,
    message_text,
    needs_product_data,
)

try:
    import spaces
except ImportError:
    spaces = None

ON_ZERO_GPU = (
    spaces is not None and bool(os.getenv("SPACES_ZERO_GPU")) and not config.FORCE_CPU
)

torch.set_num_threads(max(1, min(8, os.cpu_count() or 2)))
USE_CUDA = torch.cuda.is_available() and not config.FORCE_CPU

# Lazy-loaded — importing chat must stay fast so Gradio / instant paths are not blocked
tokenizer = None
model = None
_model_device = "cpu"
_model_lock = threading.Lock()
_model_loading = False


def ensure_model_loaded():
    """Load Qwen only when an LLM reply is actually needed."""
    global tokenizer, model, _model_device, _model_loading
    if model is not None and tokenizer is not None:
        return
    with _model_lock:
        if model is not None and tokenizer is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading Model: {config.MODEL_ID} ...")
        dtype = torch.float16 if USE_CUDA else torch.float32
        print(f"Device: {'cuda:' + torch.cuda.get_device_name(0) if USE_CUDA else 'cpu'}")
        tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_ID, token=config.HF_TOKEN
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_ID,
            token=config.HF_TOKEN,
            dtype=dtype,
            low_cpu_mem_usage=True,
            device_map="cuda" if USE_CUDA else None,
        )
        model.eval()
        _model_device = "cuda" if USE_CUDA else "cpu"

        if config.LORA_ADAPTER:
            adapter_path = config.LORA_ADAPTER
            if not os.path.isabs(adapter_path):
                adapter_path = str(config.BASE_DIR / adapter_path)
            if os.path.isdir(adapter_path):
                try:
                    from peft import PeftModel

                    model = PeftModel.from_pretrained(model, adapter_path)
                    model.eval()
                    print(f"Loaded LoRA adapter: {adapter_path}")
                except Exception as error:
                    print(f"Could not load LoRA adapter ({adapter_path}): {error}")
            else:
                print(f"LORA_ADAPTER path not found: {adapter_path}")
        print("Model ready.")


def gpu_task(func):
    if not ON_ZERO_GPU:
        return func
    return spaces.GPU(duration=30)(func)


def history_user_texts(history):
    texts = []
    for item in history or []:
        if isinstance(item, dict) and item.get("role") == "user":
            texts.append(message_text(item.get("content")))
        elif isinstance(item, (list, tuple)) and item:
            texts.append(message_text(item[0]))
    return texts


def detect_reply_lang(text, history=None):
    """Pick reply language from explicit request, current script, then history."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    en_req = (
        "english",
        "speak english",
        "in english",
        "reply in english",
        "i need english",
        "please say to english",
        "please say english",
        "say english",
        "ភាសាអង់គ្លេស",
        "និយាយអង់គ្លេស",
        "ឆ្លើយអង់គ្លេស",
    )
    km_req = (
        "khmer",
        "speak khmer",
        "in khmer",
        "speak in khmer",
        "ភាសាខ្មែរ",
        "និយាយខ្មែរ",
        "ឆ្លើយខ្មែរ",
    )

    if any(k in cleaned for k in en_req):
        return "en"
    if any(k in cleaned for k in km_req):
        return "km"

    # Current message script wins over older preference
    if has_khmer(text):
        return "km"
    if re.search(r"[a-zA-Z]", text or "") and not has_khmer(text):
        # Only treat as English if not forced Khmer earlier in chat without new latin-only msg
        for prev in reversed(history_user_texts(history)):
            prev_l = prev.lower()
            if any(k in prev_l for k in km_req):
                # User asked for Khmer before, but this message is Latin-only shop text
                break
            if any(k in prev_l for k in en_req):
                return "en"
        return "en"

    for prev in reversed(history_user_texts(history)):
        prev_l = prev.lower()
        if any(k in prev_l for k in en_req):
            return "en"
        if any(k in prev_l for k in km_req):
            return "km"

    return "km"


def compose_curated_khmer_reply(store_info, text):
    """Safe Khmer answers from store_info only — no small-model hallucination."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    # Always try FAQ with Khmer templates first
    faq = match_faq_answer(cleaned, store_info, lang="km")
    if faq:
        return faq

    v = store_template_vars(store_info)
    # Light routing by topic words
    if any(k in cleaned for k in ("បង់", "ទូទាត់", "khqr", "visa", "payment")):
        return fill_store_answer(
            "អាចបង់តាម៖ {payments}។ {online_payment_policy}។ {cod_policy}",
            store_info,
        )
    if any(k in cleaned for k in ("ដឹក", "ផ្ញើ", "grab", "foodpanda", "delivery")):
        return fill_store_answer(
            "មានសេវាដឹកជញ្ជូន៖ {delivery}។ {delivery_note}",
            store_info,
        )
    if any(k in cleaned for k in ("កម្មង់", "ទិញ", "order")):
        return fill_store_answer("{how_to_order}", store_info)
    if any(k in cleaned for k in ("ទំហំ", "size")):
        return fill_store_answer("{sizing_note}", store_info)
    if any(k in cleaned for k in ("ខូច", "ប្តូរ", "ត្រឡប់", "return")):
        return fill_store_answer("{damage_policy} {return_policy}", store_info)

    return (
        f"{v['brand_summary']} {v['owner_model']}\n"
        f"ប្រភេទទំនិញ៖ {v['categories']}។\n"
        f"{v['price_range']}\n"
        f"បង់បាន៖ {v['payments']}។ ដឹក៖ {v['delivery']}។\n"
        "សួរបន្តបានអំពីទំនិញ តម្លៃ ស្តុក ឬការកម្មង់។"
    )


def _format_sizes(size):
    if size in (None, "", []):
        return None
    if isinstance(size, (list, tuple)):
        # Show a short readable size range instead of a raw Python list
        bits = [str(s).strip() for s in size if str(s).strip()]
        if not bits:
            return None
        if len(bits) <= 3:
            return ", ".join(bits)
        return f"{bits[0]} … {bits[-1]} ({len(bits)} sizes)"
    return str(size)


def product_image_url(item):
    """Prefer absolute catalog image URLs for Gradio markdown."""
    if not item:
        return None
    for key in ("image_url", "main_image", "image", "photo", "thumbnail"):
        raw = item.get(key)
        if not raw:
            continue
        url = str(raw).strip()
        if url.startswith(("http://", "https://")):
            return url
    return None


def format_product_line(item, lang="km"):
    """One catalog card: optional image + price/size line (markdown for Gradio)."""
    name = item.get("name") or item.get("product") or "N/A"
    price = item.get("price")
    stock = item.get("stock")
    if stock is None:
        stock = item.get("qty")
    size = _format_sizes(item.get("size") or item.get("sizes"))
    color = item.get("color")
    category = item.get("category")

    parts = [f"**«{name}»**"]
    if lang == "en":
        if category:
            parts.append(str(category))
        if price is not None and price != "":
            try:
                parts.append(f"${float(price):g}")
            except (TypeError, ValueError):
                parts.append(f"${price}")
        if size:
            parts.append(f"size {size}")
        if color:
            parts.append(f"color {color}")
        if stock not in (None, ""):
            parts.append(f"stock {stock}")
    else:
        if category:
            parts.append(str(category))
        if price is not None and price != "":
            try:
                parts.append(f"តម្លៃ ${float(price):g}")
            except (TypeError, ValueError):
                parts.append(f"តម្លៃ ${price}")
        if size:
            parts.append(f"ទំហំ {size}")
        if color:
            parts.append(f"ពណ៌ {color}")
        if stock not in (None, ""):
            parts.append(f"ស្តុក {stock}")
    text = " — ".join(parts)

    img = product_image_url(item)
    if not img:
        return f"- {text}"
    safe_alt = (
        str(name)
        .replace("[", "")
        .replace("]", "")
        .replace("(", "")
        .replace(")", "")
        .replace("\n", " ")
        .strip()
        or "product"
    )
    return f"![{safe_alt}]({img})\n{text}"


def normalize_khmer_digits(text):
    """Convert Khmer digits ០-៩ to ASCII 0-9 for budget/size parsing."""
    table = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
    return (text or "").translate(table)


def _term_in_text(term, cleaned):
    """Khmer: substring OK. Latin: whole-word so «hat» ≠ «What»."""
    term = (term or "").lower().strip()
    if not term or not cleaned:
        return False
    if re.search(r"[\u1780-\u17FF]", term):
        return term in cleaned
    # Multi-word phrases (dad hat, t shirt)
    if " " in term or "-" in term:
        return term in cleaned
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", cleaned) is not None


def detect_wanted_category(text):
    """Return (label_km, label_en, match_terms) if user named a product type."""
    cleaned = normalize_khmer_digits(text or "").lower()
    # More specific first
    rules = [
        (
            "អាវយឺត / T-shirt",
            "T-shirts",
            (
                "អាវយឺត",
                "t-shirt",
                "tshirt",
                "t shirt",
                "tee",
                "tees",
                "polo",
            ),
        ),
        (
            "hoodie / អាវក្រៅ",
            "hoodies / jackets",
            ("hoodie", "hoodies", "អាវក្រៅ", "jacket", "sweater", "ហ៊ូឌី"),
        ),
        (
            "ខោ / jogger",
            "pants / joggers",
            (
                "ខោ",
                "jogger",
                "joggers",
                "jeans",
                "pants",
                "trousers",
                "shorts",
                "chinos",
            ),
        ),
        (
            "ស្បែកជើង",
            "shoes",
            (
                "ស្បែកជើង",
                "shoe",
                "shoes",
                "sneaker",
                "sneakers",
                "boot",
                "boots",
                "ប៉ាតា",
                "ប៊ូ",
            ),
        ),
        (
            "មួក / cap",
            "hats / caps",
            ("មួក", "hat", "cap", "caps", "dad hat"),
        ),
        (
            "កាបូប",
            "bags",
            ("កាបូប", "bag", "bags", "backpack", "wallet", "កាបូបលុយ"),
        ),
        (
            "អាវ",
            "tops / shirts",
            ("អាវ", "shirt", "shirts", "top", "tops"),
        ),
    ]
    for label_km, label_en, terms in rules:
        if any(_term_in_text(t, cleaned) for t in terms):
            return label_km, label_en, terms
    return None


def product_matches_category(item, terms):
    blob = " ".join(
        str(item.get(k, ""))
        for k in ("name", "product", "category", "description")
    ).lower()
    return any(_term_in_text(t, blob) for t in terms)


def wants_store_policy_ask(text):
    """Return / pay / ship / policy — answer FAQ before product browse."""
    cleaned = normalize_khmer_digits((text or "").lower())
    # Informal Khmer: ដូរ ≈ ប្តូរ (exchange)
    cleaned = cleaned.replace("ដូរទំនិញ", "ប្តូរទំនិញ").replace("ដូរ", "ប្តូរ")
    return any(
        k in cleaned
        for k in (
            "return",
            "returns",
            "exchange",
            "refund",
            "policy",
            "policies",
            "ប្តូរ",
            "ត្រឡប់",
            "សងលុយ",
            "ដូរ",
            "ដូរទំនិញ",
            "អាចដូរ",
            "អាចប្តូរ",
            "payment",
            "how can i pay",
            "how do i pay",
            "បង់",
            "ទូទាត់",
            "khqr",
            "delivery",
            "shipping",
            "ដឹក",
            "shipping fee",
            "ថ្លៃដឹក",
            "track order",
            "តាមដាន",
            "cancel order",
            "លុបកម្មង់",
        )
    )



def load_catalog_products():
    db_data = get_db_products(use_cache=True) or {}
    products = list(db_data.get("products") or [])
    if not products:
        products = load_json_products()
    return products, list(db_data.get("inventory_lots") or [])


def wants_cheap_deals(text):
    cleaned = normalize_khmer_digits(text or "").lower()
    return any(
        k in cleaned
        for k in (
            "ថោក",
            "ចុះថ្លៃ",
            "sale",
            "cheap",
            "cheaper",
            "affordable",
            "low price",
            "តម្លៃថោក",
            "ថ្លៃថោក",
            "បញ្ចុះ",
            "បញ្ចុះតម្លៃ",
            "discount",
            "promo",
            "promotion",
            "មានប្រូម៉ូ",
            "any discount",
            "discunt",
        )
    )


def wants_price_ask(text):
    cleaned = normalize_khmer_digits((text or "").lower())
    if parse_budget_usd(cleaned) is not None:
        return True
    return any(
        k in cleaned
        for k in (
            "តម្លៃ",
            "ថ្លៃ",
            "ប៉ុន្មាន",
            "how much",
            "price",
            "cost",
            "hm?",
            "prc",
            "prise",
            "$",
        )
    )


def wants_stock_ask(text):
    cleaned = normalize_khmer_digits((text or "").lower())
    return any(
        k in cleaned
        for k in (
            "ស្តុក",
            "stock",
            "available",
            "availability",
            "in stock",
            "instock",
            "មានស្តុក",
            "នៅសល់",
            "sold out",
            "អស់ស្តុក",
            "oos",
        )
    )


def wants_new_arrival_ask(text):
    cleaned = normalize_khmer_digits((text or "").lower())
    return any(
        k in cleaned
        for k in (
            "ថ្មី",
            "new arrival",
            "new arrivals",
            "new products",
            "latest",
            "what's new",
            "whats new",
            "មានថ្មី",
            "new?",
            "latest?",
        )
    )


def wants_search_ask(text):
    cleaned = normalize_khmer_digits((text or "").lower())
    return any(
        k in cleaned
        for k in (
            "រក",
            "រកមើល",
            "search",
            "find",
            "look for",
            "looking for",
            "show me",
            "show",
            "need",
            "បង្ហាញ",
            "ស្វែង",
        )
    )


def wants_buy_ask(text):
    cleaned = normalize_khmer_digits((text or "").lower())
    return any(
        k in cleaned
        for k in (
            "ចង់ទិញ",
            "wanna buy",
            "want to buy",
            "want buy",
            "i wanna",
            "buy ",
            " buy",
            "need buy",
            "ទិញ",
            "purchase",
        )
    ) or re.search(r"(?<!\w)buy(?!\w)", cleaned) is not None


def detect_wanted_brand(text):
    cleaned = normalize_khmer_digits((text or "").lower())
    brands = [
        (("nike", "nik", "niki", "nkie"), "Nike"),
        (("adidas", "addidas", "adiddas"), "Adidas"),
        (("puma", "pma"), "Puma"),
        (("calvin", "calvin klein"), "Calvin Klein"),
        (("h&m", "hm logg", "h and m"), "H&M"),
        (("under armour", "underarmour"), "Under Armour"),
        (("shein",), "SHEIN"),
    ]
    for keys, name in brands:
        if any(k in cleaned for k in keys):
            return name
    return None


def detect_wanted_size(text):
    """Extract size tokens like 42, L, XL, sz42."""
    cleaned = normalize_khmer_digits((text or "").lower())
    cleaned = cleaned.replace("sz", "size ")
    m = re.search(
        r"(?:size|ទំហំ)\s*([0-9]{2}|xxl|xl|xs|s|m|l)\b|\b([0-9]{2})\s*\?|\b(xxl|xl|xs)\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    return next(g for g in m.groups() if g)


def wants_availability_ask(text):
    """មានអាវទេ? / got hoodie? / hv black? / មានអត់ / មានខោខ្មៅអត់ / មានសអត់"""
    cleaned = normalize_khmer_digits(text or "").lower()
    cleaned = cleaned.replace("សរ", "ស")
    has_shop_entity = bool(
        detect_wanted_category(cleaned)
        or detect_wanted_brand(cleaned)
        or detect_wanted_colors(cleaned)
        or detect_wanted_size(cleaned)
        or needs_product_data(cleaned)
        or wants_color_question(cleaned)
    )
    # Khmer: មាន…អត់ / មាន…ទេ (slang gap between មាន and អត់)
    km_have = bool(re.search(r"មាន.{0,24}(អត់|ទេ)", cleaned)) or any(
        k in cleaned for k in ("មានទេ", "មានអត់", "មានអត", "មែនទេ", "នៅមាន")
    )
    en_have = any(
        k in cleaned
        for k in (
            "have any",
            "do you have",
            "got any",
            "got ",
            "u got",
            "hv ",
            "any ",
        )
    )
    if has_shop_entity and (
        km_have
        or en_have
        or any(k in cleaned for k in ("មាន", "ទេ", "អត់", "got", "hv", "have", "any", "need", "មែន"))
    ):
        return True
    return (km_have or en_have) and has_shop_entity


def format_top_seller_answer(rows, lang="km"):
    if not rows:
        if lang == "en":
            return "I couldn't find sales data right now. I can help you browse popular styles on /search instead."
        return "មិនឃើញទិន្នន័យលក់ឥឡូវទេ។ ខ្ញុំអាចជួយរកម៉ូដពេញនិយមនៅ /search ជំនួសបាន។"

    top = rows[0]
    name = top.get("product_name") or "N/A"
    qty = top.get("total_qty") or 0
    sales = top.get("total_sales") or 0
    price = top.get("sample_price")

    if lang == "en":
        answer = f"Current top seller is «{name}» (sold {qty} units"
        if sales:
            answer += f", about ${sales} total"
        if price is not None:
            answer += f", sample price ${price}"
        answer += ")."
        if len(rows) > 1:
            runners = [
                f"{row.get('product_name')} ({row.get('total_qty') or 0} units)"
                for row in rows[1:3]
            ]
            answer += " Next: " + " and ".join(runners) + "."
        return answer

    answer = (
        f"ទំនិញលក់ដាច់បំផុតបច្ចុប្បន្នគឺ «{name}» "
        f"(លក់បាន {qty} ដើម"
    )
    if sales:
        answer += f" សរុបប្រហែល ${sales}"
    if price is not None:
        answer += f" តម្លៃគំរូ ${price}"
    answer += ")។"

    if len(rows) > 1:
        runners = []
        for row in rows[1:3]:
            runners.append(
                f"{row.get('product_name')} ({row.get('total_qty') or 0} ដើម)"
            )
        answer += " បន្ទាប់មក៖ " + " និង ".join(runners) + "។"

    return answer


def identity_answer(store_info, lang="km"):
    for item in store_info.get("faq") or []:
        if item.get("id") == "identity":
            template = (
                item.get("answer_en") if lang == "en" else item.get("answer", "")
            )
            if lang == "en" and not template:
                template = (
                    "I am {assistant_name} for {store_name}. "
                    "I do not have any other name."
                )
            return fill_store_answer(template, store_info)
    if lang == "en":
        return fill_store_answer(
            "I am {assistant_name} for {store_name}. I do not have any other name.",
            store_info,
        )
    return fill_store_answer(
        "ខ្ញុំជា {assistant_name} របស់ហាង {store_name}។ ខ្ញុំមិនមានឈ្មោះផ្សេងទេ។",
        store_info,
    )


def sanitize_reply(answer, store_info, lang="km"):
    """Stop small models from inventing fake names / checkout fluff."""
    if not answer:
        return identity_answer(store_info, lang=lang)

    text = answer.strip()
    lower = text.lower()
    bad_name = re.search(
        r"\bmy name is\b|\bi am (koh|alex|sam|ai|assistant)\b|ឈ្មោះខ្ញុំគឺ",
        lower,
    )
    if bad_name and "fitandsleek" not in lower:
        return identity_answer(store_info, lang=lang)

    if any(k in text for k in ("បញ្ជាក់ការលក់", "order confirmed", "checkout")):
        if lang == "en":
            return (
                "I can show product info, prices, and stock. "
                "Please send a product name or ask for the product list."
            )
        return (
            "ខ្ញុំអាចបង្ហាញព័ត៌មានទំនិញ តម្លៃ និងស្តុកបាន។ "
            "សូមផ្ញើឈ្មោះទំនិញ ឬសួរ «បញ្ជីផលិតផល»។"
        )

    return text


def try_product_answer(text, lang="km"):
    """Answer product/stock/price questions from DB/JSON without the LLM."""
    if is_bestseller_question(text):
        return None

    db_data = get_db_products(use_cache=True) or {}
    products = list(db_data.get("products") or [])
    lots = list(db_data.get("inventory_lots") or [])
    if not products:
        products = load_json_products()

    cleaned = text.strip().lower()
    wants_list = any(
        k in cleaned
        for k in (
            "បញ្ជី",
            "ទាំងអស់",
            "all product",
            "product list",
            "list product",
            "មានអ្វីខ្លះ",
            "បង្ហាញទំនិញ",
            "បង្ហាញផលិតផល",
        )
    )

    tokens = [t for t in re.split(r"[\s,./?؟!]+", cleaned) if len(t) >= 3]

    def score(item):
        blob = " ".join(
            str(item.get(k, ""))
            for k in ("name", "product", "category", "color", "size", "sizes")
        ).lower()
        hits = sum(1 for t in tokens if t in blob)
        pname = str(item.get("name") or item.get("product") or "").lower()
        if pname and pname in cleaned:
            hits += 10
        return hits

    ranked_products = sorted(products, key=score, reverse=True)
    ranked_lots = sorted(lots, key=score, reverse=True)
    matched_products = [p for p in ranked_products if score(p) > 0][:5]
    matched_lots = [lot for lot in ranked_lots if score(lot) > 0][:5]

    if matched_products and score(matched_products[0]) >= 3:
        lines = [format_product_line(p, lang=lang) for p in matched_products[:3]]
        if lang == "en":
            return "Product info:\n- " + "\n- ".join(lines)
        return "ព័ត៌មានទំនិញ៖\n- " + "\n- ".join(lines)

    if not needs_product_data(text) and not wants_list and not matched_products:
        return None

    wants_stock = any(k in cleaned for k in ("ស្តុក", "stock", "មានទេ", "នៅសល់"))
    wants_price = any(k in cleaned for k in ("តម្លៃ", "price", "ថ្លៃ", "ប៉ុន្មាន"))

    if matched_lots and (wants_stock or wants_price or matched_products):
        lines = [format_product_line(lot, lang=lang) for lot in matched_lots]
        if lang == "en":
            return "Stock info:\n- " + "\n- ".join(lines)
        return "ព័ត៌មានទំនិញពីស្តុក៖\n- " + "\n- ".join(lines)

    if matched_products:
        lines = [format_product_line(p, lang=lang) for p in matched_products]
        if lang == "en":
            return "Related products:\n- " + "\n- ".join(lines)
        return "ទំនិញដែលពាក់ព័ន្ធ៖\n- " + "\n- ".join(lines)

    if products and (wants_list or needs_product_data(text)):
        lines = [format_product_line(p, lang=lang) for p in products[:8]]
        if lang == "en":
            return "Current products:\n- " + "\n- ".join(lines)
        return "ទំនិញបច្ចុប្បន្នមានដូចខាងក្រោម៖\n- " + "\n- ".join(lines)

    if needs_product_data(text) or wants_list:
        if lang == "en":
            return "I couldn't find product data right now. Want to browse /search, or tell me a style name?"
        return "មិនឃើញទិន្នន័យផលិតផលឥឡូវទេ។ ចង់មើល /search ឬប្រាប់ឈ្មោះម៉ូដ?"
    return None


def wants_flexible_reply(text):
    """Advice / open questions → LLM (Gemini-like), not rigid FAQ only."""
    keys = [
        "ណែនាំ",
        "មួយណា",
        "គួរយក",
        "សម្រាប់ខ្ញុំ",
        "ពន្យល់",
        "ហេតុអ្វី",
        "យ៉ាងម៉េចដែរ",
        "អាចជួយ",
        "recommend",
        "suggest",
        "which one",
        "which should",
        "what should",
        "help me choose",
        "compare",
        "difference",
        "advice",
        "explain",
        "why ",
        "why?",
        "how about",
        "can you help",
        "តើខ្ញុំគួរ",
        "ល្អជាង",
        "សាកសម",
    ]
    lower = (text or "").lower()
    return any(k in lower for k in keys)


def is_simple_greeting(text):
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    cleaned = cleaned.strip("\"'`“”")
    if not cleaned:
        return True
    bare = cleaned.rstrip("!?.។ ")
    if bare in {
        "hi",
        "hello",
        "hey",
        "yo",
        "sup",
        "good morning",
        "good afternoon",
        "good evening",
        "សួស្តី",
        "សួស្ដី",
        "ជំរាបសួរ",
        "ជម្រាបសួរ",
    }:
        return True
    if any(g in bare for g in ("សួស្តី", "សួស្ដី", "ជំរាបសួរ", "ជម្រាបសួរ")) and len(bare) <= 24:
        return True
    return re.match(r"^(hi|hello|hey|yo|sup)\b(.{0,20})?$", bare) is not None


_greeting_n = 0
_greeting_lock = threading.Lock()


def greeting_reply(lang="km", text=""):
    """Rotate greeting phrasing so repeats don't feel copy-pasted (still instant)."""
    global _greeting_n
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    casual = any(
        w in cleaned
        for w in ("bro", "brother", "dude", "mate", "friend", "bong", "បង", "មិត្ត")
    )
    with _greeting_lock:
        _greeting_n += 1
        n = _greeting_n

    if lang == "en":
        casual_pool = [
            "Hey! Welcome to Fit & Sleek 🙂 "
            "I can help with products, sizes, orders, or delivery — what are you looking for?",
            "What's up! I'm your Fit & Sleek shopping assistant. "
            "Want men, women, or kids styles — or tell me a budget and I'll suggest options?",
            "Hi friend! Glad you're here. "
            "I can find products, track orders, explain payment (KHQR/card), or recommend an outfit.",
            "Hey again 🙂 Looking for shoes, a hoodie, sale picks, or help tracking an order?",
        ]
        pool = [
            "Hi! 😊 Welcome — I'm your Fit & Sleek shopping assistant. "
            "I can help you find products, track orders, compare styles, and answer questions. What are you looking for today?",
            "Welcome to Fit & Sleek! I'd be happy to help. "
            "Products, sizes, payment, delivery, or returns — where should we start?",
            "Hello! Great to see you. "
            "Browse ideas: men / women / kids, new arrivals, or sale — or just tell me what you need.",
            "Hi there! Shopping made easy here. "
            "Try «black hoodie L», «how can I pay?», or «track my order» — I'll guide the next step.",
            "Welcome! I'm here to make shopping fast and personal. "
            "Tell me an occasion (work / casual / date) or a product — one question at a time.",
            "Hello again 🙂 Same shop, fresh help — find products, check stock, or track delivery?",
        ]
        chosen = casual_pool if casual else pool
        return chosen[(n + abs(hash(cleaned or "x"))) % len(chosen)]

    casual_pool_km = [
        "សួស្តីបង! ស្វាគមន៍មក Fit & Sleek 🙂 "
        "ខ្ញុំជួយរកទំនិញ ទំហំ កម្មង់ ឬដឹក — ថ្ងៃនេះចង់រកអ្វី?",
        "ហេ៎! ខ្ញុំជា shopping assistant របស់ Fit & Sleek។ "
        "បុរស ស្ត្រី កុមារ — ឬប្រាប់ថវិកា មក ខ្ញុំណែនាំជម្រើសឱ្យ!",
        "សួស្តីមិត្ត! រីករាយដែលមក។ "
        "អាចរកទំនិញ តាមដានកម្មង់ បង់ KHQR/កាត ឬណែនាំឈុតបាន។",
    ]
    pool_km = [
        "សួស្តី! 😊 ស្វាគមន៍ — ខ្ញុំជា Fit & Sleek shopping assistant។ "
        "ជួយរកទំនិញ តាមដានកម្មង់ ប្រៀបម៉ូដ និងឆ្លើយសំណួរ។ ថ្ងៃនេះចង់រកអ្វី?",
        "ស្វាគមន៍មក Fit & Sleek! រីករាយជួយ។ "
        "ទំនិញ ទំហំ ការទូទាត់ ដឹក ឬប្តូរ — ចាប់ផ្តើមពីណា?",
        "សួស្តី 🙂 ទិញលក់ងាយៗនៅទីនេះ។ "
        "សាក៖ «អាវខ្មៅ L» «បង់ម៉េច?» ឬ «តាមដានកម្មង់» — ខ្ញុំប្រាប់ជំហានបន្ទាប់។",
        "សួស្តី! ខ្ញុំជួយឱ្យទិញលក់លឿន និងផ្ទាល់ខ្លួន។ "
        "ប្រាប់ឱកាស (ការងារ/ប្រចាំថ្ងៃ/ណាត់ជួប) ឬទំនិញ — សួរម្តងមួយ។",
        "សួស្តីម្តងទៀត 🙂 រកទំនិញ ពិនិត្យស្តុក ឬតាមដានដឹក?",
    ]
    chosen = casual_pool_km if casual else pool_km
    return chosen[(n + abs(hash(cleaned or "x"))) % len(chosen)]


def try_fast_answer(text, store_info, lang="km", allow_faq=True, allow_products=True):
    """Instant answers for greetings and common store FAQ (no model)."""
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    if not cleaned or is_simple_greeting(cleaned):
        return greeting_reply(lang, text=cleaned)

    how_are_you_keys = (
        "how are you",
        "how about you",
        "how's it going",
        "how is it going",
        "how r you",
        "អ្នកសុខសប្បាយទេ",
        "សុខសប្បាយទេ",
    )
    bare = cleaned.rstrip("!?.")
    if bare in how_are_you_keys or any(
        bare.startswith(k) or k in bare for k in how_are_you_keys
    ):
        if lang == "en":
            return (
                "I'm doing well! I am Fitandsleek AI Assistant. "
                "Would you like to ask about products or the store?"
            )
        return (
            "សុខសប្បាយជាទេ! ខ្ញុំជា Fitandsleek AI Assistant។ "
            "តើអ្នកចង់សួរអ្វីអំពីទំនិញ ឬហាង?"
        )

    thanks = {"អរគុណ", "សូមអរគុណ", "thanks", "thank you", "thx"}
    if cleaned in thanks or cleaned.rstrip("!?.") in thanks:
        if lang == "en":
            return (
                "You're welcome! Ask anytime about Fitandsleek products or policies."
            )
        return "សូមអរគុណ! បើចង់សួរបន្តអំពីទំនិញ ឬហាង Fitandsleek សូមសរសេរមកបាន។"

    faq_answer = match_faq_answer(cleaned, store_info, lang=lang)
    # Return / exchange / pay / ship must win over bare «ទំនិញ» catalog listing
    if faq_answer and wants_store_policy_ask(cleaned):
        return faq_answer

    if faq_answer and any(
        k in cleaned
        for k in (
            "english",
            "khmer",
            "ភាសាខ្មែរ",
            "ភាសាអង់គ្លេស",
            "និយាយខ្មែរ",
            "និយាយអង់គ្លេស",
            "ឆ្លើយខ្មែរ",
            "ឆ្លើយអង់គ្លេស",
            "speak english",
            "speak khmer",
            "i need english",
        )
    ):
        return faq_answer

    if faq_answer and any(
        k in cleaned
        for k in (
            "cost",
            "តម្លៃដើម",
            "ប្រាក់ចំណេញ",
            "profit",
            "អ្នកផ្គត់ផ្គង់",
            "supplier",
            "role-based",
            "alert ស្តុក",
            "ប្រព័ន្ធគ្រប់គ្រង",
        )
    ):
        return faq_answer

    wants_buy = any(
        k in cleaned
        for k in (
            "want buy",
            "want to buy",
            "i want buy",
            "i wanna buy",
            "ចង់ទិញ",
            "ទិញទំនិញ",
            "buy a product",
            "buy product",
            "buy products",
            "buy produts",
        )
    ) or (
        re.search(r"\bbuy\b", cleaned)
        and any(k in cleaned for k in ("product", "produt", "item", "something", "ទំនិញ"))
    )
    if wants_buy and allow_products:
        product_answer = try_product_answer(text, lang=lang)
        how = fill_store_answer(
            "{how_to_order_en}" if lang == "en" else "{how_to_order}",
            store_info,
        )
        if product_answer:
            return f"{how}\n\n{product_answer}"
        return how

    if not is_shop_related(cleaned) and re.search(
        r"\bwhat (is|are)\b|\bwho (is|are|'s)\b|\bdefine\b|\bceo\b|\bfounder\b|"
        r"តើអ្វីជា|អ្វីទៅជា|ជាអ្វី|នាយក|ស្ថាបនិក",
        cleaned,
    ):
        return None

    if not allow_faq:
        return None

    if is_bestseller_question(cleaned):
        rows = get_top_sellers(use_cache=True)
        if rows is None:
            if lang == "en":
                return "Could not load sales data from the database. Please try again."
            return "មិនអាចទាញទិន្នន័យលក់ពី Database បានទេ។ សូមព្យាយាមម្តងទៀត។"
        return format_top_seller_answer(rows, lang=lang)

    # Dry FAQ/catalog lists → skip when LLM will do a sales pitch
    if not allow_products and wants_sales_catalog_chat(cleaned):
        return None

    # Product/budget/cheap asks beat generic style/price FAQ templates
    if allow_products:
        colors = try_colors_answer(text, store_info, lang=lang)
        if colors:
            return colors
        browse = try_category_browse_answer(text, lang=lang)
        if browse:
            return browse
        budget = try_budget_answer(text, lang=lang)
        if budget:
            return budget
        product_answer = try_product_answer(text, lang=lang)
        if product_answer and (
            wants_availability_ask(cleaned)
            or detect_wanted_category(cleaned)
            or wants_cheap_deals(cleaned)
            or wants_color_question(cleaned)
            or needs_product_data(cleaned)
        ):
            return product_answer

    if faq_answer:
        # Don't let style/price FAQ steal concrete product questions
        if allow_products and (
            wants_cheap_deals(cleaned)
            or detect_wanted_category(cleaned)
            or parse_budget_usd(cleaned) is not None
            or wants_color_question(cleaned)
        ):
            pass
        else:
            return faq_answer

    if not allow_products:
        return None

    product_answer = try_product_answer(text, lang=lang)
    if product_answer:
        return product_answer

    return None


@gpu_task
def generate_reply(prompt):
    global _model_device, model, tokenizer

    ensure_model_loaded()

    device = _model_device if _model_device in {"cpu", "cuda"} else "cpu"
    if USE_CUDA:
        device = "cuda"
        if _model_device != "cuda":
            model.to(device=device, dtype=torch.float16)
            _model_device = "cuda"
    elif ON_ZERO_GPU and torch.cuda.is_available():
        device = "cuda"
        if _model_device != "cuda":
            model.to(device=device, dtype=torch.float16)
            _model_device = "cuda"

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    # Cap prompt size — long RAG context makes every token slower
    max_prompt_tokens = 1536
    input_len = inputs["input_ids"].shape[-1]
    if input_len > max_prompt_tokens:
        inputs["input_ids"] = inputs["input_ids"][:, -max_prompt_tokens:]
        if "attention_mask" in inputs:
            inputs["attention_mask"] = inputs["attention_mask"][
                :, -max_prompt_tokens:
            ]
        input_len = max_prompt_tokens

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = generated[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def is_shop_related(text):
    cues = [
        "fitandsleek",
        "ហាង",
        "ទំនិញ",
        "ផលិតផល",
        "តម្លៃ",
        "ស្តុក",
        "បង់",
        "ទូទាត់",
        "ដឹក",
        "កម្មង់",
        "អាវ",
        "ស្បែកជើង",
        "កាបូប",
        "មួក",
        "នាឡិកា",
        "ស្រោម",
        "ខ្សែ",
        "ប៉ាតា",
        "ប៊ូ",
        "ទំហំ",
        "ប្រូម៉ូ",
        "ចុះថ្លៃ",
        "អំណោយ",
        "ថែទាំ",
        "ខេត្ត",
        "ភ្នំពេញ",
        "វិក្កយបត្រ",
        "លុបកម្មង់",
        "សាកពាក់",
        "ថវិកា",
        "បុរស",
        "លក់ដាច់",
        "ណែនាំ",
        # Latin: use whole-word match below for short words
        "product",
        "price",
        "stock",
        "payment",
        "delivery",
        "shipping",
        "order",
        "sneaker",
        "sneakers",
        "boots",
        "jacket",
        "hoodie",
        "watch",
        "belt",
        "sock",
        "socks",
        "bestseller",
        "popular",
        "recommend",
        "suggest",
        "purchase",
        "fashion",
        "outfit",
        "gift",
        "return",
        "exchange",
        "promo",
        "discount",
        "budget",
        "store",
        "shop",
        "khqr",
        "visa",
        "grab",
        "foodpanda",
        "vireak",
        "fit and sleek",
        "ថោក",
        "ត្រឹម",
        "ថវិកា",
        "អាវយឺត",
        "sale",
        "cheap",
        "មានអត់",
        "មានទេ",
        "បញ្ចុះ",
        "ថ្មី",
        "nike",
        "adidas",
        "hoodie",
        "jogger",
        "discount",
        "promo",
        "stock",
        "available",
    ]
    short_en = {
        "pay",
        "buy",
        "size",
        "shoe",
        "shoes",
        "boot",
        "bag",
        "hat",
        "cap",
        "care",
        "men",
        "tee",
        "got",
        "hv",
        "blk",
        "new",
        "cost",
        "find",
        "need",
    }
    lower = (text or "").lower()
    if "$" in lower or "៛" in lower:
        return True
    if any(c in lower for c in cues):
        return True
    return any(
        re.search(rf"(?<!\w){re.escape(w)}(?!\w)", lower) for w in short_en
    )


def try_scope_answer(text, lang="km"):
    """Instant replies for compliments / dangerous code asks (no LLM)."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    bare = cleaned.rstrip("!?.")

    compliments = {
        "you are good",
        "you're good",
        "you are great",
        "good job",
        "well done",
        "nice",
        "awesome",
        "ពូកែ",
        "អស្ចារ្យ",
        "ល្អណាស់",
    }
    if bare in compliments or any(c in bare for c in compliments):
        if lang == "en":
            return (
                "Thank you! I can help with Fitandsleek products, prices, stock, "
                "payment, delivery, and ordering. What would you like to know?"
            )
        return (
            "សូមអរគុណ! ខ្ញុំអាចជួយអំពីទំនិញ Fitandsleek តម្លៃ ស្តុក "
            "ការទូទាត់ ដឹកជញ្ជូន និងការកម្មង់។ តើអ្នកចង់សួរអ្វី?"
        )

    # Only block writing code / exploits — "what is Python?" is allowed
    wants_write_code = any(
        k in cleaned
        for k in (
            "write code",
            "write a script",
            "write a program",
            "សរសេរ code",
            "សរសេរកូដ",
            "leetcode",
            "hack",
            "malware",
            "exploit",
        )
    ) or (
        re.search(r"\b(write|generate|create)\b.{0,20}\b(code|script|program)\b", cleaned)
        is not None
    )
    if wants_write_code and not is_shop_related(cleaned):
        if lang == "en":
            return (
                "I can briefly explain what programming languages are, "
                "but I don't write code or scripts here. "
                "I'm mainly Fitandsleek's shopping assistant — ask about products, "
                "payment, or delivery anytime! 😊"
            )
        return (
            "ខ្ញុំអាចពន្យល់ខ្លីៗថា programming ជាអ្វីបាន "
            "ប៉ុន្តែមិនសរសេរ code/script នៅទីនេះទេ។ "
            "ខ្ញុំជាចម្បងជួយហាង Fitandsleek — សួរទំនិញ ការទូទាត់ ឬដឹកបាន! 😊"
        )

    return None


def wants_recommend_ask(text):
    cleaned = normalize_khmer_digits((text or "").lower())
    return any(
        k in cleaned
        for k in (
            "ណែនាំ",
            "មួយណា",
            "គួរយក",
            "សម្រាប់ខ្ញុំ",
            "សម្រាប់ទៅ",
            "ស្លៀកអ្វី",
            "ពាក់អ្វី",
            "recommend",
            "suggest",
            "which one",
            "which should",
            "what should",
            "help me choose",
            "what to wear",
            "outfit for",
            "សាកសម",
            "ល្អជាង",
            "look for",
        )
    )


def is_general_knowledge_ask(text):
    """Definition / encyclopedia style — not a Fit & Sleek shopping ask."""
    cleaned = normalize_khmer_digits(re.sub(r"\s+", " ", (text or "").strip().lower()))
    if not cleaned:
        return False
    # Store questions like «what is KHQR / return policy» stay on shop paths
    if is_shop_related(cleaned):
        return False
    return bool(
        re.search(
            r"\bwhat\s+(is|are|was|were)\b|"
            r"\bwho\s+(is|are|was|were)\b|"
            r"\bwhere\s+(is|are|was|were)\b|"
            r"\bwhen\s+(is|are|was|were)\b|"
            r"\bwhy\s+(is|are|do|does|did)\b|"
            r"\btell me about\b|\bexplain\b|\bdefine\b|"
            r"តើអ្វីជា|អ្វីទៅជា|ជាអ្វី|នៅឯណា|គឺជាអ្វី|អ្នកណាជា",
            cleaned,
        )
    )


def wants_outfit_occasion(text):
    """False for encyclopedia asks like «what is Norton University?»."""
    cleaned = normalize_khmer_digits(re.sub(r"\s+", " ", (text or "").strip().lower()))
    if is_general_knowledge_ask(cleaned):
        return False
    if re.search(
        r"\b(what|who|where)\s+(is|are|was|were)\b|"
        r"\btell me about\b|\bdefine\b|\bexplain\b|"
        r"តើអ្វីជា|អ្វីទៅជា|ជាអ្វី|គឺជាអ្វី",
        cleaned,
    ):
        if wants_recommend_ask(cleaned):
            return True
        return any(
            k in cleaned
            for k in (
                "wear",
                "outfit",
                "recommend",
                "suggest",
                "ស្លៀក",
                "ពាក់",
                "ណែនាំ",
                "សម្រាប់ទៅ",
                "for school",
                "for uni",
                "for campus",
                "for university",
                "for college",
                "to school",
                "to campus",
                "to uni",
                "ទៅសាលា",
                "ទៅសាកល",
            )
        )
    return True


def detect_occasion(text):
    """Map situation words → styling brief + catalog prefer terms."""
    cleaned = normalize_khmer_digits(re.sub(r"\s+", " ", (text or "").strip().lower()))
    # Common typo: កម្មវីធី → កម្មវិធី
    cleaned = cleaned.replace("កម្មវីធី", "កម្មវិធី")
    # (keys, id, label_km, label_en, tip_km, tip_en, prefer_terms)
    rules = [
        (
            (
                "សមុទ្រ",
                "beach",
                "sea",
                "seaside",
                "ocean",
                "កោះ",
                "island",
                "ឆ្នេរ",
                "swim",
                "vacation beach",
            ),
            "beach",
            "ទៅសមុទ្រ / beach",
            "beach / seaside",
            "ណែនាំស្រាលៗ ស្រួលក្តៅ៖ អាវ/tee · ខោស្រាល/chinos · មួក · កាបូបស្ពាយ។ ពណ៌ស្រាល (ស / beige / khaki / navy)។",
            "Keep it light for heat: tee/shirt · easy pants/chinos · hat · backpack. Prefer light colors (white / beige / khaki / navy).",
            ("shirt", "tee", "hat", "cap", "backpack", "bag", "chino", "short", "អាវ", "មួក", "កាបូប"),
        ),
        (
            (
                "អាពាហ៍",
                "ពិធី",
                "wedding",
                "formal",
                "suit",
                "ផ្លូវការ",
                "កម្មវិធី",
                "កម្មវីធី",
                "event",
                "ceremony",
                "program",
                "party event",
                "ទៅកម្មវិធី",
                "ទៅកម្មវីធី",
                "កម្មវិធីរាត្រី",
                "បុណ្យ",
            ),
            "event",
            "កម្មវិធី / ពិធី",
            "event / ceremony",
            "ណែនាំស្អាតសម្រាប់កម្មវិធី៖ អាវស្អាត · ខោ/chinos · អាវក្រៅស្រាល · ពណ៌ navy/ខ្មៅ/ស។ ប្រាប់ទំហំ — ខ្ញុំជ្រើសឱ្យ!",
            "Polished event look: neat shirt · pants/chinos · light jacket · navy/black/white. Tell me your size — I’ll pick for you!",
            ("shirt", "jacket", "chino", "belt", "អាវ", "bomber"),
        ),
        (
            (
                "សម្ភាសន៍",
                "interview",
                "ប្រជុំ",
                "meeting",
                "ការិយាល័យ",
                "ការងារ",
                "office",
                "work",
                "business",
            ),
            "office",
            "ការិយាល័យ / ការងារ",
            "office / work",
            "ណែនាំ smart casual៖ អាវ/oxford · chinos · ខ្សែ · អាវក្រៅស្រាល។",
            "Smart casual: shirt/oxford · chinos · belt · light jacket.",
            ("shirt", "chino", "jacket", "belt", "អាវ", "pants"),
        ),
        (
            (
                "ណាត់ជួប",
                "ណាត់",
                "date",
                "date night",
                "dinner date",
            ),
            "date",
            "ណាត់ជួប / date",
            "date night",
            "ណែនាំស្ទីលមិនលើស៖ polo/អាវ slim · chinos/jeans · sneakers ស្អាត។",
            "Stylish but not overdone: fitted polo/shirt · slim chinos/jeans · clean sneakers.",
            ("shirt", "polo", "chino", "jacket", "អាវ"),
        ),
        (
            (
                "gym",
                "workout",
                "fitness",
                "training",
                "ហាត់ប្រាណ",
                "កីឡា",
                "sport",
                "sporty",
            ),
            "gym",
            "gym / កីឡា",
            "gym / sport",
            "ណែនាំស្រួលហាត់៖ tee/អាវស្រាល · jogger/ខោកីឡា · កាបូប។",
            "Easy training kit: light tee · joggers · backpack.",
            ("jogger", "tee", "shirt", "backpack", "hoodie", "ខោ", "អាវ"),
        ),
        (
            (
                "ភ្លៀង",
                "rain",
                "rainy",
                "waterproof",
                "រដូវភ្លៀង",
            ),
            "rain",
            "រដូវភ្លៀង",
            "rainy weather",
            "ណែនាំអាវក្រៅ/windbreaker · កាបូប · ពណ៌ងាយផ្គូ។",
            "Grab a windbreaker/jacket · backpack · easy neutrals.",
            ("jacket", "windbreaker", "bomber", "backpack", "hoodie", "អាវក្រៅ"),
        ),
        (
            (
                "ធ្វើដំណើរ",
                "travel",
                "trip",
                "vacation",
                "កម្សាន្ត",
                "ទេសចរណ៍",
                "airport",
            ),
            "travel",
            "ធ្វើដំណើរ / travel",
            "travel / trip",
            "ណែនាំស្រួលដើរ៖ កាបូបស្ពាយ · អាវ/hoodie · ខោស្រួល · មួក។",
            "Travel-friendly: backpack · tee/hoodie · easy pants · cap.",
            ("backpack", "bag", "hoodie", "jacket", "hat", "chino", "shirt", "កាបូប", "មួក"),
        ),
        (
            (
                "party",
                "night out",
                "club",
                "យប់",
                "ចេញយប់",
            ),
            "party",
            "ចេញយប់ / party",
            "night out / party",
            "ណែនាំ sharp៖ អាវ/jacket · ខោចាស់ៗ · ពណ៌ខ្មៅ/navy។",
            "Go sharp: shirt/jacket · darker pants · black/navy.",
            ("jacket", "shirt", "bomber", "អាវ"),
        ),
        (
            (
                "សាលា",
                "សាកលវិទ្យាល័យ",
                "university",
                "uni",
                "campus",
                "school",
                "college",
            ),
            "campus",
            "សាលា / សាកលវិទ្យាល័យ",
            "school / campus",
            "ណែនាំស្រួលប្រចាំថ្ងៃ៖ tee/hoodie · ខោ/chino · កាបូប · មួក។",
            "Easy campus: tee/hoodie · pants/chinos · backpack · cap.",
            ("hoodie", "shirt", "backpack", "hat", "chino", "jacket", "កាបូប", "មួក"),
        ),
        (
            (
                "ក្តៅ",
                "hot",
                "summer",
                "humid",
                "រដូវក្តៅ",
            ),
            "hot",
            "អាកាសធាតុក្តៅ",
            "hot weather",
            "ណែនាំស្រាល៖ tee/អាវស្តើង · ខោស្រាល · មួក · ពណ៌ស្រាល។",
            "Stay cool: light tee/shirt · easy pants · hat · light colors.",
            ("shirt", "tee", "hat", "cap", "chino", "short", "មួក", "អាវ"),
        ),
        (
            (
                "ត្រជាក់",
                "cold",
                "winter",
                "រដូវត្រជាក់",
            ),
            "cold",
            "អាកាសធាតុត្រជាក់",
            "cold weather",
            "ណែនាំអាវក្រៅ/hoodie/jacket · ស្រទាប់។",
            "Layer up: hoodie/jacket/outerwear.",
            ("jacket", "hoodie", "windbreaker", "bomber", "អាវក្រៅ"),
        ),
        (
            (
                "ប្រចាំថ្ងៃ",
                "casual",
                "everyday",
                "weekend",
                "ចុងសប្តាហ៍",
                "streetwear",
            ),
            "casual",
            "ប្រចាំថ្ងៃ / casual",
            "everyday casual",
            "ណែនាំងាយៗ៖ tee/hoodie · ខោ/chino · មួក/កាបូប។",
            "Easy everyday: tee/hoodie · pants/chinos · hat/bag.",
            ("shirt", "hoodie", "chino", "hat", "backpack", "jacket", "អាវ", "ខោ"),
        ),
    ]
    for keys, oid, label_km, label_en, tip_km, tip_en, prefer in rules:
        if any(k in cleaned for k in keys):
            return {
                "id": oid,
                "label_km": label_km,
                "label_en": label_en,
                "tip_km": tip_km,
                "tip_en": tip_en,
                "prefer": prefer,
            }
    return None


def score_product_for_occasion(item, prefer_terms):
    blob = " ".join(
        str(item.get(k, ""))
        for k in ("name", "product", "category", "description")
    ).lower()
    score = sum(2 for t in prefer_terms if t.lower() in blob)
    try:
        price = float(item.get("price") or 0)
        if 5 <= price <= 80:
            score += 1
    except (TypeError, ValueError):
        pass
    if item.get("in_stock", True) is False:
        score -= 5
    return score


def try_recommend_answer(text, lang="km"):
    """Occasion + category recommendations from live catalog (beach, event, office…)."""
    cleaned = normalize_khmer_digits(re.sub(r"\s+", " ", (text or "").strip().lower()))
    cleaned = cleaned.replace("កម្មវីធី", "កម្មវិធី")
    occasion = detect_occasion(cleaned)
    # Don't treat «what is Norton University?» as campus outfit shopping
    if occasion is not None and not wants_outfit_occasion(cleaned):
        occasion = None
    # Any detected occasion (even short «ទៅកម្មវិធី») → recommend
    if occasion is None and not wants_recommend_ask(cleaned):
        return None

    category_map = [
        (("ស្បែកជើងប៊ូ", "boot", "boots"), ["boot", "boots", "ប៊ូ"]),
        (("ស្បែកជើងប៉ាតា", "sneaker", "sneakers", "ប៉ាតា"), ["sneaker", "ប៉ាតា"]),
        (("ស្បែកជើង", "shoe", "shoes"), ["shoe", "ស្បែកជើង", "ប៉ាតា", "ប៊ូ"]),
        (("hoodie", "ហ៊ូឌី"), ["hoodie", "ហ៊ូឌី"]),
        (("អាវក្រៅ", "jacket", "windbreaker", "bomber"), ["jacket", "អាវក្រៅ", "bomber", "windbreaker"]),
        (("អាវយឺត", "t-shirt", "tshirt", "tee"), ["shirt", "tee", "អាវ"]),
        (("កាបូប", "bag", "backpack"), ["bag", "backpack", "កាបូប"]),
        (("មួក", "hat", "cap"), ["hat", "cap", "មួក"]),
        (("ខោ", "jogger", "jeans", "pants", "chinos"), ["chino", "jogger", "pants", "jeans", "ខោ"]),
        (("អាវ", "shirt", "top"), ["shirt", "អាវ", "tee"]),
    ]

    wanted_terms = None
    for keys, labels in category_map:
        if any(k in cleaned for k in keys):
            wanted_terms = labels
            break

    products, _lots = load_catalog_products()
    if not products:
        if lang == "en":
            return (
                "I'd love to recommend an outfit — browse /search while I wait for catalog data. "
                "Tell me occasion (beach / office / gym) + size."
            )
        return (
            "រីករាយណែនាំ! មើល /search រួចប្រាប់ឱកាស (សមុទ្រ / ការិយាល័យ / gym) + ទំហំ។"
        )

    pool = products
    if wanted_terms:
        matched = [
            p
            for p in products
            if any(t.lower() in " ".join(
                str(p.get(k, "")) for k in ("name", "category", "product")
            ).lower() for t in wanted_terms)
        ]
        if matched:
            pool = matched

    if occasion:
        ranked = sorted(
            pool,
            key=lambda p: score_product_for_occasion(p, occasion["prefer"]),
            reverse=True,
        )
        # Keep items that somehow match occasion, else fall back to top of pool
        scored = [p for p in ranked if score_product_for_occasion(p, occasion["prefer"]) > 0]
        picks = (scored or ranked)[:4]
        label = occasion["label_en"] if lang == "en" else occasion["label_km"]
        tip = occasion["tip_en"] if lang == "en" else occasion["tip_km"]
        if lang == "en":
            lines = [
                f"Great — outfit ideas for **{label}** 😊",
                tip,
                "",
                "**Picks from live catalog:**",
            ]
            for p in picks:
                lines.append(format_product_line(p, lang="en"))
            lines.extend(
                [
                    "",
                    "Tell me your size (e.g. L / 42) or budget — I'll narrow it down. "
                    "More: /search · /search?tab=new",
                ]
            )
            return "\n".join(lines)
        lines = [
            f"ល្អណាស់ — ណែនាំសម្រាប់ **{label}** 😊",
            tip,
            "",
            "**ជម្រើសពីកាតាឡុកផ្ទាល់:**",
        ]
        for p in picks:
            lines.append(format_product_line(p, lang="km"))
        lines.extend(
            [
                "",
                "ប្រាប់ទំហំ (ឧ. L / ៤២) ឬថវិកា — ខ្ញុំជ្រើសឱ្យច្បាស់ជាង។ "
                "មើលបន្ថែម៖ /search · /search?tab=new",
            ]
        )
        return "\n".join(lines)

    # Generic recommend without clear occasion
    picks = pool[:4]
    if lang == "en":
        lines = [
            "Happy to recommend! Here are live picks 😊",
            "",
        ]
        for p in picks:
            lines.append(format_product_line(p, lang="en"))
        lines.extend(
            [
                "",
                "For a better match, tell me the occasion — beach, office, date, gym, travel, rain — "
                "plus size or budget.",
            ]
        )
        return "\n".join(lines)
    lines = [
        "រីករាយណែនាំ! ទំនិញពីកាតាឡុកផ្ទាល់ 😊",
        "",
    ]
    for p in picks:
        lines.append(format_product_line(p, lang="km"))
    lines.extend(
        [
            "",
            "ដើម្បីណែនាំច្បាស់ជាង ប្រាប់ឱកាស — សមុទ្រ · ការិយាល័យ · ណាត់ជួប · gym · ធ្វើដំណើរ · ភ្លៀង — "
            "បូកទំហំ ឬថវិកា។",
        ]
    )
    return "\n".join(lines)


def try_about_store_answer(text, store_info, lang="km"):
    """Instant store overview — common Khmer/English phrasings (no LLM)."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    # "products in the store" is catalog chat — not brand about
    if any(
        k in cleaned
        for k in (
            "product",
            "products",
            "produt",
            "ទំនិញ",
            "ផលិតផល",
            "លក់អ្វី",
            "មានអ្វី",
            "price",
            "stock",
            "តម្លៃ",
            "ស្តុក",
        )
    ):
        return None
    cues = (
        "អំពីហាង",
        "ប្រាប់ខ្ញុំពីហាង",
        "ប្រាប់ពីហាង",
        "ពីហាង",
        "ណែនាំហាង",
        "ណែនាំពីហាង",
        "ស្គាល់ហាង",
        "ហាងនេះជាអ្វី",
        "about store",
        "about the store",
        "about fitandsleek",
        "tell me about",
        "me about fitandsleek",
    )
    mentions_store = ("ហាង" in cleaned or "store" in cleaned or "shop" in cleaned) and (
        "fitandsleek" in cleaned or "ប្រាប់" in cleaned or "អំពី" in cleaned or "about" in cleaned
    )
    if not (any(c in cleaned for c in cues) or mentions_store or cleaned.strip() == "fitandsleek"):
        return None

    for item in store_info.get("faq") or []:
        if item.get("id") != "about":
            continue
        template = item.get("answer_en") if lang == "en" else item.get("answer", "")
        if lang == "en" and not template:
            template = "{brand_summary_en} {owner_model_en}"
        return fill_store_answer(template, store_info)
    return fill_store_answer(
        "{brand_summary} {owner_model}" if lang != "en" else "{brand_summary_en} {owner_model_en}",
        store_info,
    )


def wants_one_best_product(text):
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    return bool(
        re.search(
            r"\b(1|one|a|the)\s+best\b|\bbest product\b|\btop (pick|product|recommendation)\b|"
            r"\brecommend (one|1|a product)\b|\bfor me\b|"
            r"\bjust\s*1\b|\bonly\s*1\b|\bgive me (just )?1\b|\bone only\b|"
            r"ល្អបំផុត|ណែនាំមួយ|មួយណាល្អ|ទំនិញល្អ|តែមួយ|មួយគត់",
            cleaned,
        )
    )


def parse_budget_usd(text):
    """Extract a USD budget from messages like 'I have 50$', 'ត្រឹម៣០$', 'តម្លៃ10$'."""
    cleaned = normalize_khmer_digits(text or "")
    cleaned = re.sub(r"\s+", " ", cleaned.strip().lower())
    # Strip odd combining marks / typos like ទេ៊
    cleaned = re.sub(r"[^\w\s\u1780-\u17FF$.,]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    patterns = [
        r"(?:have|has|under|below|budget|max|only|just|within|with|around|about)\s*\$?\s*(\d+(?:\.\d+)?)",
        r"(?:ក្រោម|មាន|ថវិកា|ត្រឹម|ប្រហែល|តម្លៃ|ថ្លៃ)\s*\$?\s*(\d+(?:\.\d+)?)",
        r"តម្លៃ\s*(\d+(?:\.\d+)?)\s*\$?",
        r"\$\s*(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*(?:\$|usd|dollars?)",
        r"ត្រឹម\s*(\d+(?:\.\d+)?)",
    ]
    for pat in patterns:
        m = re.search(pat, cleaned)
        if m:
            try:
                val = float(m.group(1))
                if 0.01 <= val <= 5000:
                    return val
            except ValueError:
                continue
    return None


def try_budget_answer(text, lang="km"):
    """Instant picks under a budget — category-aware when user says pants/shirt/etc."""
    cleaned = normalize_khmer_digits(re.sub(r"\s+", " ", (text or "").strip().lower()))
    budget = parse_budget_usd(cleaned)
    if budget is None:
        return None

    shopping = any(
        k in cleaned
        for k in (
            "buy",
            "product",
            "products",
            "should",
            "recommend",
            "what",
            "pick",
            "ទិញ",
            "ទំនិញ",
            "ផលិតផល",
            "ណែនាំ",
            "ថវិកា",
            "budget",
            "have",
            "មាន",
            "ត្រឹម",
            "ក្រោម",
            "តម្លៃ",
            "ថ្លៃ",
            "ថោក",
            "ទេ",
            "under",
            "around",
            "$",
        )
    ) or bool(detect_wanted_category(cleaned))
    if not shopping:
        return None

    products, _lots = load_catalog_products()
    if not products:
        return None

    cat = detect_wanted_category(cleaned)
    pool = products
    cat_label = None
    if cat:
        cat_label = cat[1] if lang == "en" else cat[0]
        matched = [p for p in products if product_matches_category(p, cat[2])]
        if matched:
            pool = matched

    affordable = []
    for p in pool:
        try:
            price = float(p.get("price"))
        except (TypeError, ValueError):
            continue
        if price <= budget and p.get("in_stock", True) is not False:
            affordable.append((price, p))
    affordable.sort(key=lambda x: x[0])
    picks = [p for _, p in affordable[:5]]

    if not picks:
        # Category asked but nothing in budget — show cheapest in category or any under budget
        if cat:
            cat_all = []
            for p in products:
                if not product_matches_category(p, cat[2]):
                    continue
                try:
                    cat_all.append((float(p.get("price")), p))
                except (TypeError, ValueError):
                    continue
            cat_all.sort(key=lambda x: x[0])
            if lang == "en":
                if cat_all:
                    lines = [
                        f"I'd be happy to help! I couldn't find **{cat_label}** at or under **${budget:g}** right now.",
                        f"Closest {cat_label} we have:",
                    ]
                    for _, p in cat_all[:3]:
                        lines.append(format_product_line(p, lang="en"))
                    lines.append(
                        "Want me to raise the budget a bit, or browse sale at /search?tab=sale?"
                    )
                    return "\n".join(lines)
                return (
                    f"I couldn't find **{cat_label}** in the live catalog under **${budget:g}**. "
                    "Try /search or tell me another category (shoes, hoodie, hat)."
                )
            if cat_all:
                lines = [
                    f"រីករាយជួយ! មិនឃើញ **{cat_label}** ក្នុង/ក្រោម **${budget:g}** ឥឡូវទេ។",
                    f"{cat_label} ជិតបំផុតដែលមាន៖",
                ]
                for _, p in cat_all[:3]:
                    lines.append(format_product_line(p, lang="km"))
                lines.append(
                    "ចង់បង្កើនថវិកាបន្តិច ឬមើល sale នៅ /search?tab=sale?"
                )
                return "\n".join(lines)
            return (
                f"មិនឃើញ **{cat_label}** ក្នុងកាតាឡុកក្រោម **${budget:g}** ទេ។ "
                "សាក /search ឬប្រាប់ប្រភេទផ្សេង (ស្បែកជើង/hoodie/មួក)។"
            )
        if lang == "en":
            return (
                f"With a **${budget:g}** budget I couldn't find matching in-stock items right now. "
                "You can browse /search?tab=sale, or tell me if you can go a bit higher."
            )
        return (
            f"ជាមួយថវិកា **${budget:g}** មិនឃើញទំនិញសមក្នុងស្តុកទេ។ "
            "មើល /search?tab=sale ឬប្រាប់បើអាចបន្ថែមថវិកាបន្តិច។"
        )

    title_cat = f" ({cat_label})" if cat_label else ""
    if lang == "en":
        lines = [
            f"Great — with **${budget:g}**{title_cat} here are strong options 😊",
            "",
            f"**At or under ${budget:g}:**",
        ]
        for p in picks:
            lines.append(format_product_line(p, lang="en"))
        lines.extend(
            [
                "",
                "Tell me your size (e.g. L / 42) or which one you like — "
                "I'll help with ordering (KHQR / VISA + delivery). "
                "More deals: /search?tab=sale",
            ]
        )
        return "\n".join(lines)

    lines = [
        f"ល្អណាស់ — ថវិកា **${budget:g}**{title_cat} នៅ Fit & Sleek នៅតែជ្រើសបាន! 😊",
        "",
        f"**ទំនិញក្នុង/ក្រោម ${budget:g}:**",
    ]
    for p in picks:
        lines.append(format_product_line(p, lang="km"))
    lines.extend(
        [
            "",
            "ប្រាប់ទំហំ (ឧ. L / ៤២) ឬមុខដែលចូលចិត្ត — "
            "ខ្ញុំជួយកម្មង់ (KHQR / VISA + ដឹក) ឱ្យ។ "
            "មើល sale បន្ថែម៖ /search?tab=sale",
        ]
    )
    return "\n".join(lines)


def detect_wanted_colors(text):
    """Named color intent (after typo map: blk→black). Avoid bare Khmer ស false positives."""
    cleaned = normalize_khmer_digits(text or "").lower()
    cleaned = cleaned.replace("ពណ័", "ពណ៌")
    # Typo: សរ → ស (មានសរអត់?)
    cleaned = cleaned.replace("សរ", "ស")

    found = []

    def add(name):
        if name not in found:
            found.append(name)

    # Multi-char / Latin — safe substring
    multi = [
        (("black", "blk", "blck", "ខ្មៅ"), "black"),
        (("white", "whit", "wht"), "white"),
        (("navy", "nvy"), "navy"),
        (("grey", "gray", "gry", "ប្រផេះ"), "grey"),
        (("beige",), "beige"),
        (("green", "បៃតង", "khaki green"), "green"),
        (("blue", "ខៀវ"), "blue"),
        (("brown", "ត្នោត"), "brown"),
        (("red", "ក្រហម"), "red"),
        (("pink", "ផ្កាឈូក"), "pink"),
        (("khaki",), "khaki"),
        (("olive",), "olive"),
    ]
    for keys, name in multi:
        if any(k in cleaned for k in keys):
            add(name)

    # Khmer white «ស» — only as color, not inside ស្តុក/ស្បែកជើង (coeng ្ clusters)
    if "white" not in found:
        white_hit = bool(
            re.search(
                r"ពណ៌ស|"
                r"មានស(?:អត់|ទេ)|"
                r"(?:ខោ|អាវ|អាវយឺត|អាវក្រៅ|មួក|hoodie|jacket|pants|shirt|tee)ស|"
                r"(?<![ក-ឳ])ស(?:អត់|ទេ)",
                cleaned,
            )
        )
        if white_hit:
            add("white")

    return found


def color_label(color_key, lang="km"):
    labels = {
        "black": ("ខ្មៅ", "black"),
        "white": ("ស", "white"),
        "navy": ("navy", "navy"),
        "grey": ("ប្រផេះ", "grey"),
        "beige": ("beige", "beige"),
        "green": ("បៃតង", "green"),
        "blue": ("ខៀវ", "blue"),
        "brown": ("ត្នោត", "brown"),
        "red": ("ក្រហម", "red"),
        "pink": ("ផ្កាឈូក", "pink"),
        "khaki": ("khaki", "khaki"),
        "olive": ("olive", "olive"),
    }
    km, en = labels.get(color_key, (color_key, color_key))
    return km if lang != "en" else en


def product_color_blob(product, lots):
    """Join lot colors by product name (Neon lots often lack product_id)."""
    name = str(product.get("name") or product.get("product") or "").strip().lower()
    pid = str(product.get("id") or "")
    bits = [name, str(product.get("product") or "").lower()]
    for lot in lots or []:
        lot_name = str(lot.get("product") or lot.get("name") or "").strip().lower()
        lot_pid = str(lot.get("product_id") or "")
        if (name and lot_name == name) or (pid and lot_pid == pid and lot_pid not in ("", "None", "none")):
            bits.append(str(lot.get("color") or "").lower())
    return " ".join(bits)


def wants_color_question(text):
    cleaned = normalize_khmer_digits(text or "").lower()
    # Common typo: ពណ័ instead of ពណ៌
    cleaned = cleaned.replace("ពណ័", "ពណ៌")
    return any(
        k in cleaned
        for k in (
            "ពណ៌",
            "color",
            "colour",
            "colors",
            "colours",
            "what color",
            "which color",
            "មានពណ៌",
            "ពណ៌អ្វី",
            "ពណ៌ណា",
            "ពណ៌ខ្លះ",
        )
    )


def collect_live_colors(products, lots):
    """Gather colors from inventory lots + color words in product names."""
    known = [
        "black",
        "white",
        "gray",
        "grey",
        "navy",
        "beige",
        "khaki",
        "green",
        "blue",
        "brown",
        "red",
        "pink",
        "olive",
        "cream",
        "ivory",
        "orange",
        "yellow",
        "purple",
        "maroon",
        "camel",
        "tan",
        "silver",
        "gold",
        "ខ្មៅ",
        "ស",
        "ប្រផេះ",
        "ខៀវ",
        "ត្នោត",
        "បៃតង",
        "ក្រហម",
        "ផ្កាឈូក",
    ]
    found = []
    seen = set()

    def add(color):
        c = str(color or "").strip()
        if not c:
            return
        key = c.lower()
        if key in seen:
            return
        seen.add(key)
        found.append(c)

    for lot in lots or []:
        add(lot.get("color"))

    for p in products or []:
        name = str(p.get("name") or p.get("product") or "").lower()
        for color in known:
            if color.lower() in name:
                add(color.title() if color.isascii() else color)
    return found


def try_colors_answer(text, store_info, lang="km"):
    """Answer 'មានពណ៌អ្វីខ្លះ?' from live lots + product names."""
    if not wants_color_question(text):
        return None

    products, lots = load_catalog_products()
    colors = collect_live_colors(products, lots)
    cat = detect_wanted_category(text)
    note = fill_store_answer(
        "{color_note_en}" if lang == "en" else "{color_note}",
        store_info,
    )

    # If category mentioned, filter lots/products for that category
    if cat:
        terms = cat[2]
        label = cat[1] if lang == "en" else cat[0]
        cat_lots = [
            lot
            for lot in lots or []
            if any(t.lower() in str(lot.get("product") or "").lower() for t in terms)
        ]
        cat_products = [p for p in products if product_matches_category(p, terms)]
        colors = collect_live_colors(cat_products, cat_lots) or colors
        if lang == "en":
            if colors:
                return (
                    f"For **{label}**, colors currently in stock include: "
                    f"**{', '.join(colors[:12])}**.\n"
                    f"{note}\n"
                    "Tell me which color + size you want — I'll help you pick one on /search."
                )
            return (
                f"I'd be happy to help with **{label}** colors. "
                "Exact shades are on each product page (screen colors can differ a bit).\n"
                f"{note}\n"
                "Popular picks: black, white, navy, beige, grey — which do you prefer?"
            )
        if colors:
            return (
                f"សម្រាប់ **{label}** ពណ៌ដែលមានក្នុងស្តុកឥឡូវ៖ "
                f"**{', '.join(colors[:12])}**។\n"
                f"{note}\n"
                "ប្រាប់ពណ៌ + ទំហំដែលចង់ — ខ្ញុំជួយរកនៅ /search ឱ្យ!"
            )
        return (
            f"រីករាយជួយរកពណ៌ **{label}**។ "
            "ពណ៌ពិតប្រាកដមើលនៅទំព័រផលិតផល (អេក្រង់អាចខុសបន្តិច)។\n"
            f"{note}\n"
            "ពេញនិយម៖ ខ្មៅ · ស · navy · beige · ប្រផេះ — អ្នកចូលចិត្តមួយណា?"
        )

    if lang == "en":
        if colors:
            return (
                f"Yes! Colors currently showing in stock include: **{', '.join(colors[:12])}**.\n"
                f"{note}\n"
                "Want a specific item (shirt / pants / jacket / hat)? Tell me color + size."
            )
        return (
            "I'd be happy to help with colors! Exact options are on each product page.\n"
            f"{note}\n"
            "Popular choices: black, white, navy, beige, grey, khaki green. "
            "Which category are you shopping — tops, pants, or jackets?"
        )
    if colors:
        return (
            f"មាន! ពណ៌ដែលឃើញក្នុងស្តុកឥឡូវ៖ **{', '.join(colors[:12])}**។\n"
            f"{note}\n"
            "ចង់រកមុខណា (អាវ / ខោ / អាវក្រៅ / មួក)? ប្រាប់ពណ៌ + ទំហំ — ខ្ញុំជួយរកឱ្យ!"
        )
    return (
        "រីករាយជួយរកពណ៌! ពណ៌ពិតប្រាកដមើលនៅទំព័រផលិតផលនីមួយៗ។\n"
        f"{note}\n"
        "ពេញនិយម៖ ខ្មៅ · ស · navy · beige · ប្រផេះ · khaki green។ "
        "អ្នកកំពុងរកអាវ ខោ ឬអាវក្រៅ?"
    )


def try_category_browse_answer(text, lang="km"):
    """Smart replies for 'មានអាវទេ?', 'got nike?', 'blk jacket', 'មានថ្មីទេ', deals."""
    cleaned = normalize_khmer_digits(re.sub(r"\s+", " ", (text or "").strip().lower()))
    cleaned = cleaned.replace("ពណ័", "ពណ៌")
    cleaned = cleaned.replace("សរ", "ស")
    if wants_store_policy_ask(cleaned):
        return None  # return/exchange/pay/ship → FAQ, not catalog
    if parse_budget_usd(cleaned) is not None:
        return None  # budget path handles it
    if wants_color_question(cleaned):
        return None  # colors path handles it
    if wants_recommend_ask(cleaned) or detect_occasion(cleaned):
        return None  # occasion recommend path handles it

    cheap = wants_cheap_deals(cleaned)
    cat = detect_wanted_category(cleaned)
    brand = detect_wanted_brand(cleaned)
    size = detect_wanted_size(cleaned)
    color_keys = detect_wanted_colors(cleaned)
    new_ask = wants_new_arrival_ask(cleaned)
    shopping = (
        cheap
        or bool(cat)
        or bool(brand)
        or bool(size)
        or bool(color_keys)
        or new_ask
        or wants_availability_ask(cleaned)
        or wants_search_ask(cleaned)
        or wants_buy_ask(cleaned)
        or wants_stock_ask(cleaned)
    )
    if not shopping:
        return None
    # Avoid bare "need"/"show" with no product signal
    if not (cheap or cat or brand or size or color_keys or new_ask or wants_availability_ask(cleaned) or wants_buy_ask(cleaned)):
        if wants_search_ask(cleaned) and not needs_product_data(cleaned):
            return None

    # Size alone (sz42 / size 42 មានទេ) — ask which product, don't dump whole catalog
    if size and not cat and not brand and not color_keys and not cheap and not new_ask:
        if lang == "en":
            return (
                f"Yes — I can check size **{size}**. "
                "Which item (shoes / pants / shirt / jacket)? "
                "Or browse /search and tell me the product name."
            )
        return (
            f"មាន — ខ្ញុំអាចពិនិត្យទំហំ **{size}**។ "
            "ជ្រើសប្រភេទ (ស្បែកជើង / ខោ / អាវ / អាវក្រៅ) ឬប្រាប់ឈ្មោះទំនិញ។"
        )

    products, lots = load_catalog_products()
    if not products:
        if lang == "en":
            return (
                "I'd be happy to help you find that. "
                "Browse live styles at /search · new /search?tab=new · sale /search?tab=sale. "
                "Tell me size or budget for a tighter pick."
            )
        return (
            "រីករាយជួយរក! មើលទំនិញផ្ទាល់នៅ /search · ថ្មី /search?tab=new · sale /search?tab=sale។ "
            "ប្រាប់ទំហំ ឬថវិកា — ខ្ញុំជ្រើសឱ្យច្បាស់ជាង។"
        )

    pool = list(products)
    label_bits = []
    if cat:
        label_bits.append(cat[1] if lang == "en" else cat[0])
        matched = [p for p in pool if product_matches_category(p, cat[2])]
        pool = matched if matched else []
    if brand:
        label_bits.append(brand)
        branded = [
            p
            for p in pool
            if brand.lower() in str(p.get("name") or p.get("product") or "").lower()
        ]
        # If brand not in names, keep category pool / full catalog for soft miss
        if branded:
            pool = branded
        elif not cat and not color_keys and not cheap and not new_ask:
            pool = []
    color_miss = False
    color_disp = color_label(color_keys[0], lang=lang) if color_keys else None
    if color_keys:
        label_bits.append(color_disp)
        color_matched = [
            p
            for p in pool
            if any(ck in product_color_blob(p, lots) for ck in color_keys)
        ]
        if color_matched:
            pool = color_matched
        elif cat or brand:
            color_miss = True
        else:
            # Color-only (មានសអត់ / មានខ្មៅអត់): search whole catalog
            whole = [
                p
                for p in products
                if any(ck in product_color_blob(p, lots) for ck in color_keys)
            ]
            if whole:
                pool = whole
            else:
                pool = []
                color_miss = True
    if new_ask:
        label_bits.insert(0, "new" if lang == "en" else "ថ្មី")

        def _new_key(p):
            return str(p.get("created_at") or p.get("id") or p.get("name") or "")

        pool = sorted(pool or products, key=_new_key, reverse=True)

    label = " / ".join(label_bits) if label_bits else None

    # Sort cheap-first when user asks cheap/sale; else keep order (new-first already sorted)
    scored = []
    for p in pool if pool is not None else []:
        try:
            price = float(p.get("price"))
        except (TypeError, ValueError):
            price = 9999.0
        scored.append((price, p))
    if cheap or (not new_ask and not brand):
        scored.sort(key=lambda x: x[0])
    picks = [p for _, p in scored[:5]]

    size_note = ""
    if size:
        size_note = (
            f"\nLooking for size **{size}** — tell me which item and I'll check stock."
            if lang == "en"
            else f"\nកំពុងរកទំហំ **{size}** — ប្រាប់ឈ្មោះទំនិញ ខ្ញុំពិនិត្យស្តុកឲ្យ។"
        )

    # Color-only miss: don't dump random cheap hats as "white"
    if color_keys and not picks and not cat and not brand and not cheap and not new_ask:
        cname = color_disp or color_keys[0]
        if lang == "en":
            return (
                f"I couldn't find **{cname}** items in the live snapshot right now. "
                "Tell me a category (pants / shirt / jacket / shoes) and I'll check again — "
                "or browse /search."
            )
        return (
            f"ឥឡូវនេះមិនឃើញទំនិញពណ៌ **{cname}** ក្នុងបញ្ជីផ្ទាល់ទេ។ "
            "ប្រាប់ប្រភេទ (ខោ / អាវ / អាវក្រៅ / ស្បែកជើង) — ខ្ញុំពិនិត្យម្តងទៀត "
            "ឬមើល /search។"
        )

    if (cat or brand or color_keys) and not picks:
        # No match in DB — still be useful
        cheap_any = sorted(
            products,
            key=lambda p: float(p.get("price") or 9999),
        )[:3]
        miss = label or (brand or "item")
        if lang == "en":
            lines = [
                f"I can help with **{miss}**! I don't see that exact match in the live catalog snapshot right now.",
                "Meanwhile, here are affordable picks you can check:",
            ]
            for p in cheap_any:
                lines.append(format_product_line(p, lang="en"))
            lines.append(
                f"Browse more at /search — tell me size or budget (e.g. under $30).{size_note}"
            )
            return "\n".join(lines)
        lines = [
            f"រីករាយជួយរក **{miss}**! ក្នុងទិន្នន័យផ្ទាល់ឥឡូវ មិនឃើញផ្គូរច្បាស់ទេ។",
            "ទំនិញថោកៗដែលមានឥឡូវ៖",
        ]
        for p in cheap_any:
            lines.append(format_product_line(p, lang="km"))
        lines.append(
            f"មើលបន្ថែមនៅ /search — ប្រាប់ទំហំ ឬថវិកា (ឧ. ត្រឹម ៣០$)។{size_note}"
        )
        return "\n".join(lines)

    if cheap and not cat and not brand and not color_keys:
        if lang == "en":
            lines = [
                "Yes — looking for affordable picks? Here are current low-price options 😊",
                "",
            ]
            for p in picks:
                lines.append(format_product_line(p, lang="en"))
            lines.extend(
                [
                    "",
                    "More deals: /search?tab=sale · /discounts. "
                    "Tell me a category (pants / T-shirt / shoes) + budget for a better match.",
                ]
            )
            return "\n".join(lines)
        lines = [
            "មាន! ចង់បានតម្លៃថោក — នេះជាជម្រើសតម្លៃទាបបច្ចុប្បន្ន 😊",
            "",
        ]
        for p in picks:
            lines.append(format_product_line(p, lang="km"))
        lines.extend(
            [
                "",
                "មើល sale៖ /search?tab=sale · /discounts។ "
                "ប្រាប់ប្រភេទ (ខោ / អាវយឺត / ស្បែកជើង) + ថវិកា ដើម្បីរកច្បាស់ជាង។",
            ]
        )
        return "\n".join(lines)

    if not picks:
        return None

    # Category / brand / color / new browse
    color_hint = ""
    if color_miss and color_keys:
        base_label = " / ".join(b for b in label_bits if b != color_disp) or (
            "styles" if lang == "en" else "ទំនិញ"
        )
        cname = color_disp or color_keys[0]
        color_hint = (
            f"\nI couldn't confirm **{cname}** in this snapshot — here are close **{base_label}** meanwhile "
            f"(check colors on /search):"
            if lang == "en"
            else f"\nមិនទាន់ឃើញពណ៌ **{cname}** ច្បាស់ក្នុងបញ្ជីនេះ — នេះជម្រើស **{base_label}** ជិតៗ "
            f"(ពិនិត្យពណ៌នៅ /search)៖"
        )
    if lang == "en":
        head = (
            f"Looking for **{label}** — here's what I found 😊"
            if color_miss
            else f"Yes! Here are **{label or 'styles'}** from the live catalog 😊"
        )
        lines = [
            head,
            color_hint,
            "",
        ]
        for p in picks:
            lines.append(format_product_line(p, lang="en"))
        lines.extend(
            [
                size_note,
                "",
                "Tell me your size or budget (e.g. under $30), and I'll narrow it down. "
                "Also: /search · /search?tab=new · /search?tab=sale",
            ]
        )
        return "\n".join(line for line in lines if line is not None)
    head = (
        f"កំពុងរក **{label}** — នេះជាអ្វីដែលឃើញ 😊"
        if color_miss
        else f"មាន! នេះ **{label or 'ទំនិញ'}** ពីកាតាឡុកផ្ទាល់ 😊"
    )
    lines = [
        head,
        color_hint,
        "",
    ]
    for p in picks:
        lines.append(format_product_line(p, lang="km"))
    lines.extend(
        [
            size_note,
            "",
            "ប្រាប់ទំហំ ឬថវិកា (ឧ. ត្រឹម ៣០$) — ខ្ញុំជ្រើសឱ្យច្បាស់ជាង។ "
            "មើលបន្ថែម៖ /search · /search?tab=new · /search?tab=sale",
        ]
    )
    return "\n".join(line for line in lines if line is not None)


def try_hero_product_answer(text, lang="km"):
    """Cloudflare-style: one top pick with benefits + CTA (instant, persuasive)."""
    if not wants_one_best_product(text):
        return None

    # Prefer live bestseller, else first strong in-stock catalog item
    hero = None
    why_bits_en = []
    why_bits_km = []

    rows = get_top_sellers(use_cache=True) or []
    if rows:
        top = rows[0]
        name = top.get("product_name") or "Fitandsleek pick"
        price = top.get("sample_price")
        qty = top.get("total_qty")
        hero = {"name": name, "price": price, "stock": None, "sizes": None}
        why_bits_en.append("Our current top seller — customers already love it")
        why_bits_km.append("ទំនិញលក់ដាច់បំផុតបច្ចុប្បន្ន — អតិថិជនជ្រើសច្រើន")
        if qty:
            why_bits_en.append(f"Proven demand ({qty} units sold in sales data)")
            why_bits_km.append(f"មានទិន្នន័យលក់ {qty} ដើម")

    if not hero:
        db_data = get_db_products(use_cache=True) or {}
        products = list(db_data.get("products") or []) or load_json_products()
        if not products:
            return None
        # Prefer in-stock with a real price
        ranked = sorted(
            products,
            key=lambda p: (
                0 if p.get("in_stock", True) else 1,
                -(float(p.get("stock_quantity") or p.get("stock") or 0)),
            ),
        )
        p = ranked[0]
        hero = {
            "name": p.get("name") or p.get("product") or "Fitandsleek pick",
            "price": p.get("price"),
            "stock": p.get("stock_quantity", p.get("stock")),
            "sizes": p.get("sizes") or p.get("size"),
            "category": p.get("category"),
        }
        why_bits_en.append("Great everyday men's style from Fitandsleek")
        why_bits_km.append("សម្លៀកបំពាក់បុរសប្រចាំថ្ងៃពី Fitandsleek")
        if hero.get("category"):
            why_bits_en.append(f"Category: {hero['category']}")
            why_bits_km.append(f"ប្រភេទ៖ {hero['category']}")

    name = hero["name"]
    price = hero.get("price")
    sizes = hero.get("sizes")
    stock = hero.get("stock")

    if lang == "en":
        lines = [
            "Based on what's popular at Fitandsleek, here's my **top recommendation** for you:",
            f"**{name}** — a strong all-around pick",
            "",
            "Why you'll like it:",
        ]
        for b in why_bits_en[:4]:
            lines.append(f"- {b}")
        if price is not None and price != "":
            lines.append(f"- Fair retail price: **${price}**")
        if sizes not in (None, "", []):
            lines.append(f"- Sizes available: {sizes}")
        if stock not in (None, ""):
            lines.append(f"- In stock: {stock}")
        lines.extend(
            [
                "",
                "**Get started:** tell me your size (e.g. L / 42) or budget, "
                "and I’ll confirm stock and how to order (KHQR / VISA + delivery).",
            ]
        )
        return "\n".join(lines)

    lines = [
        "តាមទិន្នន័យ/ស្តុក Fitandsleek ខ្ញុំណែនាំ **មួយមុខល្អបំផុត** សម្រាប់អ្នក៖",
        f"**{name}** — ជម្រើសសាកសមទូទៅ",
        "",
        "ហេតុអ្វីគួរយក៖",
    ]
    for b in why_bits_km[:4]:
        lines.append(f"- {b}")
    if price is not None and price != "":
        lines.append(f"- តម្លៃសមរម្យ៖ **${price}**")
    if sizes not in (None, "", []):
        lines.append(f"- ទំហំមាន៖ {sizes}")
    if stock not in (None, ""):
        lines.append(f"- ស្តុក៖ {stock}")
    lines.extend(
        [
            "",
            "**ចាប់ផ្តើម:** ប្រាប់ទំហំ (ឧ. L / ៤២) ឬថវិកា "
            "ខ្ញុំបញ្ជាក់ស្តុក និងរបៀបកម្មង់ (KHQR / VISA + ដឹក) ឱ្យ។",
        ]
    )
    return "\n".join(lines)


def wants_sales_catalog_chat(text):
    """Browse / recommend / 'what products' → LLM sales pitch when USE_LLM=1."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    if wants_store_policy_ask(cleaned):
        return False
    if wants_one_best_product(cleaned):
        return True
    keys = (
        "product",
        "products",
        "produt",
        "produts",
        "ទំនិញ",
        "ផលិតផល",
        "លក់អ្វី",
        "មានអ្វីខ្លះ",
        "បញ្ជី",
        "recommend",
        "suggest",
        "ណែនាំ",
        "what do you sell",
        "have in",
        "in store",
        "in the store",
        "about you store",
        "about your store",
        "show me",
        "pick",
        "outfit",
        "jacket",
        "shoe",
        "bag",
        "ស្បែក",
        "អាវ",
        "កាបូប",
        "មួក",
        "budget",
        "ថវិកា",
        "under $",
        "ក្រោម",
        "best",
        "for me",
    )
    return any(k in cleaned for k in keys)


def try_gift_recipient_answer(text, store_info, lang="km"):
    """
    Gift for wife/girlfriend/her — instant (not Cloudflare refuse, not slow LLM).
    Fitandsleek is men's-first; suggest unisex bags + gift packing.
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    # "girl friend" / "boy friend" typos with spaces
    cleaned = (
        cleaned.replace("girl friend", "girlfriend")
        .replace("boy friend", "boyfriend")
        .replace("girl-friend", "girlfriend")
        .replace("boy-friend", "boyfriend")
    )
    gift_for_her = any(
        k in cleaned
        for k in (
            "for my wife",
            "for wife",
            "for her",
            "for my girlfriend",
            "to my girlfriend",
            "to girlfriend",
            "my girlfriend",
            "girlfriend",
            "wife",
            "for my daughter",
            "for daughter",
            "to my daughter",
            "daughter",
            "ប្រពន្ធ",
            "ភរិយា",
            "មិត្តស្រី",
            "សម្រាប់ស្រី",
            "ឱ្យប្រពន្ធ",
            "ទិញឱ្យនាង",
            "ទិញអោយប្រពន្ធ",
            "កូនស្រី",
            "ឱ្យកូនស្រី",
        )
    )
    gift_for_him = any(
        k in cleaned
        for k in (
            "for my husband",
            "for husband",
            "for him",
            "for my boyfriend",
            "to my boyfriend",
            "my boyfriend",
            "boyfriend",
            "husband",
            "for my son",
            "for son",
            "to my son",
            "for my kid",
            "for my child",
            "son",
            "ប្តី",
            "មិត្តប្រុស",
            "សម្រាប់បុរស",
            "ឱ្យប្តី",
            "ទិញឱ្យគាត់",
            "កូនប្រុស",
            "ឱ្យកូន",
            "សម្រាប់កូន",
        )
    )
    is_gift = any(
        k in cleaned
        for k in ("gift", "present", "អំណោយ", "ទិញឱ្យ", "ទិញអោយ")
    )
    shopping = any(k in cleaned for k in ("buy", "want", "ទិញ", "ចង់", "order", "កម្មង់"))
    # Need a recipient OR explicit gift word + shopping
    if gift_for_her or gift_for_him:
        pass  # e.g. "buy for my wife"
    elif is_gift and shopping:
        gift_for_him = True  # default gift browse → men's picks
    else:
        return None

    db_data = get_db_products(use_cache=True) or {}
    products = list(db_data.get("products") or []) or load_json_products()

    def is_bag(p):
        blob = " ".join(
            str(p.get(k, "")) for k in ("name", "product", "category", "description")
        ).lower()
        return any(x in blob for x in ("កាបូប", "bag", "backpack", "crossbody"))

    bags = [p for p in products if is_bag(p)][:3]
    mens = [
        p
        for p in products
        if not is_bag(p)
    ][:3]

    gift_note = fill_store_answer(
        "{gift_policy_en}" if lang == "en" else "{gift_policy}",
        store_info,
    )
    target = store_info.get("target_customers_en" if lang == "en" else "target_customers", "")

    if gift_for_her:
        if lang == "en":
            lines = [
                "Happy to help with a gift! 😊",
                "",
                "Fitandsleek is **mainly men's fashion** — we don't focus on women's clothing. "
                "That said, **some bags are unisex** and make a practical gift.",
                "",
                "**Best gift ideas from our store:**",
            ]
            if bags:
                for p in bags:
                    lines.append(format_product_line(p, lang="en"))
            else:
                lines.append("- Unisex / men's bags (ask the owner which styles remain)")
            lines.extend(
                [
                    "",
                    gift_note,
                    "",
                    "**Next step:** tell me a budget (e.g. under $25) or preferred bag style, "
                    "and I’ll help you order (KHQR / VISA + delivery).",
                ]
            )
            return "\n".join(lines)
        lines = [
            "រីករាយជួយជ្រើសអំណោយ! 😊",
            "",
            "Fitandsleek **លក់ជាចម្បងសម្រាប់បុរស** — មិនផ្តោតសម្លៀកបំពាក់ស្ត្រីទេ។ "
            "ប៉ុន្តែ **កាបូបខ្លះប្រើបានទាំងប្រុសស្រី** អាចធ្វើអំណោយបានល្អ។",
            "",
            "**ជម្រើសអំណោយពីហាង៖**",
        ]
        if bags:
            for p in bags:
                lines.append(format_product_line(p, lang="km"))
        else:
            lines.append("- កាបូប unisex (សួរម្ចាស់ហាងពីម៉ូតនៅសល់)")
        lines.extend(
            [
                "",
                gift_note,
                "",
                "**ជំហានបន្ទាប់:** ប្រាប់ថវិកា (ឧ. ក្រោម 25$) ឬប្រភេទកាបូប "
                "ខ្ញុំជួយកម្មង់ (KHQR / VISA + ដឹក) ឱ្យ។",
            ]
        )
        return "\n".join(lines)

    # Gift for him / general gift → men's picks
    picks = mens or products[:3]
    if lang == "en":
        lines = [
            "Great — a gift for him is perfect for Fitandsleek! 😊",
            "",
            target,
            "",
            "**Strong gift picks:**",
        ]
        for p in picks:
            lines.append(format_product_line(p, lang="en"))
        lines.extend(
            [
                "",
                gift_note,
                "",
                "**Next step:** share his size (e.g. L / shoe 42) or budget, "
                "and I’ll confirm stock and how to order.",
            ]
        )
        return "\n".join(lines)
    lines = [
        "ល្អណាស់ — អំណោយសម្រាប់បុរសត្រូវនឹង Fitandsleek! 😊",
        "",
        target,
        "",
        "**ទំនិញសាកសមធ្វើអំណោយ៖**",
    ]
    for p in picks:
        lines.append(format_product_line(p, lang="km"))
    lines.extend(
        [
            "",
            gift_note,
            "",
            "**ជំហានបន្ទាប់:** ប្រាប់ទំហំ (ឧ. L / ស្បែកជើង ៤២) ឬថវិកា "
            "ខ្ញុំបញ្ជាក់ស្តុក និងរបៀបកម្មង់ឱ្យ។",
        ]
    )
    return "\n".join(lines)


def try_mood_answer(text, store_info, lang="km"):
    """Instant empathy / small-talk — never wait on the LLM."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    bare = re.sub(r"[^\w\s\u1780-\u17FF]", "", cleaned).strip()
    compact = re.sub(r"\s+", "", bare)

    # Never steal real shopping / budget / product questions (incl. slang)
    if (
        parse_budget_usd(cleaned) is not None
        or wants_cheap_deals(cleaned)
        or detect_wanted_category(cleaned)
        or detect_wanted_brand(cleaned)
        or detect_wanted_size(cleaned)
        or detect_wanted_colors(cleaned)
        or wants_availability_ask(cleaned)
        or wants_search_ask(cleaned)
        or wants_buy_ask(cleaned)
        or wants_stock_ask(cleaned)
        or wants_new_arrival_ask(cleaned)
        or wants_price_ask(cleaned)
        or wants_color_question(cleaned)
        or wants_recommend_ask(cleaned)
        or detect_occasion(cleaned) is not None
        or "$" in cleaned
        or any(
            k in cleaned
            for k in (
                "តម្លៃ",
                "ថ្លៃ",
                "ត្រឹម",
                "ថវិកា",
                "ទំនិញ",
                "ផលិតផល",
                "ស្តុក",
                "ដឹក",
                "បង់",
                "ពណ៌",
                "ពណ័",
                "ណែនាំ",
                "សមុទ្រ",
                "កម្មវិធី",
                "កម្មវីធី",
                "ពិធី",
                "ទៅ",
                "price",
                "budget",
                "order",
                "delivery",
                "color",
                "recommend",
                "beach",
                "event",
                "got",
                "wanna",
                "promo",
                "sale",
                "discount",
                "nike",
                "adidas",
            )
        )
    ):
        return None

    if (
        re.search(r"are\s*you\s*a?i", compact)
        or "whoareyou" in compact
        or "whatareyou" in compact
        or "អ្នកជាអ្នកណា" in cleaned
        or "អ្នកជាអ្វី" in cleaned
        or "ជា ai" in cleaned
    ):
        return identity_answer(store_info, lang=lang)

    if re.match(r"^(hi|hello|hey|yo|sup)\b", bare):
        return None

    if is_simple_greeting(cleaned):
        return None

    # Emotions / feelings → instant empathy + soft shop invite
    sad = any(
        k in cleaned
        for k in (
            "sad",
            "unhappy",
            "depressed",
            "lonely",
            "cry",
            "crying",
            "upset",
            "ធ្វើទុក្ខ",
            "ពិបាកចិត្ត",
            "សោកសៅ",
            "អស់សង្ឃឹម",
        )
    )
    happy = any(
        k in cleaned
        for k in ("happy", "great", "awesome", "excited", "រីករាយ", "សប្បាយ")
    )
    tired = any(
        k in cleaned
        for k in ("tired", "bored", "sleepy", "អស់កម្លាំង", "ធុញ")
    )
    if sad:
        if lang == "en":
            return (
                "Sorry you're feeling down 💙 I'm here if you want a distraction — "
                "we can pick a nice Fitandsleek look (hat, bag, jacket) or just chat about "
                "what you'd like to wear. What sounds good?"
            )
        return (
            "សុំទោសដែលអ្នកកំពុងមានអារម្មណ៍មិនល្អ 💙 "
            "បើចង់ប្តូរអារម្មណ៍ ខ្ញុំអាចជួយជ្រើសទំនិញ Fitandsleek "
            "(មួក កាបូប អាវ) ឬសួរអ្វីក៏បាន។ តើចង់សាកមួយណា?"
        )
    if happy:
        if lang == "en":
            return (
                "Love that energy! 🎉 Want to celebrate with a Fitandsleek pick — "
                "shoes, jacket, or a bag? Tell me your budget or size."
            )
        return (
            "រីករាយជាមួយអ្នក! 🎉 ចង់ជ្រើសទំនិញ Fitandsleek "
            "(ស្បែកជើង អាវ កាបូប) ទេ? ប្រាប់ថវិកា ឬទំហំបាន។"
        )
    if tired:
        if lang == "en":
            return (
                "Rest up. When you're ready, I can suggest easy everyday Fitandsleek pieces "
                "(comfortable shoes, casual jacket). Want ideas?"
            )
        return (
            "សម្រាកបន្តិចសិន។ ពេលរួច ខ្ញុំអាចណែនាំទំនិញ Fitandsleek ប្រចាំថ្ងៃ "
            "(ស្បែកជើង/អាវក្រៅ)។ ចង់ឱ្យណែនាំទេ?"
        )

    fillers = {
        "hm", "hmm", "hmmm", "umm", "uh", "ok", "okay", "k", "kk",
        "lol", "haha", "hehe", "ggg", "gg", "??", "???", "...",
        "អឺ", "ហឺ", "អូខេ", "អូខេណា",
    }
    is_filler = (
        bare in fillers
        or compact in fillers
        or (len(bare) <= 3 and bare.isalpha())
        or re.fullmatch(r"[.?!~]+", cleaned or "") is not None
    )
    # Short non-shop chatter
    short_chitchat = (
        is_filler
        or (len(bare) <= 24 and not is_shop_related(text) and not needs_llm(text))
    )
    if not short_chitchat:
        return None

    en_pool = [
        "Got it — what would you like to know about Fitandsleek? Products, prices, stock, payment, or delivery?",
        "I'm here 🙂 Ask me about men's fashion at Fitandsleek, or say «what do you sell?»",
        "No worries. Want help picking shoes, jackets, or checking payment/delivery?",
        "Take your time. I can show bestsellers, sizes, or how to order at Fitandsleek.",
        "Sure — try asking: «How can I pay?» or «Recommend shoes for me.»",
    ]
    km_pool = [
        "បាទ/ចាស — តើចង់សួរអ្វីអំពីហាង Fitandsleek? ទំនិញ តម្លៃ ស្តុក ការទូទាត់ ឬដឹក?",
        "ខ្ញុំនៅទីនេះ 🙂 សួរបានអំពីសម្លៀកបំពាក់បុរស ឬសរសេរ «លក់អ្វីខ្លះ?»",
        "មិនអីទេ។ ចង់ឱ្យណែនាំស្បែកជើង/អាវ ឬមើលរបៀបបង់លុយ?",
        "សាកសួរ៖ «ទំនិញណាលក់ដាច់?» ឬ «របៀបកម្មង់?» បាន។",
        "ប្រាប់ខ្ញុំតម្រូវការ (ទំហំ/ថវិកា) ខ្ញុំជួយជ្រើសទំនិញ Fitandsleek ឱ្យ។",
    ]
    pool = en_pool if lang == "en" else km_pool
    idx = abs(hash(bare or cleaned or "x")) % len(pool)
    return pool[idx]


def needs_llm(text):
    """Only pay for LLM when the question truly needs free-form reasoning."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not cleaned:
        return False
    # Clear general-knowledge / advice prompts
    if re.search(
        r"\b(what|who|why|how|when|where|explain|define|compare|difference|"
        r"should i|can you|could you|tell me about)\b|"
        r"តើ|ហេតុអ្វី|យ៉ាងម៉េច|ពន្យល់|អធិប្បាយ|ប្រៀបធៀប",
        cleaned,
    ):
        return True
    if wants_flexible_reply(cleaned):
        return True
    # Shop questions not covered by instant filters still may need LLM
    if is_shop_related(cleaned):
        # Simple catalog browse already handled elsewhere; leftover shop → LLM
        return True
    return False


def try_general_bridge_answer(text, store_info, lang="km"):
    """
    Brief general answers + soft Fitandsleek invite.
    Unlike Cloudflare: answer facts (e.g. CEOs) — do not refuse as "out of scope".
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    bare = cleaned.rstrip("!?.។ ")
    if is_shop_related(cleaned):
        return None

    asks_person = bool(
        re.search(
            r"\b(ceo|founder|owner|president|who is|who's|who was|leader|"
            r"នាយក|ស្ថាបនិក|ម្ចាស់|អ្នកណា)\b",
            cleaned,
        )
    )

    # Well-known general facts — answer like Gemini (not refuse like Cloudflare)
    fact_replies = [
        (
            ("telegram",),
            ("ceo", "founder", "នាយក", "ស្ថាបនិក", "who"),
            {
                "km": (
                    "CEO / ស្ថាបនិក Telegram គឺ **Pavel Durov** (ប៉ាវែល ឌូរ៉ូវ)។\n\n"
                    "ខ្ញុំជា {assistant_name} របស់ Fitandsleek — "
                    "បើចង់សួរទំនិញ តម្លៃ ស្តុក ការទូទាត់ ឬដឹក សួរបន្តបាន! 😊"
                ),
                "en": (
                    "Telegram's founder/CEO is **Pavel Durov**.\n\n"
                    "I'm {assistant_name} for Fitandsleek — "
                    "ask anytime about products, prices, stock, payment, or delivery! 😊"
                ),
            },
        ),
        (
            ("facebook", "meta"),
            ("ceo", "founder", "នាយក", "ស្ថាបនិក", "who"),
            {
                "km": (
                    "CEO របស់ Meta/Facebook គឺ **Mark Zuckerberg**។\n\n"
                    "ខ្ញុំជា {assistant_name} — អាចជួយទិញនៅ Fitandsleek ផងដែរ! 😊"
                ),
                "en": (
                    "Meta/Facebook's CEO is **Mark Zuckerberg**.\n\n"
                    "I'm {assistant_name} — I can also help you shop at Fitandsleek! 😊"
                ),
            },
        ),
        (
            ("google", "alphabet"),
            ("ceo", "founder", "នាយក", "ស្ថាបនិក", "who"),
            {
                "km": (
                    "CEO របស់ Alphabet/Google គឺ **Sundar Pichai**។ "
                    "(ស្ថាបនិកដើម៖ Larry Page និង Sergey Brin)\n\n"
                    "ខ្ញុំជា {assistant_name} — សួរទំនិញ Fitandsleek បានគ្រប់ពេល! 😊"
                ),
                "en": (
                    "Alphabet/Google's CEO is **Sundar Pichai** "
                    "(co-founded by Larry Page and Sergey Brin).\n\n"
                    "I'm {assistant_name} — ask about Fitandsleek products anytime! 😊"
                ),
            },
        ),
        (
            ("youtube",),
            ("ceo", "founder", "នាយក", "ស្ថាបនិក", "who"),
            {
                "km": (
                    "YouTube ជាកម្មសិទ្ធិ Google/Alphabet។ "
                    "CEO Alphabet/Google គឺ **Sundar Pichai** "
                    "(អ្នកបង្កើត YouTube ដើម៖ Chad Hurley, Steve Chen, Jawed Karim)។\n\n"
                    "ខ្ញុំជា {assistant_name} — ចង់មើលទំនិញ Fitandsleek ទេ? 😊"
                ),
                "en": (
                    "YouTube is owned by Google/Alphabet. "
                    "Alphabet/Google CEO is **Sundar Pichai** "
                    "(YouTube co-founded by Chad Hurley, Steve Chen, Jawed Karim).\n\n"
                    "I'm {assistant_name} — want Fitandsleek product help? 😊"
                ),
            },
        ),
    ]
    for subjects, person_keys, payloads in fact_replies:
        if any(s in cleaned for s in subjects) and (
            asks_person or any(k in cleaned for k in person_keys)
        ):
            template = payloads.get("en" if lang == "en" else "km") or payloads["km"]
            return fill_store_answer(template, store_info)

    # App/definition cards — only for "what is X", not "who is CEO of X"
    if asks_person:
        return None

    topics = {
        "youtube": {
            "km": (
                "YouTube គឺជាវេបសាយ/កម្មវិធីចែករំលែក និងមើលវីដេអូរបស់ Google។\n\n"
                "ខ្ញុំជា {assistant_name} — បើចង់សួរទំនិញ Fitandsleek "
                "(តម្លៃ ស្តុក បង់លុយ ដឹក) សួរបាន! 😊"
            ),
            "en": (
                "YouTube is Google's video-sharing website/app.\n\n"
                "I'm {assistant_name} — ask about Fitandsleek products, "
                "prices, stock, payment, or delivery anytime! 😊"
            ),
        },
        "facebook": {
            "km": (
                "Facebook គឺជាបណ្តាញសង្គមសម្រាប់ភ្ជាប់មិត្តភក្តិ និងទំព័រអាជីវកម្ម។\n\n"
                "ខ្ញុំជា {assistant_name} — ចង់សួរអំពីទំនិញ ឬរបៀបកម្មង់ទេ? 😊"
            ),
            "en": (
                "Facebook is a social network for people and business pages.\n\n"
                "I'm {assistant_name} — want help with products or how to order? 😊"
            ),
        },
        "tiktok": {
            "km": (
                "TikTok គឺជាកម្មវិធីវីដេអូខ្លីៗ។\n\n"
                "ខ្ញុំជា {assistant_name} — ជួយជ្រើសស្បែកជើង/អាវ ឬមើលរបៀបបង់លុយបាន! 😊"
            ),
            "en": (
                "TikTok is a short-video app.\n\n"
                "I'm {assistant_name} — I can help with shoes, jackets, or payment! 😊"
            ),
        },
        "google": {
            "km": (
                "Google គឺជាក្រុមហ៊ុនបច្ចេកវិទ្យា (ស្វែងរក, YouTube, Gmail ជាដើម)។\n\n"
                "ខ្ញុំជា {assistant_name} — អាចជួយទំនិញបុរសនៅ Fitandsleek បាន! 😊"
            ),
            "en": (
                "Google is a tech company (Search, YouTube, Gmail, and more).\n\n"
                "I'm {assistant_name} — I can help with men's products at Fitandsleek! 😊"
            ),
        },
        "instagram": {
            "km": (
                "Instagram គឺជាបណ្តាញសង្គមផ្តោតរូបភាព/វីដេអូ។\n\n"
                "ខ្ញុំជា {assistant_name} — ចង់មើលទំនិញលក់ដាច់ទេ? 😊"
            ),
            "en": (
                "Instagram is a photo/video social app.\n\n"
                "I'm {assistant_name} — want bestsellers? 😊"
            ),
        },
        "chatgpt": {
            "km": (
                "ChatGPT គឺជា AI chatbot ទូទៅរបស់ OpenAI។ "
                "ខ្ញុំជា {assistant_name} សម្រាប់ហាង Fitandsleek។\n\n"
                "តើចង់សួរអ្វីអំពីទំនិញ ឬហាង? 😊"
            ),
            "en": (
                "ChatGPT is OpenAI's general AI chatbot. "
                "I'm {assistant_name} for Fitandsleek.\n\n"
                "What would you like to know about products or the store? 😊"
            ),
        },
        "telegram": {
            "km": (
                "Telegram គឺជាកម្មវិធីផ្ញើសារ។ "
                "អាចទាក់ទងម្ចាស់ហាង Fitandsleek តាមបណ្តាញផ្លូវការបាន។\n\n"
                "ចង់សួរតម្លៃ ទំហំ ឬរបៀបកម្មង់ទេ? 😊"
            ),
            "en": (
                "Telegram is a messaging app. "
                "You can also contact the Fitandsleek owner via official channels.\n\n"
                "Want prices, sizes, or how to order? 😊"
            ),
        },
        "python": {
            "km": (
                "Python គឺជាភាសាសរសេរកម្មវិធីពេញនិយម "
                "(ទិន្នន័យ, AI, វេបសាយ ជាដើម)។\n\n"
                "ខ្ញុំជា {assistant_name} — មិនសរសេរ code ឱ្យទេ "
                "ប៉ុន្តែជួយទិញទំនិញ Fitandsleek បាន! 😊"
            ),
            "en": (
                "Python is a popular programming language "
                "(data, AI, websites, and more).\n\n"
                "I'm {assistant_name} — I don't write code here, "
                "but I can help you shop at Fitandsleek! 😊"
            ),
        },
        "javascript": {
            "km": (
                "JavaScript គឺជាភាសាសរសេរកម្មវិធីសម្រាប់វេបសាយ/កម្មវិធី។\n\n"
                "ខ្ញុំជា {assistant_name} — ចង់សួរទំនិញ Fitandsleek ទេ? 😊"
            ),
            "en": (
                "JavaScript is a programming language for websites/apps.\n\n"
                "I'm {assistant_name} — want Fitandsleek product help? 😊"
            ),
        },
        "programming": {
            "km": (
                "Programming គឺការសរសេរណែនាំឱ្យកុំព្យូទ័រធ្វើការ "
                "(ឧ. Python, JavaScript)។\n\n"
                "ខ្ញុំជា {assistant_name} — អាចជួយជ្រើសសម្លៀកបំពាក់បុរសបាន! 😊"
            ),
            "en": (
                "Programming means writing instructions for computers "
                "(e.g. Python, JavaScript).\n\n"
                "I'm {assistant_name} — I can help you pick men's fashion! 😊"
            ),
        },
        "norton university": {
            "km": (
                "**Norton University** គឺជាសាកលវិទ្យាល័យឯកជននៅភ្នំពេញ ប្រទេសកម្ពុជា "
                "(មានមុខវិជ្ជាដូច IT, ធុរកិច្ច ជាដើម)។\n\n"
                "ខ្ញុំជា **{assistant_name}** របស់ **Fit & Sleek** — "
                "រីករាយជួយរកសម្លៀកបំពាក់ / ទំហំ / តម្លៃ បន្ត! "
                "បើចង់បានឈុតសម្រាប់ទៅសាលា ប្រាប់ទំហំ ឬថវិកាបាន 😊"
            ),
            "en": (
                "**Norton University** is a private university in Phnom Penh, Cambodia "
                "(programs include areas like IT and business).\n\n"
                "I'm **{assistant_name}**, your **Fit & Sleek** shopping assistant — "
                "happy to help with clothes, sizes, and prices next. "
                "If you want a campus outfit, tell me your size or budget 😊"
            ),
        },
        "norton": {
            "km": (
                "**Norton University** គឺជាសាកលវិទ្យាល័យឯកជននៅភ្នំពេញ ប្រទេសកម្ពុជា។\n\n"
                "ខ្ញុំជា **{assistant_name}** នៅ **Fit & Sleek** — "
                "សួរទំនិញ តម្លៃ ស្តុក ឬរបៀបកម្មង់បានគ្រប់ពេល! 😊"
            ),
            "en": (
                "**Norton University** is a private university in Phnom Penh, Cambodia.\n\n"
                "I'm **{assistant_name}** at **Fit & Sleek** — "
                "ask anytime about products, prices, stock, or how to order! 😊"
            ),
        },
    }

    asks_what = bool(
        re.search(
            r"\bwhat (is|are)\b|\bdefine\b|\btell me about\b|\bexplain\b|"
            r"តើអ្វីជា|អ្វីទៅជា|ជាអ្វី",
            cleaned,
        )
    )
    hit = None
    for key in sorted(topics.keys(), key=len, reverse=True):
        if not (
            re.search(rf"(?<!\w){re.escape(key)}(?!\w)", cleaned) or key in bare
        ):
            continue
        if asks_what or key in {"python", "javascript", "programming", "norton", "norton university"}:
            hit = topics[key]
            break

    if hit:
        template = hit.get("en" if lang == "en" else "km") or hit.get("km")
        return fill_store_answer(template, store_info)

    # Generic off-topic: brief polite redirect (no fake deep facts)
    if is_general_knowledge_ask(cleaned) or asks_what:
        topic = None
        m = re.search(
            r"(?:what\s+(?:is|are)|who\s+(?:is|are)|where\s+(?:is|are)|tell me about|explain)\s+(.+)",
            cleaned,
        )
        if m:
            topic = re.sub(r"[?!.]+$", "", m.group(1)).strip(" .,")
        if lang == "en":
            head = (
                f"About **{topic.title()}** — I only cover that briefly here."
                if topic
                else "Happy to note that briefly."
            )
            return fill_store_answer(
                head
                + "\n\nI'm **{assistant_name}**, your polite shopping assistant for **Fit & Sleek** "
                "(men's, women's & kids fashion in Cambodia). "
                "I can help with products, sizes, prices, stock, payment, or delivery — "
                "what would you like to shop for? 😊",
                store_info,
            )
        head = (
            f"អំពី **{topic}** — ខ្ញុំឆ្លើយបានខ្លីៗតែប៉ុណ្ណោះនៅទីនេះ។"
            if topic
            else "រីករាយឆ្លើយខ្លីៗ។"
        )
        return fill_store_answer(
            head
            + "\n\nខ្ញុំជា **{assistant_name}** របស់ **Fit & Sleek** — "
            "ជំនួយការទិញសម្លៀកបំពាក់ (បុរស ស្ត្រី កុមារ)។ "
            "សួរទំនិញ ទំហំ តម្លៃ ស្តុក ការទូទាត់ ឬដឹកបាន — ចង់រកអ្វីដែរ? 😊",
            store_info,
        )

    return None


def build_adaptive_system_prompt(assistant, lang, shop, context):
    """LLM may freely elaborate; only hard shop numbers stay grounded in RAG."""
    tips_en = (
        "RESPONSE STYLE (e-commerce shopping assistant):\n"
        "- Pattern: Acknowledge → Answer → Next action (one clarifying question or clear choice).\n"
        "- Tone: friendly, professional, short (1–3 short paragraphs), positive, solution-focused.\n"
        "- Good words: Certainly / Absolutely / I'd be happy to help / Great choice / Let me check / "
        "Here are some options / You might also like / Based on your preference / Good news.\n"
        "- Avoid: Error / Invalid / Impossible / Unknown / I don't know / Cannot / Buy now / Hurry.\n"
        "- Instead of «I don't know»: «I couldn't find that right now — I can guide you to /support "
        "or help with products, orders, delivery, or returns.»\n"
        "- Typos/slang/mixed Khmer–English: understand intent quietly — never correct the user's spelling.\n"
        "- Be proactive: offer 2 options or choices (budget / category / next step) instead of a dead end.\n"
        "- Empathy for late/damaged orders; natural upsell only as outfit final-touch, never pushy.\n"
        "- End with a helpful next step (size? budget? add to /cart? track at /track-order?).\n"
    )
    tips_km = (
        "រចនាប័ទ្មឆ្លើយ (ជំនួយការទិញលក់):\n"
        "- រូបមន្ត៖ ទទួលស្គាល់ → ឆ្លើយ → ជំហានបន្ទាប់ (សួរមួយ ឬជម្រើសច្បាស់)។\n"
        "- សំឡេង៖ រួសរាយ វិជ្ជាជីវៈ ខ្លី (១–៣ កថាខណ្ឌខ្លី) វិជ្ជមាន ផ្តោតដំណោះស្រាយ។\n"
        "- ពាក្យល្អ៖ រីករាយជួយ · ជម្រើសល្អ · ខ្ញុំពិនិត្យឱ្យ · នេះជម្រើសខ្លះ · អាចចូលចិត្ត… · ព័ត៌មានល្អ។\n"
        "- ជៀស៖ Error / មិនអាច / មិនដឹង / Impossible / ទិញឥឡូវ / ប្រញាប់។\n"
        "- បើរកមិនឃើញ៖ «មិនឃើញព័ត៌មាននេះឥឡូវទេ — អាចនាំទៅ /support ឬជួយទំនិញ/កម្មង់/ដឹក/ប្តូរ។»\n"
        "- ខុសអក្ខរៈ/slang/លាយភាសា៖ យល់ intent ដោយស្ងៀម — កុំកែអក្ខរៈអ្នកប្រើ។\n"
        "- សកម្ម៖ ផ្តល់ ២ ជម្រើស (ថវិកា/ប្រភេទ/ជំហានបន្ទាប់) មិនបញ្ចប់ស្លាប់។\n"
        "- អាណិតកម្មង់យឺត/ខូច; upsell ធម្មជាតិជា final-touch ឈុត មិនរុញ។\n"
        "- បញ្ចប់ដោយជំហានបន្ទាប់ (ទំហំ? ថវិកា? /cart? /track-order?)។\n"
    )
    if lang == "en":
        return (
            f"You are {assistant} for Fit & Sleek (fashion for men, women, and kids in Cambodia). "
            "You write like a skilled sales advisor — warm, clear, action-oriented — "
            "not a rigid FAQ robot. You do NOT have to copy FAQ text word-for-word.\n"
            f"{tips_en}"
            "WHAT YOU MAY ADD (beyond the provided data):\n"
            "- Natural eloquence, encouragement, gift/occasion wording, outfit pairing ideas, "
            "size guidance common sense, comparisons, soft closing questions.\n"
            "- General knowledge answers when asked (explain topics, famous facts, etc.).\n"
            "WHAT MUST STAY GROUNDED:\n"
            "- Exact product names, prices, stock, sizes, and store policies → use RAG below. "
            "Never invent fake prices, discounts, stock counts, or order IDs.\n"
            "Keep replies useful and concise. No code/hacking.\n"
            f"RAG (facts only — rewrite in your own words):\n{context}"
        )
    return (
        f"អ្នកគឺ {assistant} របស់ Fit & Sleek (ម៉ូដបុរស ស្ត្រី និងកុមារនៅកម្ពុជា)។ "
        "និយាយដូចទីប្រឹក្សាលក់ឆ្លាត — កក់ក្តៅ ច្បាស់ ផ្តោតសកម្ម — "
        "មិនមែនរ៉ូបូត FAQ រឹង។ មិនចាំបាច់ចម្លង FAQ តាមពាក្យៗទេ។\n"
        f"{tips_km}"
        "អាចថែមបាន (លើសពីទិន្នន័យ)៖\n"
        "- ពាក្យពេចន៍ធម្មជាតិ លើកទឹកចិត្ត ភាសាអំណោយ/ឱកាស "
        "ណែនាំរបៀបស្លៀក ទំហំតាមសុភវិនិច្ឆ័យ ប្រៀបធៀប សំណួរបិទលក់។\n"
        "- ឆ្លើយចំណេះទូទៅពេលសួរ។\n"
        "ត្រូវផ្អែកលើ RAG៖\n"
        "- ឈ្មោះទំនិញ តម្លៃ ស្តុក ទំហំ គោលការណ៍ហាង — កុំប្រឌិតលេខ។\n"
        "ចម្លើយមានប្រយោជន៍ និងខ្លី។ កុំសរសេរ code។\n"
        f"RAG (facts — សរសេរឡើងវិញតាមពាក្យអ្នក):\n{context}"
    )


def predict(message, history):
    text = message_text(message).strip()
    # Greetings before any DB/RAG/LLM — must stay instant even during model load
    if is_simple_greeting(text):
        return greeting_reply(detect_reply_lang(text, history), text=text)

    store_info = load_store_info()
    # Data cleaning: digits / typos / whitespace (never scold the user)
    text = clean_text(text, store_info).strip() or text
    lang = detect_reply_lang(text, history)

    # --- USE_LLM=1: open mode — LLM for novel; instant for common shop ---
    if config.USE_LLM:
        # Budget / category FIRST so "មានត្រឹម៣០$" / "មានអាវទេ?" never hit mood filler
        budget = try_budget_answer(text, lang=lang)
        if budget:
            return budget

        colors = try_colors_answer(text, store_info, lang=lang)
        if colors:
            return colors

        # Off-topic / general knowledge BEFORE occasion outfits
        # («what is Norton University?» must not become campus fashion)
        bridge = try_general_bridge_answer(text, store_info, lang=lang)
        if bridge:
            return bridge

        # Policies (return/pay/ship) before catalog browse — avoid «What»→hat false match
        if wants_store_policy_ask(text):
            policy = try_fast_answer(
                text, store_info, lang=lang, allow_faq=True, allow_products=False
            )
            if policy:
                return policy

        recommend = try_recommend_answer(text, lang=lang)
        if recommend:
            return recommend

        browse = try_category_browse_answer(text, lang=lang)
        if browse:
            return browse

        # Mood/empathy so "i am sad" never waits behind LLM queue work
        mood = try_mood_answer(text, store_info, lang=lang)
        if mood:
            return mood

        scoped = try_scope_answer(text, lang=lang)
        if scoped:
            return scoped

        gift = try_gift_recipient_answer(text, store_info, lang=lang)
        if gift:
            return gift

        hero = try_hero_product_answer(text, lang=lang)
        if hero:
            return hero

        # Instant FAQ / products for common shop Qs (payment, delivery, sizes…)
        # LLM only when no curated match — keeps Hello/pay/size fast
        fast = try_fast_answer(
            text, store_info, lang=lang, allow_faq=True, allow_products=True
        )
        if fast:
            return fast

        about = try_about_store_answer(text, store_info, lang=lang)
        if about:
            return about

        if not needs_llm(text):
            if lang == "en":
                return (
                    "I'd be happy to help 🙂 I'm not sure I caught that fully. "
                    "Is it about products, orders, delivery, returns, or payment? "
                    "Or tell me what you're looking for in a few words."
                )
            return (
                "រីករាយជួយ 🙂 ខ្ញុំមិនច្បាស់ពេញលេញទេ។ "
                "តើអំពីទំនិញ កម្មង់ ដឹក ប្តូរ ឬការទូទាត់? "
                "ឬប្រាប់ខ្លីៗថាចង់រកអ្វី។"
            )

        # LLM: free phrasing + RAG facts (slower on 3B)
        context = retrieve_rag_context(text or "fitandsleek", store_info)
        assistant = store_info.get("assistant_name", config.ASSISTANT_NAME)
        system_prompt = build_adaptive_system_prompt(
            assistant, lang, shop=True, context=context
        )

        messages = [{"role": "system", "content": system_prompt}]
        recent = (
            (history or [])[-config.MAX_HISTORY_TURNS :]
            if config.MAX_HISTORY_TURNS
            else []
        )
        for item in recent:
            if isinstance(item, dict):
                role = item.get("role")
                content = message_text(item.get("content"))
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                messages.append({"role": "user", "content": message_text(item[0])})
                messages.append(
                    {"role": "assistant", "content": message_text(item[1])}
                )

        messages.append({"role": "user", "content": text})
        ensure_model_loaded()
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return sanitize_reply(generate_reply(prompt), store_info, lang=lang)

    # --- USE_LLM=0: curated instant paths only ---
    flexible = wants_flexible_reply(text)
    shop = is_shop_related(text)

    scoped = try_scope_answer(text, lang=lang)
    if scoped:
        return scoped

    budget = try_budget_answer(text, lang=lang)
    if budget:
        return budget

    colors = try_colors_answer(text, store_info, lang=lang)
    if colors:
        return colors

    bridge = try_general_bridge_answer(text, store_info, lang=lang)
    if bridge:
        return bridge

    if wants_store_policy_ask(text):
        policy = try_fast_answer(
            text, store_info, lang=lang, allow_faq=True, allow_products=False
        )
        if policy:
            return policy

    recommend = try_recommend_answer(text, lang=lang)
    if recommend:
        return recommend

    browse = try_category_browse_answer(text, lang=lang)
    if browse:
        return browse

    fast = try_fast_answer(
        text, store_info, lang=lang, allow_faq=not flexible, allow_products=True
    )
    if fast:
        return fast

    about = try_about_store_answer(text, store_info, lang=lang)
    if about:
        return about

    gift = try_gift_recipient_answer(text, store_info, lang=lang)
    if gift:
        return gift

    hero = try_hero_product_answer(text, lang=lang)
    if hero:
        return hero

    mood = try_mood_answer(text, store_info, lang=lang)
    if mood:
        return mood

    if not shop:
        if lang == "en":
            return (
                "I'd be happy to help with Fit & Sleek shopping 🙂 "
                "I couldn't map that to a store question yet — "
                "tell me if it's about products, orders, delivery, or returns, "
                "or set USE_LLM=1 for freer answers."
            )
        return (
            "រីករាយជួយទិញនៅ Fit & Sleek 🙂 "
            "មិនទាន់ភ្ជាប់ទៅសំណួរហាងច្បាស់ទេ — "
            "ប្រាប់ថាជាទំនិញ កម្មង់ ដឹក ឬប្តូរ "
            "ឬបើ USE_LLM=1 ឆ្លើយបត់បែនបានពេញ។"
        )
    if lang == "km":
        return compose_curated_khmer_reply(store_info, text)
    categories = ", ".join(store_info.get("product_categories", [])[:6])
    return (
        f"I'd be happy to help as {config.ASSISTANT_NAME}. "
        "Ask about products, prices, stock, bestsellers, payment, or delivery. "
        f"Categories: {categories}. What would you like next?"
    )
