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


def format_product_line(item, lang="km"):
    name = item.get("name") or item.get("product") or "N/A"
    price = item.get("price")
    stock = item.get("stock")
    if stock is None:
        stock = item.get("qty")
    size = item.get("size") or item.get("sizes")
    color = item.get("color")

    parts = [f"«{name}»"]
    if lang == "en":
        if price is not None and price != "":
            parts.append(f"price ${price}")
        if size not in (None, "", []):
            parts.append(f"size {size}")
        if color:
            parts.append(f"color {color}")
        if stock is not None and stock != "":
            parts.append(f"stock {stock}")
        return " — ".join(parts)

    if price is not None and price != "":
        parts.append(f"តម្លៃ ${price}")
    if size not in (None, "", []):
        parts.append(f"ទំហំ {size}")
    if color:
        parts.append(f"ពណ៌ {color}")
    if stock is not None and stock != "":
        parts.append(f"ស្តុក {stock}")
    return " — ".join(parts)


def format_top_seller_answer(rows, lang="km"):
    if not rows:
        if lang == "en":
            return "No sales data is available in the database yet."
        return "មិនទាន់មានទិន្នន័យការលក់ក្នុង Database ទេ។"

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
            return "Product data is not available yet."
        return "មិនទាន់មានទិន្នន័យផលិតផលទេ។"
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
            "Hey bro! Welcome to Fitandsleek — men's fashion made easy. "
            "Want shoes, a jacket, or a bag? Or ask about price / size / delivery.",
            "What's up! I'm the Fitandsleek assistant. "
            "Tell me your vibe (casual / smart) or budget and I'll suggest something.",
            "Hi friend! Glad you're here. "
            "I can check stock, sizes, KHQR/VISA payment, or pick a gift-worthy bag.",
            "Hey! Nice to see you again 🙂 "
            "Looking for bestsellers, everyday wear, or something under a budget?",
        ]
        pool = [
            "Hello! I'm Fitandsleek AI Assistant. "
            "Ask me about products, prices, stock, payment, or delivery — what do you need?",
            "Hi there! Welcome to Fitandsleek. "
            "I can recommend outfits, check sizes, or explain how to order. Where should we start?",
            "Hey! Ready to help you shop men's fashion at Fitandsleek. "
            "Shoes, jackets, bags, hats — or payment & shipping questions work too.",
            "Welcome! I'm here for Fitandsleek shopping help. "
            "Try: «What do you sell?», «I have $30», or «How can I pay?»",
            "Good to meet you! Fitandsleek focuses on men's style in Cambodia. "
            "Tell me what you're looking for and I'll keep it simple.",
            "Hello again 🙂 Same shop, fresh help — products, stock, delivery, or a quick recommendation?",
        ]
        chosen = casual_pool if casual else pool
        return chosen[(n + abs(hash(cleaned or "x"))) % len(chosen)]

    casual_pool_km = [
        "សួស្តីបង! ស្វាគមន៍មក Fitandsleek។ "
        "ចង់មើលស្បែកជើង អាវ កាបូប — ឬសួរតម្លៃ/ទំហំ/ដឹក?",
        "ហេ៎! ខ្ញុំជា assistant របស់ Fitandsleek។ "
        "ប្រាប់ style ឬថវិកា មក ខ្ញុំណែនាំទំនិញឱ្យ។",
        "សួស្តីមិត្ត! រីករាយដែលមក។ "
        "អាចពិនិត្យស្តុក ទំហំ ការបង់ KHQR/VISA ឬជ្រើសអំណោយបាន។",
    ]
    pool_km = [
        "សួស្តី! ខ្ញុំជា Fitandsleek AI Assistant។ "
        "សួរបានអំពីទំនិញ តម្លៃ ស្តុក ការទូទាត់ ឬដឹក — តើចង់ដឹងអ្វី?",
        "សួស្តី! សូមស្វាគមន៍មកកាន់ Fitandsleek។ "
        "ខ្ញុំអាចណែនាំសម្លៀកបំពាក់ មើលទំហំ ឬពន្យល់របៀបកម្មង់។ ចាប់ផ្តើមពីណា?",
        "សួស្តី 🙂 ខ្ញុំជួយទិញលក់សម្លៀកបំពាក់បុរសនៅ Fitandsleek។ "
        "ស្បែកជើង អាវ កាបូប មួក — ឬសំណួរបង់លុយ/ដឹកក៏បាន។",
        "ស្វាគមន៍! សាកសួរ៖ «លក់អ្វីខ្លះ?» «មាន ៣០$» ឬ «របៀបបង់?» បាន។",
        "សួស្តីម្តងទៀត 🙂 ខ្ញុំនៅទីនេះ — ទំនិញ ស្តុក ដឹក ឬណែនាំរហ័ស?",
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

    if faq_answer:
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
    }
    lower = (text or "").lower()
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


def try_recommend_answer(text, lang="km"):
    """Fast product recommendations from catalog (no LLM)."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    ask = any(
        k in cleaned
        for k in (
            "ណែនាំ",
            "មួយណា",
            "គួរយក",
            "សម្រាប់ខ្ញុំ",
            "recommend",
            "suggest",
            "which one",
            "which should",
            "what should",
            "help me choose",
            "សាកសម",
            "ល្អជាង",
        )
    )
    if not ask:
        return None

    category_map = [
        (("ស្បែកជើងប៊ូ", "boot", "boots"), ["ស្បែកជើងប៊ូ", "ប៊ូ"]),
        (("ស្បែកជើងប៉ាតា", "sneaker", "sneakers", "ប៉ាតា"), ["ស្បែកជើងប៉ាតា", "ប៉ាតា"]),
        (("ស្បែកជើង", "shoe", "shoes"), ["ស្បែកជើង", "ប៉ាតា", "ប៊ូ"]),
        (("អាវក្រៅ", "jacket"), ["អាវក្រៅ"]),
        (("អាវក្នុង", "underwear", "undershirt"), ["អាវក្នុង"]),
        (("កាបូប", "bag", "backpack"), ["កាបូប"]),
        (("មួក", "hat", "cap"), ["មួក"]),
        (("ខ្សែក្រវាត់", "belt"), ["ខ្សែក្រវាត់"]),
        (("នាឡិកា", "watch"), ["នាឡិកា"]),
        (("ស្រោមជើង", "sock", "socks"), ["ស្រោមជើង"]),
        (("អាវ", "shirt", "top"), ["អាវ"]),
    ]

    wanted = None
    for keys, labels in category_map:
        if any(k in cleaned for k in keys):
            wanted = labels
            break

    db_data = get_db_products(use_cache=True) or {}
    products = list(db_data.get("products") or [])
    if not products:
        products = load_json_products()
    if not products:
        return None

    def blob(item):
        return " ".join(
            str(item.get(k, ""))
            for k in ("name", "product", "category", "description")
        ).lower()

    if wanted:
        matched = [
            p
            for p in products
            if any(label.lower() in blob(p) for label in wanted)
        ]
    else:
        matched = products[:5]

    if not matched:
        matched = products[:3]

    lines = [format_product_line(p, lang=lang) for p in matched[:3]]
    if lang == "en":
        tip = (
            "Tip: tell me your size (e.g. 42 / L) and budget, "
            "and I can narrow it down further."
        )
        return (
            "Here are Fitandsleek picks for you:\n- "
            + "\n- ".join(lines)
            + f"\n{tip}"
        )
    tip = "បើប្រាប់ទំហំ (ឧ. ៤២ / L) និងថវិកា មក ខ្ញុំអាចជ្រើសឱ្យច្បាស់ជាងនេះ។"
    return "ខ្ញុំណែនាំទំនិញ Fitandsleek ទាំងនេះសម្រាប់អ្នក៖\n- " + "\n- ".join(lines) + f"\n{tip}"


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
    """Extract a USD budget from messages like 'I have 50$', 'under $25'."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    patterns = [
        r"(?:have|has|under|below|budget|max|only|just|within|with)\s*\$?\s*(\d+(?:\.\d+)?)",
        r"\$\s*(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*(?:\$|usd|dollars?)",
        r"(?:ក្រោម|មាន|ថវិកា|ត្រឹម)\s*\$?\s*(\d+(?:\.\d+)?)",
    ]
    for pat in patterns:
        m = re.search(pat, cleaned)
        if m:
            try:
                val = float(m.group(1))
                if 1 <= val <= 5000:
                    return val
            except ValueError:
                continue
    return None


def try_budget_answer(text, lang="km"):
    """Instant picks under a budget — avoid 50s LLM for 'I have 50$'."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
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
        )
    )
    if not shopping:
        return None

    db_data = get_db_products(use_cache=True) or {}
    products = list(db_data.get("products") or []) or load_json_products()
    if not products:
        return None

    affordable = []
    for p in products:
        try:
            price = float(p.get("price"))
        except (TypeError, ValueError):
            continue
        if price <= budget and p.get("in_stock", True) is not False:
            affordable.append((price, p))
    affordable.sort(key=lambda x: x[0])
    picks = [p for _, p in affordable[:5]]
    if not picks:
        if lang == "en":
            return (
                f"With a **${budget:g}** budget I don't see in-stock items at or under that price "
                "in the current catalog. Tell me if you can go a bit higher, or contact the Fitandsleek owner."
            )
        return (
            f"ជាមួយថវិកា **${budget:g}** មិនឃើញទំនិញក្នុងស្តុកក្នុងកម្រិតនេះទេ។ "
            "បើអាចបន្ថែមបន្តិច ឬទាក់ទងម្ចាស់ហាង Fitandsleek បាន។"
        )

    if lang == "en":
        lines = [
            f"Perfect — with **${budget:g}** you can still look great at Fitandsleek! 😊",
            "",
            f"**Best picks at or under ${budget:g}:**",
        ]
        for p in picks:
            lines.append(f"- {format_product_line(p, lang='en')}")
        lines.extend(
            [
                "",
                "These fit your budget and are practical for everyday wear. "
                "Tell me your size (e.g. L / 42) or which one you like — "
                "I’ll help with ordering (KHQR / VISA + delivery).",
            ]
        )
        return "\n".join(lines)

    lines = [
        f"ល្អណាស់ — ថវិកា **${budget:g}** នៅ Fitandsleek នៅតែជ្រើសបាន! 😊",
        "",
        f"**ទំនិញក្នុង/ក្រោម ${budget:g}:**",
    ]
    for p in picks:
        lines.append(f"- {format_product_line(p, lang='km')}")
    lines.extend(
        [
            "",
            "ទាំងនេះសាកសមប្រចាំថ្ងៃ និងចូលថវិកា។ "
            "ប្រាប់ទំហំ (ឧ. L / ៤២) ឬមុខដែលចូលចិត្ត — "
            "ខ្ញុំជួយកម្មង់ (KHQR / VISA + ដឹក) ឱ្យ។",
        ]
    )
    return "\n".join(lines)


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
                    lines.append(f"- {format_product_line(p, lang='en')}")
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
                lines.append(f"- {format_product_line(p, lang='km')}")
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
            lines.append(f"- {format_product_line(p, lang='en')}")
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
        lines.append(f"- {format_product_line(p, lang='km')}")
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
    }

    asks_what = bool(
        re.search(
            r"\bwhat (is|are)\b|\bdefine\b|តើអ្វីជា|អ្វីទៅជា|ជាអ្វី",
            cleaned,
        )
    )
    hit = None
    for key in sorted(topics.keys(), key=len, reverse=True):
        if not (
            re.search(rf"(?<!\w){re.escape(key)}(?!\w)", cleaned) or key in bare
        ):
            continue
        if asks_what or key in {"python", "javascript", "programming"}:
            hit = topics[key]
            break

    if not hit:
        return None

    template = hit.get("en" if lang == "en" else "km") or hit.get("km")
    return fill_store_answer(template, store_info)


def build_adaptive_system_prompt(assistant, lang, shop, context):
    """LLM may freely elaborate; only hard shop numbers stay grounded in RAG."""
    if lang == "en":
        return (
            f"You are {assistant} for Fitandsleek (men's fashion retail, Cambodia). "
            "You have FULL permission to write freely — warm, persuasive, creative phrasing — "
            "like a skilled sales advisor or Gemini. You do NOT have to copy FAQ text word-for-word.\n"
            "WHAT YOU MAY ADD (beyond the provided data):\n"
            "- Natural eloquence, encouragement, gift/occasion wording, outfit pairing ideas, "
            "size guidance common sense, comparisons, soft closing questions.\n"
            "- General knowledge answers when asked (explain topics, famous facts, etc.).\n"
            "WHAT MUST STAY GROUNDED:\n"
            "- Exact product names, prices, stock, sizes, and store policies → use RAG below. "
            "Never invent fake prices, discounts, stock counts, or order IDs.\n"
            "Fitandsleek is mainly for men; some bags are unisex (good gifts). "
            "Keep replies useful (about 4–8 sentences unless listing products). No code/hacking.\n"
            f"RAG (facts only — rewrite in your own words):\n{context}"
        )
    return (
        f"អ្នកគឺ {assistant} របស់ Fitandsleek (សម្លៀកបំពាក់បុរស)។ "
        "អ្នកមានសិទ្ធិពេញក្នុងការសរសេរសេរី — ពាក្យពេចន៍កក់ក្តៅ លួងលោម ច្នៃប្រឌិត — "
        "ដូចទីប្រឹក្សាលក់ឆ្លាត ឬ Gemini។ មិនចាំបាច់ចម្លង FAQ តាមពាក្យៗទេ។\n"
        "អាចថែមបាន (លើសពីទិន្នន័យ)៖\n"
        "- ពាក្យពេចន៍ធម្មជាតិ លើកទឹកចិត្ត ភាសាអំណោយ/ឱកាស "
        "ណែនាំរបៀបស្លៀក ទំហំតាមសុភវិនិច្ឆ័យ ប្រៀបធៀប សំណួរបិទលក់។\n"
        "- ឆ្លើយចំណេះទូទៅពេលសួរ។\n"
        "ត្រូវផ្អែកលើ RAG៖\n"
        "- ឈ្មោះទំនិញ តម្លៃ ស្តុក ទំហំ គោលការណ៍ហាង — កុំប្រឌិតលេខ។\n"
        "ហាងជាចម្បងបុរស; កាបូបខ្លះ unisex។ "
        "ចម្លើយមានប្រយោជន៍ (ប្រហែល ៤–៨ ឃ្លា)។ កុំសរសេរ code។\n"
        f"RAG (facts — សរសេរឡើងវិញតាមពាក្យអ្នក):\n{context}"
    )


def predict(message, history):
    text = message_text(message).strip()
    # Greetings before any DB/RAG/LLM — must stay instant even during model load
    if is_simple_greeting(text):
        return greeting_reply(detect_reply_lang(text, history), text=text)

    store_info = load_store_info()
    lang = detect_reply_lang(text, history)

    # --- USE_LLM=1: open mode — LLM for novel; instant for common shop ---
    if config.USE_LLM:
        # Mood/empathy FIRST so "i am sad" never waits behind LLM queue work
        mood = try_mood_answer(text, store_info, lang=lang)
        if mood:
            return mood

        scoped = try_scope_answer(text, lang=lang)
        if scoped:
            return scoped

        # Budget first (before FAQ steals "what products…")
        budget = try_budget_answer(text, lang=lang)
        if budget:
            return budget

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
                    "I'm Fitandsleek AI Assistant 🙂 "
                    "Ask me about products, sizes, budget, payment, delivery — "
                    "or any shopping question, even unusual ones."
                )
            return (
                "ខ្ញុំជា Fitandsleek AI Assistant 🙂 "
                "សួរបានអំពីទំនិញ ទំហំ ថវិកា ការទូទាត់ ដឹក — "
                "ឬសំណួរទិញលក់ប្លែកៗក៏បាន។"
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

    fast = try_fast_answer(
        text, store_info, lang=lang, allow_faq=not flexible, allow_products=True
    )
    if fast:
        return fast

    about = try_about_store_answer(text, store_info, lang=lang)
    if about:
        return about

    budget = try_budget_answer(text, lang=lang)
    if budget:
        return budget

    gift = try_gift_recipient_answer(text, store_info, lang=lang)
    if gift:
        return gift

    hero = try_hero_product_answer(text, lang=lang)
    if hero:
        return hero

    bridge = try_general_bridge_answer(text, store_info, lang=lang)
    if bridge:
        return bridge

    mood = try_mood_answer(text, store_info, lang=lang)
    if mood:
        return mood

    recommend = try_recommend_answer(text, lang=lang)
    if recommend:
        return recommend

    if not shop:
        if lang == "en":
            return (
                "I'm Fitandsleek AI Assistant. Set USE_LLM=1 for full flexible answers, "
                "or ask about products, payment, or delivery."
            )
        return (
            "ខ្ញុំជា Fitandsleek AI Assistant។ បើ USE_LLM=1 ឆ្លើយបត់បែនបានពេញ "
            "ឬសួរទំនិញ ការទូទាត់ ឬដឹក។"
        )
    if lang == "km":
        return compose_curated_khmer_reply(store_info, text)
    categories = ", ".join(store_info.get("product_categories", [])[:6])
    return (
        f"I am {config.ASSISTANT_NAME}. "
        "Ask about products, prices, stock, bestsellers, payment, or delivery. "
        f"Categories: {categories}."
    )
