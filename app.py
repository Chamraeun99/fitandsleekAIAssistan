"""Fitandsleek AI — Gradio entrypoint."""
from __future__ import annotations

import sys

# On Hugging Face ZeroGPU, `spaces` must be imported before CUDA packages.
try:
    import spaces  # noqa: F401
except ImportError:
    spaces = None

import gradio as gr

import config
from services.chat import (
    _normalize_cached_focus,
    message_text,
    predict as predict_core,
    update_product_focus_after_turn,
)

# Fix Windows console encoding for Khmer / Unicode output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def chat(message, history, product_focus=None):
    """
    Gradio chat entry with explicit product-focus State.

    State survives across turns in the browser tab so follow-ups like
    «have size 20?» still know the prior product.
    """
    product_focus = _normalize_cached_focus(product_focus)
    reply = predict_core(message, history, product_focus=product_focus)

    text = message_text(message).strip()
    new_focus = update_product_focus_after_turn(text, history or [], product_focus)
    phrase = (new_focus or {}).get("phrase") if isinstance(new_focus, dict) else None
    print(
        f"[chat] hist={len(history or [])} focus={phrase!r} msg={text[:80]!r}",
        flush=True,
    )
    return reply, new_focus


product_focus_state = gr.State(None)

demo = gr.ChatInterface(
    fn=chat,
    additional_inputs=[product_focus_state],
    additional_outputs=[product_focus_state],
    title="Fitandsleek AI Assistant",
    description=(
        "Ask in Khmer or English about Fitandsleek products, prices, stock, "
        "payment, and delivery. / សួរជាភាសាខ្មែរ ឬអង់គ្លេសបាន។"
    ),
    # With additional_inputs, each example is [message, *additional_input_values]
    examples=[
        ["សួស្តី!", None],
        ["Hello", None],
        ["What is your return policy?", None],
        ["How can I pay?", None],
        ["មានអាវទេ?", None],
        ["Which size should I choose?", None],
    ],
    chatbot=gr.Chatbot(
        render_markdown=True,
        height=560,
    ),
    concurrency_limit=None,
)

demo.queue(default_concurrency_limit=8)


if __name__ == "__main__":
    # Lazy-load LLM on first need (avoids startup crash from background warmup)
    # Note: do not pass footer_links — unsupported on Gradio 5.x (HF Spaces sdk_version)
    demo.launch(
        server_name="0.0.0.0",
        server_port=config.PORT,
    )
