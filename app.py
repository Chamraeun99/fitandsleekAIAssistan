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
from services.chat import predict

# Fix Windows console encoding for Khmer / Unicode output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


demo = gr.ChatInterface(
    fn=predict,
    type="messages",
    title="Fitandsleek AI Assistant",
    description=(
        "Ask in Khmer or English about Fitandsleek products, prices, stock, "
        "payment, and delivery. / សួរជាភាសាខ្មែរ ឬអង់គ្លេសបាន។"
    ),
    examples=[
        "សួស្តី!",
        "Hello",
        "What is your return policy?",
        "How can I pay?",
        "មានអាវទេ?",
        "Which size should I choose?",
    ],
    chatbot=gr.Chatbot(
        type="messages",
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
