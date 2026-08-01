"""Fitandsleek AI — Gradio entrypoint."""
from __future__ import annotations

import sys
import threading

# On Hugging Face ZeroGPU, `spaces` must be imported before CUDA packages.
try:
    import spaces  # noqa: F401
except ImportError:
    spaces = None

import gradio as gr

import config
from services.chat import ensure_model_loaded, predict

# Fix Windows console encoding for Khmer / Unicode output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


demo = gr.ChatInterface(
    fn=predict,
    title="Fitandsleek AI Assistant",
    description=(
        "Ask in Khmer or English about Fitandsleek products, prices, stock, "
        "payment, and delivery. / សួរជាភាសាខ្មែរ ឬអង់គ្លេសបាន។"
    ),
    examples=[
        "សួស្តី!",
        "Hello",
        "ណែនាំស្បែកជើងមួយម៉ូតសម្រាប់ខ្ញុំ",
        "Which size should I choose?",
        "How can I pay?",
        "ហាងមានលក់អ្វីខ្លះ?",
        "ទំនិញណាលក់ដាច់ជាងគេ?",
    ],
    chatbot=gr.Chatbot(
        render_markdown=True,
        height=560,
        placeholder="Ask about products — replies can include catalog photos.",
    ),
    # Instant replies must never wait behind a slow LLM job
    concurrency_limit=None,
)

# Allow several chat jobs at once (greetings while LLM runs)
demo.queue(default_concurrency_limit=8)


def _warmup_llm():
    if not config.USE_LLM:
        return
    try:
        ensure_model_loaded()
    except Exception as err:
        print(f"LLM warmup skipped: {err}")


if __name__ == "__main__":
    # Load Qwen in the background so first real LLM question is not a 40s cold start
    threading.Thread(target=_warmup_llm, name="llm-warmup", daemon=True).start()
    demo.launch(
        server_name="0.0.0.0",
        server_port=config.PORT,
    )
