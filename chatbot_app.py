"""
Gradio Chatbot — Compare RAG, Fine-Tuned, and Hybrid models interactively.

Usage:
    python chatbot_app.py
"""

import os
import sys
import time

import gradio as gr
import torch

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so we can import rag / hybrid packages
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Lazy-loaded globals (initialised on first use)
# ---------------------------------------------------------------------------
_rag_chain = None
_ft_model = None
_ft_tokenizer = None
_direct_llm = None


# ── Direct LLM (No RAG, No FT) ───────────────────────────────────────────
def _get_direct_llm():
    global _direct_llm
    if _direct_llm is None:
        from langchain_ollama import OllamaLLM
        print("⏳ Loading direct GPT-OSS:20b (no RAG, no FT) …")
        _direct_llm = OllamaLLM(model="gpt-oss:20b")
        print("✅ Direct LLM ready.")
    return _direct_llm


def _query_direct(question: str) -> str:
    llm = _get_direct_llm()
    return llm.invoke(question)


# ── RAG ────────────────────────────────────────────────────────────────────
def _get_rag_chain():
    global _rag_chain
    if _rag_chain is None:
        from rag.rag_system import setup_rag
        print("⏳ Loading RAG system …")
        _rag_chain = setup_rag()
        print("✅ RAG system ready.")
    return _rag_chain


def _query_rag(question: str) -> str:
    chain = _get_rag_chain()
    result = chain.invoke({"input": question})
    return result["answer"]


# ── Fine-Tuned Gemma ──────────────────────────────────────────────────────
def _get_ft_model():
    global _ft_model, _ft_tokenizer
    if _ft_model is None:
        from peft import AutoPeftModelForCausalLM
        from transformers import AutoTokenizer

        adapter_path = os.path.join(PROJECT_ROOT, "gemma_finetuned_final")
        print("⏳ Loading fine-tuned Gemma model …")

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "mps" else torch.float32

        _ft_model = AutoPeftModelForCausalLM.from_pretrained(
            adapter_path,
            torch_dtype=dtype,
            device_map="auto",
        )
        _ft_tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        if _ft_tokenizer.pad_token is None:
            _ft_tokenizer.pad_token = _ft_tokenizer.eos_token
        print("✅ Fine-tuned model ready.")
    return _ft_model, _ft_tokenizer


def _query_ft(question: str) -> str:
    model, tokenizer = _get_ft_model()
    prompt = (
        f"### Instruction: {question}\n"
        f"### Context: Answer based on your training about Ruthran Raghavan.\n"
        f"### Response:"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
        )
    # Decode only the newly generated tokens
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# ── Hybrid ────────────────────────────────────────────────────────────────
def _query_hybrid(question: str) -> str:
    from hybrid.hybrid_system import query_hybrid
    return query_hybrid(question)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
MODEL_FNS = {
    "💬 Direct LLM (No RAG, No FT)": _query_direct,
    "🔍 RAG (GPT-OSS:20b)": _query_rag,
    "🧠 Fine-Tuned (Gemma-3-270m)": _query_ft,
    "⚡ Hybrid (FT + RAG)": _query_hybrid,
}


def respond(message: str, history: list, model_choice: str):
    """Called by Gradio for every user message."""
    query_fn = MODEL_FNS.get(model_choice, _query_rag)

    start = time.perf_counter()
    try:
        answer = query_fn(message)
    except Exception as exc:
        answer = f"⚠️ Error: {exc}"
    elapsed = time.perf_counter() - start

    return f"{answer}\n\n---\n⏱️ *Response time: {elapsed:.2f}s* | 🏷️ *Model: {model_choice}*"


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
def build_app() -> gr.Blocks:
    with gr.Blocks(
        title="HERE AND NOW AI's Chatbot",
    ) as app:
        gr.HTML(
            """
            <div style="text-align:center; padding:1.5rem 0 0.5rem">
                <img src="https://raw.githubusercontent.com/hereandnowai/images/refs/heads/main/logos/logo-of-here-and-now-ai.png" alt="HERE AND NOW AI Logo" style="height: 60px; margin-bottom: 0.5rem;">
                <h1 style="margin:0; font-size:1.8rem">🤖 HERE AND NOW AI's Chatbot</h1>
                <p style="color:#666; margin:0.3rem 0 0">
                    Ask anything about <strong>Ruthran Raghavan</strong> and compare answers
                    across RAG, Fine-Tuned Gemma, and Hybrid systems.
                </p>
            </div>
            """
        )

        model_selector = gr.Radio(
            choices=list(MODEL_FNS.keys()),
            value=list(MODEL_FNS.keys())[0],
            label="Select Model",
            interactive=True,
        )

        gr.ChatInterface(
            fn=respond,
            additional_inputs=[model_selector],
            chatbot=gr.Chatbot(
                height=480,
                avatar_images=(
                    None,
                    "https://raw.githubusercontent.com/hereandnowai/images/refs/heads/main/logos/caramel.jpeg"
                ),
            ),
            textbox=gr.Textbox(
                placeholder="Ask a question about Ruthran Raghavan …",
                container=False,
                scale=7,
            ),
            examples=[
                ["What projects has Ruthran led?"],
                ["What is Ruthran's role at Here and Now AI?"],
                ["How does Ruthran use LangGraph for multi-agent systems?"],
            ],
        )

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app = build_app()
    app.launch(
        share=False,
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="violet"),
        favicon_path="https://raw.githubusercontent.com/hereandnowai/images/refs/heads/main/logos/favicon-logo-with-name.png",
    )
