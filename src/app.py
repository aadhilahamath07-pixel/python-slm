"""Streamlit interactive UI for PySLM (Python-Only Small Language Model)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from src.config import resolve_project_root
from src.generate import PySLMGenerator, find_default_checkpoint
from src.guard import run_python_snippet


st.set_page_config(
    page_title="PySLM - Python-Only Small Language Model",
    page_icon="🐍",
    layout="wide",
)


@st.cache_resource
def load_generator(checkpoint_path: str) -> PySLMGenerator:
    """Load and cache PySLMGenerator in Streamlit session."""
    return PySLMGenerator.from_checkpoint(checkpoint_path)


def _discover_checkpoints() -> list[Path]:
    ckpt_root = resolve_project_root() / "checkpoints"
    if not ckpt_root.exists():
        return []
    return sorted(ckpt_root.glob("**/*.pt"))


def main() -> None:
    st.title("🐍 PySLM: Python-Only Small Language Model")
    st.caption(
        "From-scratch CPU-trained Transformer for **Python code generation** and "
        "**Python programming Q&A** only. Story generation and non-Python topics are refused."
    )

    checkpoints = _discover_checkpoints()
    default_ckpt: Optional[Path] = find_default_checkpoint(
        resolve_project_root() / "checkpoints"
    )

    with st.sidebar:
        st.header("Model & Generation Settings")
        if not checkpoints:
            st.error(
                "No trained checkpoints found in `checkpoints/`. "
                "Run `python -m src.data`, `python -m src.tokenizer`, and `python -m src.train` first."
            )
            st.stop()

        ckpt_options = [str(p) for p in checkpoints]
        default_idx = (
            ckpt_options.index(str(default_ckpt))
            if default_ckpt and str(default_ckpt) in ckpt_options
            else 0
        )
        selected_ckpt = st.selectbox("Checkpoint", ckpt_options, index=default_idx)

        temperature = st.slider("Temperature", 0.0, 1.2, 0.25, 0.05)
        top_k = st.slider("Top-K", 1, 100, 30, 1)
        top_p = st.slider("Top-P (Nucleus)", 0.1, 1.0, 0.9, 0.05)
        max_new_tokens = st.slider("Max New Tokens", 32, 300, 160, 8)
        enforce_python_only = st.checkbox("Enforce Python-Only Guard", value=True)
        use_grounding = st.checkbox(
            "Verify & Ground with Python Reference",
            value=True,
            help="When checked, falls back to the verified Python corpus if raw PyGPT drifts or fails syntax check.",
        )

        st.divider()
        st.subheader("Quick Test Prompts")
        sample_prompts = [
            "Generate a code for adding two numbers.",
            "Write a Python function to add two numbers.",
            "Write a Python function to check if a number is prime.",
            "What is the difference between a list and a tuple in Python?",
            "Explain decorators in Python.",
            "Write a story about a brave dragon.",
            "Write a Java program to add two numbers.",
        ]
        for idx, sp in enumerate(sample_prompts):
            if st.button(sp, key=f"sample_{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = sp

    generator = load_generator(selected_ckpt)
    with st.sidebar:
        st.caption(
            f"Loaded `{generator.cfg.experiment_name}` | "
            f"Params: {generator.model.count_parameters():,} | "
            f"Tokenizer: `{generator.cfg.tokenizer.mode}`"
        )

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for i, msg in enumerate(st.session_state["messages"]):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                badge = (
                    "🚫 Refused (Non-Python)"
                    if not msg.get("allowed", True)
                    else ("🐍 Python Code" if msg.get("intent") == "python_code" else "📘 Python Q&A")
                )
                src_label = (
                    " · PyGPT SLM"
                    if msg.get("source") == "pygpt"
                    else (" · Reference Grounded" if msg.get("source") == "reference_fallback" else "")
                )
                st.caption(f"**{badge}{src_label}** — {msg.get('guard_reason', '')}")
            st.markdown(msg["content"])
            if msg.get("source") == "reference_fallback" and msg.get("raw_pygpt_response"):
                with st.expander("View raw PyGPT output"):
                    st.code(msg["raw_pygpt_response"], language="text")
            if msg.get("syntax_valid") is True:
                st.success("AST Syntax Check: Valid Python syntax", icon="✅")
            elif msg.get("syntax_valid") is False:
                st.warning(f"AST Syntax Check: {msg.get('syntax_error')}", icon="⚠️")

            if msg.get("extracted_code") and msg.get("syntax_valid") is True:
                if st.button("▶ Run Code Safely", key=f"run_code_{i}"):
                    run_out = run_python_snippet(msg["extracted_code"])
                    if run_out["ok"]:
                        st.code(str(run_out["stdout"] or "(no output)"), language="text")
                    else:
                        st.error(str(run_out["stderr"]))

    user_prompt = st.chat_input("Ask a Python question or request Python code...")
    if "pending_prompt" in st.session_state:
        user_prompt = st.session_state.pop("pending_prompt")

    if user_prompt:
        st.session_state["messages"].append({"role": "user", "content": user_prompt})
        res = generator.generate_response(
            user_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            enforce_python_only=enforce_python_only,
            grounding="fallback" if use_grounding else "none",
        )
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": res.response,
                "allowed": res.allowed,
                "intent": res.intent,
                "source": res.source,
                "raw_pygpt_response": res.raw_pygpt_response,
                "guard_reason": res.guard_reason,
                "syntax_valid": res.syntax_valid,
                "syntax_error": res.syntax_error,
                "extracted_code": res.extracted_code,
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()
