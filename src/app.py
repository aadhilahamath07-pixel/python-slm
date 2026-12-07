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
from src.qwen_backend import (
    AVAILABLE_PRETRAINED_MODELS,
    DEFAULT_QWEN_MODEL_ID,
    QwenPythonGenerator,
)

st.set_page_config(
    page_title="PySLM - Python-Only Small Language Model",
    page_icon="🐍",
    layout="wide",
)


@st.cache_resource
def load_pygpt_generator(checkpoint_path: str) -> PySLMGenerator:
    """Load and cache from-scratch PyGPT checkpoint."""
    return PySLMGenerator.from_checkpoint(checkpoint_path)


@st.cache_resource
def load_qwen_generator(model_id: str) -> QwenPythonGenerator:
    """Load and cache pretrained Qwen2.5-Coder Python-only generator."""
    gen = QwenPythonGenerator(model_id=model_id)
    gen.load()
    return gen


def _discover_checkpoints() -> list[Path]:
    ckpt_root = resolve_project_root() / "checkpoints"
    if not ckpt_root.exists():
        return []
    return sorted(ckpt_root.glob("**/*.pt"))


def main() -> None:
    st.title("🐍 PySLM: Python-Only Small Language Model")
    st.caption(
        "Python-only SLM assistant powered by **Pretrained Instruct SLMs (`SmolLM2-360M` / `Qwen2.5-Coder`)** "
        "for full prompt understanding, plus the **From-Scratch PyGPT (2.25M)** baseline. "
        "Story generation and non-Python topics are strictly refused."
    )

    checkpoints = _discover_checkpoints()
    default_ckpt: Optional[Path] = find_default_checkpoint(
        resolve_project_root() / "checkpoints"
    )

    with st.sidebar:
        st.header("Model Backend")
        backend_label = st.radio(
            "Choose SLM Engine",
            [
                "Pretrained SLM (SmolLM2 / Qwen)",
                "PyGPT (From-Scratch 2.25M)",
            ],
            index=0,
            help=(
                "Pretrained SLMs understand arbitrary Python prompts and multi-turn follow-ups. "
                "PyGPT is the lightweight 2.25M from-scratch CPU model."
            ),
        )
        use_qwen = backend_label.startswith("Pretrained")

        selected_qwen_id = DEFAULT_QWEN_MODEL_ID
        selected_ckpt: Optional[str] = None
        use_grounding = True

        if use_qwen:
            selected_qwen_id = st.selectbox(
                "Pretrained Model",
                AVAILABLE_PRETRAINED_MODELS,
                index=0,
            )
            default_max_tokens = 240
            default_temp = 0.2
        else:
            if not checkpoints:
                st.error(
                    "No PyGPT checkpoints found in `checkpoints/`. "
                    "Switch to Qwen2.5-Coder or train PyGPT first."
                )
                st.stop()
            ckpt_options = [str(p) for p in checkpoints]
            default_idx = (
                ckpt_options.index(str(default_ckpt))
                if default_ckpt and str(default_ckpt) in ckpt_options
                else 0
            )
            selected_ckpt = st.selectbox("PyGPT Checkpoint", ckpt_options, index=default_idx)
            use_grounding = st.checkbox(
                "Verify & Ground with Python Reference",
                value=True,
                help="Falls back to the curated Python corpus if raw PyGPT drifts or fails syntax check.",
            )
            default_max_tokens = 160
            default_temp = 0.25

        st.header("Generation Settings")
        temperature = st.slider("Temperature", 0.0, 1.2, default_temp, 0.05)
        top_k = st.slider("Top-K", 1, 100, 40, 1)
        top_p = st.slider("Top-P (Nucleus)", 0.1, 1.0, 0.9, 0.05)
        max_new_tokens = st.slider("Max New Tokens", 32, 400, default_max_tokens, 8)
        enforce_python_only = st.checkbox("Enforce Python-Only Guard", value=True)

        if st.button("Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

        st.divider()
        st.subheader("Quick Test Prompts")
        sample_prompts = [
            "Generate a code for adding two numbers.",
            "Write a Python function to count word frequency in a sentence and return the top 3 words.",
            "What is the difference between a list and a tuple in Python?",
            "Explain decorators in Python with an example.",
            "Write a story about a brave dragon.",
            "Write a Java program to add two numbers.",
        ]
        for idx, sp in enumerate(sample_prompts):
            if st.button(sp, key=f"sample_{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = sp

    if use_qwen:
        with st.sidebar:
            st.caption(f"Engine: `{selected_qwen_id}` (CPU bfloat16, Python-only guard)")
    else:
        assert selected_ckpt is not None
        pygpt_gen = load_pygpt_generator(selected_ckpt)
        with st.sidebar:
            st.caption(
                f"Engine: `{pygpt_gen.cfg.experiment_name}` | "
                f"Params: {pygpt_gen.model.count_parameters():,}"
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
                src = msg.get("source", "")
                if src == "qwen":
                    src_label = f" · Pretrained SLM ({msg.get('latency_s', 0)}s)"
                elif src == "pygpt":
                    src_label = " · PyGPT SLM"
                elif src == "reference_fallback":
                    src_label = " · Reference Grounded"
                else:
                    src_label = ""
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

    user_prompt = st.chat_input("Ask any Python question or request any Python code...")
    if "pending_prompt" in st.session_state:
        user_prompt = st.session_state.pop("pending_prompt")

    if user_prompt:
        history_turns = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["messages"]
            if m.get("allowed", True)
        ]
        st.session_state["messages"].append({"role": "user", "content": user_prompt})
        if use_qwen:
            with st.spinner(f"Loading/generating with {selected_qwen_id} on CPU..."):
                qwen_gen = load_qwen_generator(selected_qwen_id)
                res = qwen_gen.generate_response(
                    user_prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    enforce_python_only=enforce_python_only,
                    history=history_turns,
                )
        else:
            assert selected_ckpt is not None
            pygpt_gen = load_pygpt_generator(selected_ckpt)
            res = pygpt_gen.generate_response(
                user_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                enforce_python_only=enforce_python_only,
                grounding="fallback" if use_grounding else "none",
                history=history_turns,
            )

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": res.response,
                "allowed": res.allowed,
                "intent": res.intent,
                "source": res.source,
                "latency_s": getattr(res, "latency_s", None),
                "raw_pygpt_response": getattr(res, "raw_pygpt_response", None),
                "guard_reason": res.guard_reason,
                "syntax_valid": res.syntax_valid,
                "syntax_error": res.syntax_error,
                "extracted_code": res.extracted_code,
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()
