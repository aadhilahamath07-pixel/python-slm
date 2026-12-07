"""Pretrained Qwen2.5-Coder SLM backend with strict Python-only guardrails.

Provides genuine natural-language Python prompt understanding and multi-turn
code generation/Q&A on CPU using `Qwen/Qwen2.5-Coder-0.5B-Instruct` (or another
Hugging Face causal instruct model) in memory-safe `bfloat16` mode.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import torch

from src.config import default_cpu_threads
from src.guard import (
    REFUSAL_MESSAGE,
    GuardResult,
    IntentType,
    evaluate_prompt,
    extract_python_code,
    validate_python_syntax,
)

DEFAULT_QWEN_MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
AVAILABLE_PRETRAINED_MODELS: list[str] = [
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "Qwen/Qwen2.5-Coder-0.5B-Instruct",
]

PYTHON_QA_SYSTEM_PROMPT = (
    "You are PySLM, a helpful Python programming tutor. "
    "Answer the user's question directly in clear English specifically for Python 3, "
    "giving short Python examples where helpful. "
    "Only answer Python programming questions; refuse stories or non-Python topics."
)

PYTHON_CODE_SYSTEM_PROMPT = (
    "You are PySLM, a Python 3 coding assistant. "
    "Write clean, runnable Python 3 code inside a ```python ... ``` block that solves "
    "the user's exact request, followed by a short explanation. "
    "Only write Python code; refuse stories or other programming languages."
)

PYTHON_ONLY_SYSTEM_PROMPT = PYTHON_QA_SYSTEM_PROMPT


@dataclass
class QwenGenerationResult:
    """Structured response produced by QwenPythonGenerator."""

    prompt: str
    response: str
    allowed: bool
    intent: IntentType
    guard_reason: str
    source: str = "qwen"
    model_id: str = DEFAULT_QWEN_MODEL_ID
    latency_s: float = 0.0
    raw_pygpt_response: Optional[str] = None
    syntax_valid: Optional[bool] = None
    syntax_error: Optional[str] = None
    extracted_code: Optional[str] = None


class QwenPythonGenerator:
    """CPU-friendly Qwen2.5-Coder wrapper restricted strictly to Python tasks."""

    def __init__(
        self,
        model_id: str = DEFAULT_QWEN_MODEL_ID,
        num_threads: Optional[int] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_id = model_id
        self.num_threads = num_threads or default_cpu_threads()
        self.dtype = dtype
        self._tokenizer: Any = None
        self._model: Any = None

    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Load tokenizer and model lazily with low_cpu_mem_usage=True."""
        if self.is_loaded():
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "The 'transformers' and 'accelerate' packages are required for Qwen backend. "
                "Install them via `pip install transformers accelerate`."
            ) from exc

        torch.set_num_threads(self.num_threads)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
            self._model.eval()
        except (OSError, MemoryError) as exc:
            self._tokenizer = None
            self._model = None
            raise RuntimeError(
                f"Not enough free RAM/paging memory to load '{self.model_id}' ({exc}). "
                "Try 'HuggingFaceTB/SmolLM2-360M-Instruct', 'HuggingFaceTB/SmolLM2-135M-Instruct', "
                "or the lightweight 'PyGPT (From-Scratch 2.25M)' backend."
            ) from exc

    def _build_messages(
        self,
        prompt: str,
        history: Optional[list[dict[str, str]]] = None,
        intent: IntentType = "python_qa",
    ) -> list[dict[str, str]]:
        sys_prompt = (
            PYTHON_CODE_SYSTEM_PROMPT
            if intent == "python_code"
            else PYTHON_QA_SYSTEM_PROMPT
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt}
        ]
        if history:
            # Keep last 4 turns to preserve context without blowing CPU latency
            for turn in history[-4:]:
                role = turn.get("role", "")
                content = turn.get("content", "")
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt.strip()})
        return messages

    def generate_response(
        self,
        prompt: str,
        max_new_tokens: int = 220,
        temperature: float = 0.2,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.05,
        enforce_python_only: bool = True,
        history: Optional[list[dict[str, str]]] = None,
        seed: Optional[int] = None,
    ) -> QwenGenerationResult:
        """Generate a Python-only response using Qwen2.5-Coder guarded by src.guard."""
        t0 = time.perf_counter()
        guard: GuardResult = evaluate_prompt(prompt, history=history)
        if enforce_python_only and not guard.allowed:
            return QwenGenerationResult(
                prompt=prompt,
                response=guard.refusal_message or REFUSAL_MESSAGE,
                allowed=False,
                intent="off_topic",
                guard_reason=guard.reason,
                source="guard",
                model_id=self.model_id,
                latency_s=round(time.perf_counter() - t0, 3),
            )

        self.load()
        if seed is not None:
            torch.manual_seed(seed)

        messages = self._build_messages(prompt, history=history, intent=guard.intent)
        chat_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer([chat_text], return_tensors="pt")

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": repetition_penalty,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_k"] = top_k
            gen_kwargs["top_p"] = top_p

        with torch.inference_mode():
            out_ids = self._model.generate(**inputs, **gen_kwargs)

        prompt_len = int(inputs["input_ids"].shape[1])
        generated_ids = out_ids[0][prompt_len:]
        response_text = self._tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()

        syntax_valid: Optional[bool] = None
        syntax_error: Optional[str] = None
        extracted: Optional[str] = None
        if guard.intent == "python_code" or "```" in response_text:
            extracted = extract_python_code(response_text)
            syntax_valid, syntax_error = validate_python_syntax(response_text)

        return QwenGenerationResult(
            prompt=prompt,
            response=response_text,
            allowed=True,
            intent=guard.intent,
            guard_reason=guard.reason,
            source="qwen",
            model_id=self.model_id,
            latency_s=round(time.perf_counter() - t0, 3),
            syntax_valid=syntax_valid,
            syntax_error=syntax_error,
            extracted_code=extracted,
        )
