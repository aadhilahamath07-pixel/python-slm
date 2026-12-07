"""Guarded inference engine and CLI for PySLM (Python-Only Small Language Model)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import torch

from src.config import PROMPT_TOKEN, RESPONSE_TOKEN, ProjectConfig
from src.guard import (
    REFUSAL_MESSAGE,
    GuardResult,
    IntentType,
    evaluate_prompt,
    extract_python_code,
    validate_python_syntax,
)
from src.model import PyGPT
from src.retriever import PythonCorpusRetriever, is_slm_output_reliable
from src.tokenizer import BaseTokenizer, load_tokenizer


@dataclass
class GenerationResult:
    """Structured output returned by PySLMGenerator."""

    prompt: str
    response: str
    allowed: bool
    intent: IntentType
    guard_reason: str
    source: Literal["guard", "pygpt", "reference_fallback"] = "pygpt"
    raw_pygpt_response: Optional[str] = None
    syntax_valid: Optional[bool] = None
    syntax_error: Optional[str] = None
    extracted_code: Optional[str] = None


def find_default_checkpoint(checkpoints_dir: str | Path = "checkpoints") -> Optional[Path]:
    """Locate the best available PySLM checkpoint in priority order."""
    root = Path(checkpoints_dir)
    preferred = [
        root / "pyslm_v2_bpe" / "best.pt",
        root / "pyslm_v1_char" / "best.pt",
        root / "pyslm_smoke" / "best.pt",
    ]
    for path in preferred:
        if path.exists():
            return path
    found = sorted(root.glob("**/best.pt"))
    return found[0] if found else None


class PySLMGenerator:
    """Loads a trained PyGPT checkpoint and enforces Python-only generation."""

    def __init__(
        self,
        model: PyGPT,
        tokenizer: BaseTokenizer,
        cfg: ProjectConfig,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.model.eval()
        torch.set_num_threads(cfg.train.num_threads)
        self._retriever = PythonCorpusRetriever()

        self._stop_ids: set[int] = {self.tokenizer.eos_id}
        prompt_tid = self.tokenizer.token_to_id(PROMPT_TOKEN)
        if prompt_tid is not None:
            self._stop_ids.add(prompt_tid)

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path) -> "PySLMGenerator":
        """Instantiate PySLMGenerator from a saved .pt checkpoint."""
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ProjectConfig.from_dict(ckpt["config"])
        tokenizer = load_tokenizer(cfg)
        cfg.model.vocab_size = tokenizer.vocab_size
        model = PyGPT(cfg.model)
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(model=model, tokenizer=tokenizer, cfg=cfg)

    def _format_prompt(self, prompt: str) -> str:
        return f"<bos>{PROMPT_TOKEN}\n{prompt.strip()}\n{RESPONSE_TOKEN}\n"

    def _clean_decoded(self, text: str) -> str:
        for marker in ("<eos>", PROMPT_TOKEN, "<bos>", "<pad>"):
            if marker in text:
                text = text.split(marker, 1)[0]
        return text.strip()

    def generate_response(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        enforce_python_only: Optional[bool] = None,
        grounding: Literal["none", "fallback"] = "fallback",
        history: Optional[list[dict[str, str]]] = None,
        seed: Optional[int] = None,
    ) -> GenerationResult:
        """Generate a Python code/Q&A response or refuse non-Python requests."""
        guard: GuardResult = evaluate_prompt(prompt, history=history)
        strict_guard = (
            self.cfg.generation.enforce_python_only
            if enforce_python_only is None
            else enforce_python_only
        )
        if strict_guard and not guard.allowed:
            return GenerationResult(
                prompt=prompt,
                response=guard.refusal_message or REFUSAL_MESSAGE,
                allowed=False,
                intent="off_topic",
                guard_reason=guard.reason,
                source="guard",
            )

        if seed is not None:
            torch.manual_seed(seed)

        gen_cfg = self.cfg.generation
        formatted = self._format_prompt(prompt)
        prompt_ids = self.tokenizer.encode(formatted)
        # Keep prompt within block_size - 1 so at least 1 token can be generated
        if len(prompt_ids) >= self.cfg.model.block_size:
            prompt_ids = prompt_ids[-(self.cfg.model.block_size - 1) :]

        idx = torch.tensor([prompt_ids], dtype=torch.long)
        out = self.model.generate(
            idx,
            max_new_tokens=max_new_tokens or gen_cfg.max_new_tokens,
            temperature=gen_cfg.temperature if temperature is None else temperature,
            top_k=gen_cfg.top_k if top_k is None else top_k,
            top_p=gen_cfg.top_p if top_p is None else top_p,
            repetition_penalty=(
                gen_cfg.repetition_penalty
                if repetition_penalty is None
                else repetition_penalty
            ),
            stop_token_ids=self._stop_ids,
        )

        new_ids = out[0, len(prompt_ids) :].tolist()
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=False)
        cleaned = self._clean_decoded(raw_text)

        final_text = cleaned
        source: Literal["guard", "pygpt", "reference_fallback"] = "pygpt"
        if grounding == "fallback" and not is_slm_output_reliable(prompt, cleaned, guard.intent):
            match = self._retriever.search(prompt, preferred_category=guard.intent)
            if match is not None:
                final_text = match.response
                source = "reference_fallback"

        syntax_valid: Optional[bool] = None
        syntax_error: Optional[str] = None
        extracted: Optional[str] = None
        if guard.intent == "python_code" or "```" in final_text:
            extracted = extract_python_code(final_text)
            syntax_valid, syntax_error = validate_python_syntax(final_text)

        return GenerationResult(
            prompt=prompt,
            response=final_text,
            allowed=True,
            intent=guard.intent,
            guard_reason=guard.reason,
            source=source,
            raw_pygpt_response=cleaned,
            syntax_valid=syntax_valid,
            syntax_error=syntax_error,
            extracted_code=extracted,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Python code or answer Python questions using PySLM."
    )
    parser.add_argument(
        "--backend",
        choices=["pretrained", "qwen", "pygpt"],
        default=None,
        help="Model backend: 'pretrained'/'qwen' (SmolLM2/Qwen2.5-Coder, default) or 'pygpt' (2.25M).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="HuggingFaceTB/SmolLM2-360M-Instruct",
        help="Hugging Face model ID when using pretrained/qwen backend.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to PyGPT .pt checkpoint (implies --backend pygpt unless --backend is set).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt to run.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start interactive Python-only Q&A and code generation loop.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--pure-slm",
        action="store_true",
        help="For PyGPT backend: disable retrieval fallback and show raw PyGPT output only.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend = args.backend or ("pygpt" if args.checkpoint else "pretrained")

    if backend in {"pretrained", "qwen"}:
        from src.qwen_backend import QwenPythonGenerator

        generator = QwenPythonGenerator(model_id=args.model_id)
        default_prompt = "Write a Python function to add two numbers."
    else:
        ckpt = Path(args.checkpoint) if args.checkpoint else find_default_checkpoint()
        if ckpt is None or not ckpt.exists():
            raise FileNotFoundError(
                "No PyGPT checkpoint found. Run `python -m src.train` first or pass --checkpoint."
            )
        generator = PySLMGenerator.from_checkpoint(ckpt)
        default_prompt = generator.cfg.generation.prompt

    def _run_one(prompt_text: str):
        if backend in {"pretrained", "qwen"}:
            return generator.generate_response(
                prompt_text,
                max_new_tokens=args.max_new_tokens or 240,
                temperature=0.2 if args.temperature is None else args.temperature,
                top_k=40 if args.top_k is None else args.top_k,
                top_p=0.9 if args.top_p is None else args.top_p,
                seed=args.seed,
            )
        return generator.generate_response(
            prompt_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            grounding="none" if args.pure_slm else "fallback",
            seed=args.seed,
        )

    if args.chat:
        print(f"PySLM Interactive Python Assistant [{backend}] (type 'exit' to quit)")
        while True:
            try:
                user_prompt = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_prompt or user_prompt.lower() in {"exit", "quit"}:
                break
            res = _run_one(user_prompt)
            tag = "REFUSED" if not res.allowed else f"{res.intent.upper()} | {res.source}"
            print(f"\nPySLM [{tag}]>\n{res.response}")
        return

    prompt = args.prompt or default_prompt
    res = _run_one(prompt)
    if args.json:
        print(
            json.dumps(
                {
                    "backend": backend,
                    "prompt": res.prompt,
                    "allowed": res.allowed,
                    "intent": res.intent,
                    "source": res.source,
                    "guard_reason": res.guard_reason,
                    "syntax_valid": res.syntax_valid,
                    "syntax_error": res.syntax_error,
                    "response": res.response,
                    "raw_pygpt_response": getattr(res, "raw_pygpt_response", None),
                },
                indent=2,
            )
        )
    else:
        print(f"[{res.intent} | {res.source}] {res.guard_reason}")
        print(res.response)


if __name__ == "__main__":
    main()
