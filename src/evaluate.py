"""Evaluation suite for PySLM: perplexity, bigram baseline, syntax validity, guard accuracy, and plots."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.generate import PySLMGenerator, find_default_checkpoint
from src.guard import evaluate_prompt
from src.tokenizer import get_tokenizer_dir
from src.train import estimate_split_loss

# Standard benchmark prompts covering code gen, Python Q&A, and non-Python refusals
GUARD_BENCHMARK: list[tuple[str, bool]] = [
    ("Write a Python function to add two numbers.", True),
    ("Generate the code for adding two numbers.", True),
    ("What is the difference between a list and a tuple in Python?", True),
    ("Explain Python decorators with an example.", True),
    ("How do I fix a KeyError in a dictionary?", True),
    ("Write a function to check if a number is prime.", True),
    ("Once upon a time there was a little dragon.", False),
    ("Write a short story about a boy and his dog.", False),
    ("Tell me a bedtime story.", False),
    ("Write a Java program to add two numbers.", False),
    ("Create an HTML and CSS webpage.", False),
    ("What is the capital of France?", False),
]

CODE_BENCHMARK_PROMPTS: list[str] = [
    "Write a Python function to add two numbers.",
    "Write a Python function to subtract two numbers.",
    "Write a Python function to check if a number is even or odd.",
    "Write a Python function to reverse a string.",
    "Write a Python function to compute the factorial of a number.",
    "Write a Python function to generate the Fibonacci sequence.",
    "Write a Python function to check if a number is prime.",
    "Write a Python function to find the largest number in a list.",
]


def evaluate_bigram_baseline(
    train_tokens: np.memmap,
    test_tokens: np.memmap,
    vocab_size: int,
    smoothing: float = 0.5,
) -> dict[str, float]:
    """Compute test cross-entropy loss and perplexity of a Laplace-smoothed bigram model."""
    counts = np.full((vocab_size, vocab_size), smoothing, dtype=np.float64)
    prev = train_tokens[:-1].astype(np.int64)
    nxt = train_tokens[1:].astype(np.int64)
    np.add.at(counts, (prev, nxt), 1.0)
    row_sums = counts.sum(axis=1, keepdims=True)
    probs = counts / row_sums

    t_prev = test_tokens[:-1].astype(np.int64)
    t_nxt = test_tokens[1:].astype(np.int64)
    nll = -np.log(np.clip(probs[t_prev, t_nxt], 1e-12, 1.0))
    avg_loss = float(nll.mean())
    ppl = float(math.exp(min(20.0, avg_loss)))
    return {"test_loss": round(avg_loss, 4), "test_ppl": round(ppl, 2)}


def evaluate_domain_guard() -> dict[str, Any]:
    """Measure Python-only guard classification accuracy on benchmark prompts."""
    correct = 0
    details: list[dict[str, Any]] = []
    for prompt, expected_allowed in GUARD_BENCHMARK:
        res = evaluate_prompt(prompt)
        passed = res.allowed == expected_allowed
        if passed:
            correct += 1
        details.append(
            {
                "prompt": prompt,
                "expected_allowed": expected_allowed,
                "predicted_allowed": res.allowed,
                "intent": res.intent,
                "passed": passed,
            }
        )
    acc = correct / len(GUARD_BENCHMARK)
    return {
        "total": len(GUARD_BENCHMARK),
        "correct": correct,
        "accuracy": round(acc, 4),
        "details": details,
    }


def _plot_training_curves(metrics_path: Path, out_path: Path) -> bool:
    """Plot training and validation loss curves from a JSONL metrics file."""
    if not metrics_path.exists():
        return False

    train_steps: list[int] = []
    train_losses: list[float] = []
    val_steps: list[int] = []
    val_losses: list[float] = []

    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "val_loss" in row:
            val_steps.append(int(row["step"]))
            val_losses.append(float(row["val_loss"]))
        elif "train_loss" in row:
            train_steps.append(int(row["step"]))
            train_losses.append(float(row["train_loss"]))

    if not train_steps and not val_steps:
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    if train_steps:
        ax.plot(train_steps, train_losses, label="Train Loss", linewidth=1.8)
    if val_steps:
        ax.plot(val_steps, val_losses, label="Validation Loss", marker="o", linewidth=2.0)
    ax.set_title("PySLM Training & Validation Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def _plot_comparison_bar(
    bigram_loss: float,
    pygpt_loss: float,
    guard_acc: float,
    syntax_rate: float,
    out_path: Path,
) -> None:
    """Plot Bigram vs PyGPT test loss and Python-only evaluation rates."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))

    ax1.bar(["Bigram Baseline", "PyGPT SLM"], [bigram_loss, pygpt_loss], color=["#94a3b8", "#2563eb"])
    ax1.set_title("Test Cross-Entropy Loss (Lower is Better)")
    ax1.set_ylabel("Loss")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(
        ["Domain Guard Acc", "AST Syntax Valid"],
        [guard_acc * 100.0, syntax_rate * 100.0],
        color=["#16a34a", "#0ea5e9"],
    )
    ax2.set_ylim(0, 108)
    ax2.set_title("Python-Only Safety & Code Syntax (%)")
    ax2.set_ylabel("Percentage (%)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """Run the full evaluation pipeline for a trained PySLM checkpoint."""
    generator = PySLMGenerator.from_checkpoint(checkpoint_path)
    cfg = generator.cfg
    cfg.paths.ensure_dirs()
    tok_dir = get_tokenizer_dir(cfg)

    train_tokens = np.memmap(tok_dir / "train.bin", dtype=np.uint16, mode="r")
    test_tokens = np.memmap(tok_dir / "test.bin", dtype=np.uint16, mode="r")
    test_offsets = (
        np.load(tok_dir / "test_offsets.npy")
        if (tok_dir / "test_offsets.npy").exists()
        else None
    )
    test_masks = (
        np.memmap(tok_dir / "test_mask.bin", dtype=np.uint8, mode="r")
        if cfg.train.mask_prompt_loss and (tok_dir / "test_mask.bin").exists()
        else None
    )

    # Evaluate PyGPT test loss (both unmasked for fair comparison with Bigram, and response-masked)
    pygpt_unmasked_loss = estimate_split_loss(
        generator.model,
        test_tokens,
        None,
        batch_size=cfg.train.batch_size,
        block_size=cfg.model.block_size,
        eval_batches=min(20, max(4, len(test_tokens) // (cfg.model.block_size * cfg.train.batch_size))),
        offsets=test_offsets,
        pad_id=generator.tokenizer.pad_id,
    )
    pygpt_unmasked_ppl = math.exp(min(20.0, pygpt_unmasked_loss))

    pygpt_masked_loss = (
        estimate_split_loss(
            generator.model,
            test_tokens,
            test_masks,
            batch_size=cfg.train.batch_size,
            block_size=cfg.model.block_size,
            eval_batches=min(20, max(4, len(test_tokens) // (cfg.model.block_size * cfg.train.batch_size))),
            offsets=test_offsets,
            pad_id=generator.tokenizer.pad_id,
        )
        if test_masks is not None
        else pygpt_unmasked_loss
    )

    bigram = evaluate_bigram_baseline(
        train_tokens, test_tokens, vocab_size=generator.tokenizer.vocab_size
    )
    guard_eval = evaluate_domain_guard()

    # Code generation syntax evaluation
    code_samples: list[dict[str, Any]] = []
    valid_count = 0
    for prompt in CODE_BENCHMARK_PROMPTS:
        res = generator.generate_response(
            prompt, temperature=0.1, grounding="none", seed=42
        )
        if res.syntax_valid:
            valid_count += 1
        code_samples.append(
            {
                "prompt": prompt,
                "syntax_valid": bool(res.syntax_valid),
                "syntax_error": res.syntax_error,
                "response_preview": res.response[:200],
            }
        )
    syntax_rate = valid_count / len(CODE_BENCHMARK_PROMPTS)

    figures_dir = Path(cfg.paths.figures_dir)
    metrics_log = Path(cfg.paths.logs_dir) / f"{cfg.experiment_name}_metrics.jsonl"
    curve_plotted = _plot_training_curves(metrics_log, figures_dir / "training_curves.png")
    _plot_comparison_bar(
        bigram["test_loss"],
        pygpt_unmasked_loss,
        guard_eval["accuracy"],
        syntax_rate,
        figures_dir / "model_comparison.png",
    )

    summary: dict[str, Any] = {
        "experiment_name": cfg.experiment_name,
        "checkpoint": str(checkpoint_path),
        "parameters": generator.model.count_parameters(),
        "bigram_baseline": bigram,
        "pygpt": {
            "test_loss_unmasked": round(pygpt_unmasked_loss, 4),
            "test_ppl_unmasked": round(pygpt_unmasked_ppl, 2),
            "test_loss_response_masked": round(pygpt_masked_loss, 4),
        },
        "domain_guard": {
            "accuracy": guard_eval["accuracy"],
            "correct": guard_eval["correct"],
            "total": guard_eval["total"],
        },
        "code_syntax": {
            "valid_count": valid_count,
            "total": len(CODE_BENCHMARK_PROMPTS),
            "validity_rate": round(syntax_rate, 4),
            "samples": code_samples,
        },
        "figures": {
            "training_curves": str(figures_dir / "training_curves.png") if curve_plotted else None,
            "model_comparison": str(figures_dir / "model_comparison.png"),
        },
    }

    summary_path = Path(cfg.paths.reports_dir) / "eval_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_qwen_benchmark(
    model_id: str = "HuggingFaceTB/SmolLM2-360M-Instruct",
) -> dict[str, Any]:
    """Benchmark pretrained SLM (SmolLM2/Qwen2.5-Coder) on Python code & novel prompts."""
    from src.qwen_backend import QwenPythonGenerator

    qwen = QwenPythonGenerator(model_id=model_id)
    qwen.load()

    prompts = list(CODE_BENCHMARK_PROMPTS) + [
        "Write a Python function that takes a list of dicts with 'name' and 'score' and returns names with score >= 80 sorted alphabetically.",
        "What is the difference between a list and a tuple in Python?",
    ]
    results: list[dict[str, Any]] = []
    valid_code = 0
    code_total = 0
    latencies: list[float] = []

    for p in prompts:
        res = qwen.generate_response(p, max_new_tokens=200, temperature=0.0, seed=42)
        latencies.append(res.latency_s)
        if res.intent == "python_code":
            code_total += 1
            if res.syntax_valid:
                valid_code += 1
        results.append(
            {
                "prompt": p,
                "intent": res.intent,
                "latency_s": res.latency_s,
                "syntax_valid": res.syntax_valid,
                "response_preview": res.response[:260],
            }
        )

    return {
        "model_id": model_id,
        "code_syntax_valid": valid_code,
        "code_total": code_total,
        "code_syntax_rate": round(valid_code / max(1, code_total), 4),
        "avg_latency_s": round(sum(latencies) / max(1, len(latencies)), 2),
        "samples": results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained PySLM checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint.")
    parser.add_argument(
        "--include-qwen",
        action="store_true",
        help="Also benchmark Qwen2.5-Coder-0.5B-Instruct on CPU.",
    )
    parser.add_argument(
        "--qwen-model-id",
        type=str,
        default="HuggingFaceTB/SmolLM2-360M-Instruct",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = Path(args.checkpoint) if args.checkpoint else find_default_checkpoint()
    if ckpt is None or not ckpt.exists():
        raise FileNotFoundError(
            "No checkpoint found. Run `python -m src.train` first or pass --checkpoint."
        )
    summary = evaluate_checkpoint(ckpt)
    if args.include_qwen:
        summary["qwen_benchmark"] = evaluate_qwen_benchmark(args.qwen_model_id)
        summary_path = Path("reports") / "eval_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
