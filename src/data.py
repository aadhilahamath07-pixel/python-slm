"""Dataset preparation, formatting, cleaning, deduplication, and splitting for PySLM.

Builds leakage-free train, validation, and test splits of Python code generation,
Python Q&A, and non-Python refusal examples. Supports:
1. Offline curated + parameterized Python corpus (`dataset_source="curated"`)
2. Streaming Hugging Face Python instruction datasets (`dataset_source="huggingface"`)
3. Hybrid combination (`dataset_source="hybrid"`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from src.config import (
    PROMPT_TOKEN,
    RESPONSE_TOKEN,
    SUBSET_PRESET_COUNTS,
    DataConfig,
    ProjectConfig,
    SubsetPreset,
    get_config,
)
from src.guard import REFUSAL_MESSAGE, evaluate_prompt, validate_python_syntax
from src.python_corpus import PythonExample, build_curated_corpus

_HORIZONTAL_WS_RE = re.compile(r"[^\S\r\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def format_training_text(prompt: str, response: str) -> str:
    """Format a prompt-response pair using PySLM's structured turn markers."""
    return f"<bos>{PROMPT_TOKEN}\n{prompt.strip()}\n{RESPONSE_TOKEN}\n{response.strip()}<eos>"


def clean_text(text: Any) -> Optional[str]:
    """Clean and normalize a text string while preserving Python indentation."""
    if not isinstance(text, str):
        return None
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    if "\ufffd" in cleaned:
        return None
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Preserve leading indentation for Python code; strip only trailing whitespace per line
    lines = [line.rstrip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()
    if not cleaned or not any(ch.isalpha() for ch in cleaned):
        return None
    return cleaned


def example_hash(prompt: str, response: str = "") -> str:
    """Return a stable SHA-256 digest of normalized prompt+response for deduplication."""
    norm_p = " ".join(prompt.lower().split())
    norm_r = " ".join(response.lower().split())
    payload = f"{norm_p}||{norm_r}" if response else norm_p
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _record_to_example(record: dict[str, Any]) -> Optional[PythonExample]:
    """Convert a raw Hugging Face or JSON record into a validated PythonExample."""
    if "prompt" in record and "response" in record:
        prompt = clean_text(record.get("prompt"))
        response = clean_text(record.get("response"))
        category = str(record.get("category", "python_code"))
    elif "instruction" in record and "output" in record:
        inst = clean_text(record.get("instruction"))
        inp = clean_text(record.get("input"))
        prompt = f"{inst}\nInput: {inp}" if (inst and inp) else inst
        response = clean_text(record.get("output"))
        category = "python_code"
    else:
        return None

    if not prompt or not response:
        return None

    # Enforce Python-only relevance on non-refusal records
    if category != "refusal":
        guard = evaluate_prompt(prompt)
        if not guard.allowed:
            return None
        category = guard.intent
        # If code fences are present, ensure valid Python syntax
        if "```" in response or response.lstrip().startswith(("def ", "class ", "import ", "from ")):
            ok, _ = validate_python_syntax(response)
            if not ok:
                return None

    return PythonExample(
        prompt=prompt,
        response=response,
        category=category,  # type: ignore[arg-type]
    )


def filter_and_dedup_examples(
    records: Iterable[dict[str, Any] | PythonExample],
    target_count: int,
    min_chars: int = 20,
    max_chars: int = 2_000,
    seen_hashes: Optional[set[str]] = None,
) -> list[PythonExample]:
    """Stream records, validate Python relevance/syntax, filter by length, and deduplicate."""
    if seen_hashes is None:
        seen_hashes = set()

    collected: list[PythonExample] = []
    for item in records:
        if len(collected) >= target_count:
            break
        if isinstance(item, PythonExample):
            ex = item
        else:
            ex = _record_to_example(item)
        if ex is None:
            continue

        formatted = format_training_text(ex.prompt, ex.response)
        if len(formatted) < min_chars or len(formatted) > max_chars:
            continue

        digest = example_hash(ex.prompt)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        collected.append(ex)

    return collected


def stream_hf_python_dataset(
    dataset_name: str,
    split: str = "train",
    seed: int = 42,
    shuffle_buffer: int = 2_000,
) -> Iterator[dict[str, Any]]:
    """Stream a Hugging Face Python dataset without loading it fully into RAM."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required for Hugging Face streaming."
        ) from exc

    ds = load_dataset(dataset_name, split=split, streaming=True)
    if shuffle_buffer > 0:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    for row in ds:
        yield row


def _expand_curated_with_templates(
    base_examples: list[PythonExample],
    total_needed: int,
    seed: int = 42,
) -> list[PythonExample]:
    """Deterministically build diverse variations if total_needed exceeds base catalog."""
    if len(base_examples) >= total_needed:
        return base_examples[:total_needed]

    rng = random.Random(seed)
    expanded = list(base_examples)
    seen_prompts = {example_hash(e.prompt) for e in expanded}

    # Generate diverse parameterized Python coding problems (math, lists, strings, dicts)
    func_names = ["compute", "solve", "calc", "run_task", "process"]
    templates = [
        (
            "Write a Python function to add {a} and {b} or any two numbers.",
            "```python\ndef add_values(x: float = {a}, y: float = {b}) -> float:\n    return x + y\n\nprint(add_values())\n```",
            "python_code",
        ),
        (
            "Generate Python code to check if {a} is divisible by {b}.",
            "```python\ndef is_divisible(num: int = {a}, divisor: int = {b}) -> bool:\n    return divisor != 0 and num % divisor == 0\n\nprint(is_divisible())\n```",
            "python_code",
        ),
        (
            "Write a Python function to calculate the area of a rectangle with width {a} and height {b}.",
            "```python\ndef rectangle_area(width: float = {a}, height: float = {b}) -> float:\n    return width * height\n\nprint(rectangle_area())\n```",
            "python_code",
        ),
        (
            "Generate a Python loop to print multiples of {b} up to {limit}.",
            "```python\ndef multiples(step: int = {b}, limit: int = {limit}) -> list[int]:\n    return [i for i in range(step, limit + 1, step)]\n\nprint(multiples())\n```",
            "python_code",
        ),
        (
            "Write a Python function to find the average of {a}, {b}, and {c}.",
            "```python\ndef average_three(x: float = {a}, y: float = {b}, z: float = {c}) -> float:\n    return (x + y + z) / 3\n\nprint(average_three())\n```",
            "python_code",
        ),
    ]
    qa_templates = [
        (
            "In Python, what is the output type of `{a} / {b}` compared to `{a} // {b}`?",
            "In Python 3, `{a} / {b}` performs true float division (returning a `float`), whereas `{a} // {b}` performs floor division (returning an `int` when both operands are integers).",
            "python_qa",
        ),
        (
            "How does `range({b}, {limit})` behave in Python?",
            "`range({b}, {limit})` produces integers starting at `{b}` up to `{limit} - 1` lazily without allocating a full list in memory.",
            "python_qa",
        ),
        (
            "What does `{a} % {b}` calculate in Python?",
            "The modulo operator `%` in Python returns the remainder after dividing `{a}` by `{b}`, which is useful for even/odd and divisibility checks.",
            "python_qa",
        ),
        (
            "What is the time complexity of checking `x in s` when `s` is a Python `set` vs a `list` of size {limit}?",
            "In Python, `x in s` on a `set` is average O(1) via hashing, whereas on a `list` of {limit} items it is O(n) linear scan.",
            "python_qa",
        ),
    ]
    refusal_subjects = [
        "a lost astronaut",
        "a talking fox",
        "a medieval castle",
        "a golden compass",
        "a rainy mountain village",
        "a pirate ship",
        "a sleepy kitten",
        "a time traveler",
    ]
    other_langs = ["Java", "C++", "JavaScript", "Rust", "Ruby", "PHP", "Go", "Swift"]
    other_tasks = ["add two numbers", "sort a list", "reverse a string", "build a web page"]

    idx = 0
    while len(expanded) < total_needed and idx < total_needed * 10:
        idx += 1
        a = rng.randint(2, 150)
        b = rng.randint(2, 50)
        c = rng.randint(2, 100)
        limit = b * rng.randint(3, 10)
        if idx % 8 == 0:
            subj = refusal_subjects[idx % len(refusal_subjects)]
            prompt = f"Write a short story about {subj} ({idx})."
            resp = REFUSAL_MESSAGE
            cat = "refusal"
        elif idx % 9 == 0:
            lang = other_langs[idx % len(other_langs)]
            task = other_tasks[(idx // len(other_langs)) % len(other_tasks)]
            prompt = f"Write a {lang} program to {task} (example {idx})."
            resp = REFUSAL_MESSAGE
            cat = "refusal"
        elif idx % 3 == 0:
            tmpl_p, tmpl_r, cat = qa_templates[idx % len(qa_templates)]
            prompt = tmpl_p.format(a=a, b=b, c=c, limit=limit)
            resp = tmpl_r.format(a=a, b=b, c=c, limit=limit)
        else:
            tmpl_p, tmpl_r, cat = templates[idx % len(templates)]
            _ = func_names[idx % len(func_names)]
            prompt = tmpl_p.format(a=a, b=b, c=c, limit=limit)
            resp = tmpl_r.format(a=a, b=b, c=c, limit=limit)

        digest = example_hash(prompt)
        if digest not in seen_prompts:
            seen_prompts.add(digest)
            expanded.append(PythonExample(prompt=prompt, response=resp, category=cat))  # type: ignore[arg-type]

    rng.shuffle(expanded)
    return expanded[:total_needed]


def get_processed_dir(cfg: ProjectConfig) -> Path:
    """Return the preset-specific processed dataset directory."""
    return Path(cfg.paths.data_processed_dir) / cfg.data.subset_preset


def save_jsonl_split(examples: list[PythonExample], path: Path) -> Path:
    """Write examples as JSONL with prompt, response, category, and formatted text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            row = {
                "prompt": ex.prompt,
                "response": ex.response,
                "category": ex.category,
                "text": format_training_text(ex.prompt, ex.response),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_jsonl_split(path: Path) -> list[dict[str, str]]:
    """Load structured examples from a JSONL split file."""
    if not path.exists():
        raise FileNotFoundError(f"Processed split not found: {path}")
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def verify_no_split_leakage(
    train_examples: list[PythonExample],
    val_examples: list[PythonExample],
    test_examples: list[PythonExample],
) -> None:
    """Raise ValueError if any prompt appears in more than one split."""
    train_hashes = {example_hash(e.prompt) for e in train_examples}
    val_hashes = {example_hash(e.prompt) for e in val_examples}
    test_hashes = {example_hash(e.prompt) for e in test_examples}

    if train_hashes & val_hashes:
        raise ValueError("Data leakage detected between train and validation splits.")
    if train_hashes & test_hashes:
        raise ValueError("Data leakage detected between train and test splits.")
    if val_hashes & test_hashes:
        raise ValueError("Data leakage detected between validation and test splits.")


def build_splits_from_iterators(
    records_iter: Iterable[dict[str, Any] | PythonExample],
    data_cfg: DataConfig,
) -> tuple[list[PythonExample], list[PythonExample], list[PythonExample]]:
    """Build leakage-free train, validation, and test splits from a record stream."""
    total_needed = (
        data_cfg.num_train_examples
        + data_cfg.num_val_examples
        + data_cfg.num_test_examples
    )
    seen_hashes: set[str] = set()
    unique = filter_and_dedup_examples(
        records_iter,
        target_count=total_needed,
        min_chars=data_cfg.min_chars,
        max_chars=data_cfg.max_chars,
        seen_hashes=seen_hashes,
    )

    rng = random.Random(data_cfg.seed)
    rng.shuffle(unique)

    n_val = min(data_cfg.num_val_examples, max(1, len(unique) // 10))
    n_test = min(data_cfg.num_test_examples, max(1, len(unique) // 10))
    if len(unique) >= total_needed:
        n_val = data_cfg.num_val_examples
        n_test = data_cfg.num_test_examples

    val_examples = unique[:n_val]
    test_examples = unique[n_val : n_val + n_test]
    train_examples = unique[n_val + n_test : n_val + n_test + data_cfg.num_train_examples]

    verify_no_split_leakage(train_examples, val_examples, test_examples)
    return train_examples, val_examples, test_examples


def prepare_dataset(
    cfg: ProjectConfig,
    force: bool = False,
) -> dict[str, Any]:
    """Build, validate, split, and save the Python-only SLM dataset locally."""
    cfg.paths.ensure_dirs()
    out_dir = get_processed_dir(cfg)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    test_path = out_dir / "test.jsonl"
    stats_path = out_dir / "dataset_stats.json"

    if (
        not force
        and train_path.exists()
        and val_path.exists()
        and test_path.exists()
        and stats_path.exists()
    ):
        return json.loads(stats_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    total_needed = (
        cfg.data.num_train_examples
        + cfg.data.num_val_examples
        + cfg.data.num_test_examples
    )

    source = cfg.data.dataset_source
    records: list[dict[str, Any] | PythonExample] = []

    if source in {"curated", "hybrid"}:
        curated = build_curated_corpus(seed=cfg.data.seed)
        if source == "curated":
            curated = _expand_curated_with_templates(
                curated, total_needed=total_needed, seed=cfg.data.seed
            )
        records.extend(curated)

    if source in {"huggingface", "hybrid"}:
        hf_stream = stream_hf_python_dataset(
            cfg.data.hf_dataset_name,
            split="train",
            seed=cfg.data.seed,
            shuffle_buffer=2_000,
        )
        # Interleave HF records up to remaining need
        for row in hf_stream:
            records.append(row)
            if len(records) >= total_needed * 2:
                break

    train_ex, val_ex, test_ex = build_splits_from_iterators(records, cfg.data)

    save_jsonl_split(train_ex, train_path)
    save_jsonl_split(val_ex, val_path)
    save_jsonl_split(test_ex, test_path)

    def _cat_counts(items: list[PythonExample]) -> dict[str, int]:
        counts: dict[str, int] = {"python_code": 0, "python_qa": 0, "refusal": 0}
        for item in items:
            counts[item.category] = counts.get(item.category, 0) + 1
        return counts

    elapsed = time.perf_counter() - t0
    stats = {
        "dataset_source": cfg.data.dataset_source,
        "subset_preset": cfg.data.subset_preset,
        "train_count": len(train_ex),
        "val_count": len(val_ex),
        "test_count": len(test_ex),
        "train_categories": _cat_counts(train_ex),
        "val_categories": _cat_counts(val_ex),
        "test_categories": _cat_counts(test_ex),
        "elapsed_seconds": round(elapsed, 2),
        "output_dir": str(out_dir),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a cleaned, leakage-free Python code & Q&A dataset for PySLM."
    )
    parser.add_argument(
        "--preset",
        choices=list(SUBSET_PRESET_COUNTS.keys()),
        default="small",
        help="Dataset size preset (smoke, small, medium, full). Default: small.",
    )
    parser.add_argument(
        "--source",
        choices=["curated", "huggingface", "hybrid"],
        default="curated",
        help="Dataset source mode. Default: curated (offline-ready).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing processed split files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preset: SubsetPreset = args.preset
    cfg = get_config("smoke" if preset == "smoke" else "v2")
    cfg.data.apply_preset(preset)
    cfg.data.dataset_source = args.source

    print(
        f"Preparing PySLM dataset preset='{preset}' source='{args.source}' "
        f"(train={cfg.data.num_train_examples:,}, val={cfg.data.num_val_examples:,}, "
        f"test={cfg.data.num_test_examples:,})..."
    )
    stats = prepare_dataset(cfg, force=args.force)
    print("Dataset ready:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
