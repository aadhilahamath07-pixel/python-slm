"""Tests for PySLM Python dataset curation, validation, deduplication, and splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import DataConfig
from src.data import (
    build_splits_from_iterators,
    clean_text,
    filter_and_dedup_examples,
    load_jsonl_split,
    save_jsonl_split,
    verify_no_split_leakage,
)
from src.guard import validate_python_syntax
from src.python_corpus import PythonExample, build_curated_corpus


def test_clean_text_preserves_indentation() -> None:
    assert clean_text(None) is None
    assert clean_text("") is None
    assert clean_text("12345 !@#") is None
    assert clean_text("Bad glyph \ufffd text") is None

    code = "def add(a, b):   \r\n    return a + b  \r\n\r\n\r\nprint(add(1, 2))  "
    assert clean_text(code) == "def add(a, b):\n    return a + b\n\nprint(add(1, 2))"


def test_curated_corpus_has_valid_python_code_and_refusals() -> None:
    corpus = build_curated_corpus(seed=42)
    code_items = [e for e in corpus if e.category == "python_code"]
    qa_items = [e for e in corpus if e.category == "python_qa"]
    refusal_items = [e for e in corpus if e.category == "refusal"]

    assert len(code_items) > 30
    assert len(qa_items) > 20
    assert len(refusal_items) >= 15

    for item in code_items:
        ok, err = validate_python_syntax(item.response)
        assert ok, f"Invalid Python code in curated corpus for '{item.prompt}': {err}"


def test_filter_and_dedup_rejects_non_python_and_bad_syntax() -> None:
    records = [
        {"prompt": "Write a story about a dog.", "response": "Once upon a time..."},
        {
            "prompt": "Write a Python function to add two numbers.",
            "response": "```python\ndef add(a, b):\n    return a + b\n```",
        },
        {
            "prompt": "Write a Python function to add two numbers.",  # Duplicate prompt
            "response": "```python\ndef add(x, y):\n    return x + y\n```",
        },
        {
            "prompt": "Write a Python function to multiply two numbers.",
            "response": "```python\ndef mul(a, b)\n    return a * b\n```",  # Syntax error
        },
    ]
    out = filter_and_dedup_examples(records, target_count=10, min_chars=10, max_chars=2000)
    assert len(out) == 1
    assert out[0].prompt == "Write a Python function to add two numbers."


def test_build_splits_prevents_leakage() -> None:
    corpus = build_curated_corpus(seed=7)
    cfg = DataConfig(num_train_examples=40, num_val_examples=10, num_test_examples=10)
    train, val, test = build_splits_from_iterators(corpus, cfg)

    assert len(train) == 40
    assert len(val) == 10
    assert len(test) == 10
    verify_no_split_leakage(train, val, test)


def test_verify_no_split_leakage_raises() -> None:
    dup = PythonExample("Write Python add function.", "def add(a, b): return a + b", "python_code")
    with pytest.raises(ValueError, match="leakage"):
        verify_no_split_leakage([dup], [dup], [])


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    items = [
        PythonExample("Write Python add.", "def add(a, b): return a + b", "python_code"),
        PythonExample("What is PEP 8?", "Python style guide.", "python_qa"),
    ]
    out = save_jsonl_split(items, tmp_path / "train.jsonl")
    loaded = load_jsonl_split(out)
    assert len(loaded) == 2
    assert loaded[0]["prompt"] == "Write Python add."
    assert "<|prompt|>" in loaded[0]["text"]
    assert "<|response|>" in loaded[0]["text"]
