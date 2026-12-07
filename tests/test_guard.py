"""Tests for Python-only domain guard, AST syntax validation, and safe execution."""

from __future__ import annotations

from src.guard import (
    evaluate_prompt,
    run_python_snippet,
    validate_python_syntax,
)


def test_guard_accepts_python_code_and_qa() -> None:
    code_prompts = [
        "Write a Python function to add two numbers.",
        "Generate the code for adding two numbers.",
        "Write a function to check if a number is prime.",
        "def add(a, b):\n    return a + b",
    ]
    for prompt in code_prompts:
        res = evaluate_prompt(prompt)
        assert res.allowed is True, f"Expected allowed for: {prompt}"
        assert res.intent == "python_code"

    qa_prompts = [
        "What is the difference between a list and a tuple in Python?",
        "what is data types",
        "Explain loops and operators",
        "Explain decorators in Python.",
        "How do I fix a KeyError in Python?",
        "What does if __name__ == '__main__': do?",
    ]
    for prompt in qa_prompts:
        res = evaluate_prompt(prompt)
        assert res.allowed is True, f"Expected allowed for: {prompt}"
        assert res.intent == "python_qa"

    # Follow-up in context of an active Python conversation
    followup = evaluate_prompt(
        "give an example",
        history=[{"role": "user", "content": "what is data types"}],
    )
    assert followup.allowed is True


def test_guard_rejects_stories_other_languages_and_off_topic() -> None:
    blocked_prompts = [
        "",
        "Once upon a time there was a little cat.",
        "Write a story about a brave knight.",
        "Tell me a bedtime story.",
        "Write a poem about the rain.",
        "Write a Java program to add two numbers.",
        "Generate C++ code to sort an array.",
        "Create an HTML and CSS webpage.",
        "What is the capital of France?",
        "Tell me about the Burmese python snake habitat.",
    ]
    for prompt in blocked_prompts:
        res = evaluate_prompt(prompt)
        assert res.allowed is False, f"Expected refusal for: {prompt}"
        assert res.intent == "off_topic"
        assert res.refusal_message is not None


def test_guard_allows_python_comparison_or_conversion() -> None:
    res = evaluate_prompt("What is the difference between Python and Java?")
    assert res.allowed is True
    assert res.intent == "python_qa"


def test_validate_python_syntax_and_safe_runner() -> None:
    valid_snippet = "```python\ndef add(a, b):\n    return a + b\nprint(add(2, 3))\n```"
    ok, err = validate_python_syntax(valid_snippet)
    assert ok is True
    assert err is None

    bad_ok, bad_err = validate_python_syntax("def broken(:\n  pass")
    assert bad_ok is False
    assert bad_err is not None

    out = run_python_snippet(valid_snippet)
    assert out["ok"] is True
    assert str(out["stdout"]).strip() == "5"

    unsafe = run_python_snippet("import os\nprint(os.listdir('.'))")
    assert unsafe["ok"] is False
    assert "Blocked unsafe module import" in str(unsafe["stderr"])


def test_retriever_and_reliability_check() -> None:
    from src.retriever import PythonCorpusRetriever, is_slm_output_reliable

    retriever = PythonCorpusRetriever()
    m1 = retriever.search("generate a code for adding two numbers", preferred_category="python_code")
    assert m1 is not None
    assert "add" in m1.response.lower()

    m2 = retriever.search(
        "What is the difference between a list and a tuple in Python?",
        preferred_category="python_qa",
    )
    assert m2 is not None
    assert "tuple" in m2.response.lower() and "list" in m2.response.lower()

    assert (
        is_slm_output_reliable(
            "Write a Python function to add two numbers.",
            "```python\ndef add_numbers(a, b):\n    return a + b\n```",
            "python_code",
        )
        is True
    )
    assert (
        is_slm_output_reliable(
            "generate a code for adding two numbers",
            "In Python, `sum()` returns a new list",
            "python_code",
        )
        is False
    )
    assert (
        is_slm_output_reliable(
            "What is the difference between a list and a tuple in Python?",
            "`list.append(x, 2))",
            "python_qa",
        )
        is False
    )


def test_qwen_backend_guard_and_messages() -> None:
    from src.qwen_backend import PYTHON_ONLY_SYSTEM_PROMPT, QwenPythonGenerator

    qwen = QwenPythonGenerator()
    # Guard must refuse non-Python prompts immediately without loading weights
    refusal = qwen.generate_response("Write a story about a magic dragon.")
    assert refusal.allowed is False
    assert refusal.intent == "off_topic"
    assert refusal.source == "guard"
    assert qwen.is_loaded() is False

    msgs = qwen._build_messages(
        "Now add type hints",
        history=[{"role": "user", "content": "Write add(a, b)"}, {"role": "assistant", "content": "def add(a, b): return a + b"}],
    )
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == PYTHON_ONLY_SYSTEM_PROMPT
    assert msgs[-1] == {"role": "user", "content": "Now add type hints"}
