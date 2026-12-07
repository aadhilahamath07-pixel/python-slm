"""Python-only domain guard, AST syntax validator, and safe snippet runner.

Ensures PySLM strictly answers Python programming questions and generates
Python code only—rejecting story generation, unrelated general chat, and
requests for other programming languages.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Literal, Optional

IntentType = Literal["python_code", "python_qa", "off_topic"]

REFUSAL_MESSAGE = (
    "I am PySLM, a Python-only Small Language Model. "
    "I can only generate Python code and answer Python programming questions. "
    "I cannot generate stories, answer general non-programming questions, or write code in other languages."
)

# Explicit non-Python creative / general-purpose topics to reject unless paired with Python code intent
_CREATIVE_OR_GENERAL_RE = re.compile(
    r"\b("
    r"story|stories|fairytale|fairy\s+tale|bedtime\s+story|novel|poem|poetry|sonnet|"
    r"haiku|lyrics|song|essay|once\s+upon\s+a\s+time|tell\s+me\s+a\s+joke|joke|"
    r"riddle|horoscope|recipe|cook|cooking|weather|capital\s+of|president\s+of|"
    r"prime\s+minister|movie|cricket|football|history\s+of|geography|biography|"
    r"translate\s+to|love\s+letter|motivational\s+quote"
    r")\b",
    re.IGNORECASE,
)

# Non-Python programming languages (use lookarounds because C++/C# end with non-word chars)
_OTHER_LANG_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"java|javascript|typescript|c\+\+|cpp|c#|csharp|golang|rust|ruby|php|swift|"
    r"kotlin|scala|perl|matlab|html|css|bash|powershell|cobol|fortran|assembly|"
    r"solidity|dart|flutter|react|angular|vue|node\.js|nodejs"
    r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

# Explicit Python keywords, ecosystem libraries, and constructs
_EXPLICIT_PYTHON_RE = re.compile(
    r"\b("
    r"python|python3|py|pip|venv|virtualenv|conda|pytest|unittest|pep8|pep\s*8|"
    r"cpython|pypy|gil|global\s+interpreter\s+lock|pydantic|pandas|numpy|scipy|"
    r"pytorch|torch|tensorflow|django|flask|fastapi|streamlit|tkinter|matplotlib|"
    r"seaborn|asyncio|itertools|functools|collections|dataclasses|dataclass|"
    r"pathlib|json|pickle|sqlite3|f-string|f\s*string|kwargs|args|dunder|"
    r"lambda|elif|yield|enumerate|isinstance|issubclass|classmethod|staticmethod|"
    r"property|decorator|decorators|generator|generators|comprehension|"
    r"list\s+comprehension|dict\s+comprehension|set\s+comprehension|tuple|tuples|"
    r"dictionary|dictionaries|indentationerror|syntaxerror|typeerror|valueerror|"
    r"keyerror|indexerror|attributeerror|importerror|modulenotfounderror|"
    r"zerodivisionerror|recursionerror|traceback|__init__|__name__|__main__|__str__|"
    r"__repr__|__len__|__getitem__|try\s*/?\s*except|with\s+open|slicing|slice"
    r")\b",
    re.IGNORECASE,
)

# Generic programming/coding terms treated as Python when no other language is requested
_CODING_INTENT_RE = re.compile(
    r"\b("
    r"code|program|script|function|method|class|object|module|package|library|"
    r"variable|variables|constant|loop|loops|for\s+loop|while\s+loop|if\s+else|"
    r"conditional|recursion|recursive|algorithm|data\s+structure|array|list|"
    r"stack|queue|linked\s+list|binary\s+tree|graph|hash\s*map|set|string|"
    r"integer|float|boolean|regex|regular\s+expression|file\s+handling|read\s+file|"
    r"write\s+file|exception|exceptions|error\s+handling|inheritance|polymorphism|"
    r"encapsulation|abstraction|oop|object\s+oriented|sorting|sort|binary\s+search|"
    r"linear\s+search|bubble\s+sort|merge\s+sort|quick\s+sort|factorial|fibonacci|"
    r"palindrome|prime|even|odd|gcd|lcm|armstrong|anagram|sum|average|mean|"
    r"median|add\s+two\s+numbers|multiply|divide|subtract|swap|reverse|count|"
    r"duplicate|duplicates|merge|flatten|matrix|transpose|csv|api|http|debug|"
    r"syntax|compile|interpreter|compile|runtime|time\s+complexity|big\s*o|"
    r"write\s+a\s+function|generate\s+(?:the\s+)?code|create\s+a\s+program|"
    r"implement|snippet"
    r")\b",
    re.IGNORECASE,
)

# Cues specifically for code generation vs conceptual Q&A
_CODE_GEN_RE = re.compile(
    r"\b("
    r"write|generate|create|implement|build|make|give\s+me\s+(?:a\s+)?(?:code|program|function|script)|"
    r"code\s+for|code\s+to|program\s+to|program\s+for|function\s+to|function\s+for|"
    r"script\s+to|script\s+for|snippet|fix\s+(?:this|my)\s+code|debug\s+(?:this|my)"
    r")\b",
    re.IGNORECASE,
)

_QA_RE = re.compile(
    r"\b("
    r"what\s+is|what\s+are|how\s+does|how\s+do|how\s+to|why\s+does|why\s+is|"
    r"explain|difference\s+between|compare|when\s+to\s+use|can\s+you\s+explain|"
    r"meaning\s+of|define|describe|tell\s+me\s+about"
    r")\b",
    re.IGNORECASE,
)

# Cues that user pasted Python code directly
_PYTHON_SYNTAX_CUE_RE = re.compile(
    r"(^|\n)\s*(def\s+\w+\s*\(|class\s+\w+\s*[:(]|import\s+\w+|from\s+\w+\s+import\s+|print\s*\(|if\s+__name__\s*==)"
)

# Animal/snake false-positive check: "python snake", "ball python", "burmese python", etc.
_SNAKE_CONTEXT_RE = re.compile(
    r"\b(snake|reptile|ball\s+python|burmese\s+python|reticulated\s+python|pet\s+python|eat|habitat|venomous|bite)\b",
    re.IGNORECASE,
)

# Blocked modules/builtins for safe preview execution
_DANGEROUS_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "requests",
        "pathlib",
        "ctypes",
        "importlib",
        "multiprocessing",
        "threading",
        "pty",
        "signal",
        "tempfile",
        "glob",
        "webbrowser",
    }
)
_DANGEROUS_CALLS = frozenset(
    {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "exit", "quit"}
)


@dataclass(frozen=True)
class GuardResult:
    """Result of Python-only domain classification."""

    allowed: bool
    intent: IntentType
    reason: str
    refusal_message: Optional[str] = None


def _looks_like_python_code(text: str) -> bool:
    """Return True if the text contains valid Python syntax with Python constructs."""
    if not _PYTHON_SYNTAX_CUE_RE.search(text):
        return False
    try:
        ast.parse(text)
        return True
    except SyntaxError:
        return True  # Still clearly Python syntax (e.g. user asking to debug broken Python)


def evaluate_prompt(prompt: str) -> GuardResult:
    """Classify a user prompt as python_code, python_qa, or off_topic.

    Strict Python-only policy:
    - Rejects story generation, creative writing, general trivia, and snake questions.
    - Rejects requests to write/explain code in other languages unless comparing with
      or converting to Python.
    - Allows explicit Python questions/code tasks and generic programming prompts
      (e.g. 'generate the code for adding two numbers') since PySLM targets Python.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        return GuardResult(
            allowed=False,
            intent="off_topic",
            reason="Empty prompt.",
            refusal_message=REFUSAL_MESSAGE,
        )

    cleaned = prompt.strip()
    has_explicit_python = bool(_EXPLICIT_PYTHON_RE.search(cleaned))
    has_snake_context = bool(_SNAKE_CONTEXT_RE.search(cleaned))
    has_creative_or_general = bool(_CREATIVE_OR_GENERAL_RE.search(cleaned))
    has_other_lang = bool(_OTHER_LANG_RE.search(cleaned))
    has_coding_intent = bool(_CODING_INTENT_RE.search(cleaned))
    has_python_code = _looks_like_python_code(cleaned)

    # 1. Reject snake-related queries ("tell me about the python snake")
    if has_snake_context and not has_coding_intent and not has_python_code:
        return GuardResult(
            allowed=False,
            intent="off_topic",
            reason="Prompt refers to the snake/animal rather than Python programming.",
            refusal_message=REFUSAL_MESSAGE,
        )

    # 2. Reject story generation / creative writing / general non-programming topics
    if has_creative_or_general and not has_python_code:
        # Only allow if it clearly asks to write Python code (e.g., "write a python program to count words in a story")
        is_python_programming_task = has_explicit_python and bool(
            re.search(r"\b(program|function|code|script|debug|error|syntax|implement)\b", cleaned, re.IGNORECASE)
        )
        if not is_python_programming_task or re.search(
            r"\b(write|tell|generate|create)\s+(?:me\s+)?(?:a\s+)?(story|poem|essay|joke|novel|song|fairytale)\b",
            cleaned,
            re.IGNORECASE,
        ):
            return GuardResult(
                allowed=False,
                intent="off_topic",
                reason="Non-Python creative writing or general topic detected.",
                refusal_message=REFUSAL_MESSAGE,
            )

    # 3. Reject other programming languages unless explicitly Python-centered (comparison/conversion)
    if has_other_lang and not has_explicit_python and not has_python_code:
        return GuardResult(
            allowed=False,
            intent="off_topic",
            reason="Prompt targets a non-Python programming language.",
            refusal_message=REFUSAL_MESSAGE,
        )

    if has_other_lang and has_explicit_python:
        # Allow comparisons or conversions involving Python ("difference between Python and Java", "convert C++ to Python")
        allows_comparison_or_conversion = bool(
            re.search(
                r"\b(vs|versus|compare|comparison|difference|convert|translate|port|equivalent|in\s+python|to\s+python)\b",
                cleaned,
                re.IGNORECASE,
            )
        )
        if not allows_comparison_or_conversion:
            return GuardResult(
                allowed=False,
                intent="off_topic",
                reason="Prompt mixes another language without Python comparison/conversion intent.",
                refusal_message=REFUSAL_MESSAGE,
            )

    # 4. Require at least one Python or coding signal
    if not (has_explicit_python or has_coding_intent or has_python_code):
        return GuardResult(
            allowed=False,
            intent="off_topic",
            reason="No Python programming or coding intent detected.",
            refusal_message=REFUSAL_MESSAGE,
        )

    # 5. Route between python_code and python_qa
    has_code_gen = bool(_CODE_GEN_RE.search(cleaned))
    has_qa = bool(_QA_RE.search(cleaned))

    if has_code_gen and not (has_qa and not re.search(r"\b(code|program|function|script|implement|write)\b", cleaned, re.IGNORECASE)):
        # "how to write a python function to add two numbers" -> code generation
        if re.search(r"\b(what\s+is|what\s+are|explain|difference\s+between|why\s+does)\b", cleaned, re.IGNORECASE):
            intent: IntentType = "python_qa"
        else:
            intent = "python_code"
    elif has_qa or "?" in cleaned:
        intent = "python_qa"
    elif has_python_code:
        intent = "python_code"
    else:
        intent = "python_code" if has_coding_intent and not has_explicit_python else "python_qa"

    return GuardResult(
        allowed=True,
        intent=intent,
        reason=f"Accepted as {intent}.",
        refusal_message=None,
    )


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fences or <|code|> tags, or return stripped text."""
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[0].strip()
    tagged = re.findall(r"<\|code\|>\s*(.*?)\s*<\|endcode\|>", text, flags=re.DOTALL)
    if tagged:
        return tagged[0].strip()
    return text.strip()


def validate_python_syntax(text: str) -> tuple[bool, Optional[str]]:
    """Validate whether extracted Python code parses cleanly with ast.parse."""
    code = extract_python_code(text)
    if not code:
        return False, "Empty Python code."
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"


def check_snippet_safety(code: str) -> tuple[bool, Optional[str]]:
    """Verify a Python snippet avoids dangerous imports/calls before preview execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _DANGEROUS_MODULES:
                    return False, f"Blocked unsafe module import: '{root_mod}'."
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in _DANGEROUS_MODULES:
                    return False, f"Blocked unsafe module import: '{root_mod}'."
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _DANGEROUS_CALLS:
                return False, f"Blocked unsafe builtin call: '{node.func.id}()'."
            if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("__"):
                return False, f"Blocked dunder attribute access: '{node.func.attr}'."
    return True, None


def run_python_snippet(
    text: str,
    timeout_sec: float = 2.0,
    max_output_chars: int = 2_000,
) -> dict[str, object]:
    """Safely execute a pure Python snippet in an isolated subprocess with a timeout."""
    code = extract_python_code(text)
    safe, reason = check_snippet_safety(code)
    if not safe:
        return {
            "ok": False,
            "stdout": "",
            "stderr": reason or "Blocked by safety check.",
            "returncode": -1,
        }

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        stdout = (proc.stdout or "")[:max_output_chars]
        stderr = (proc.stderr or "")[:max_output_chars]
        return {
            "ok": proc.returncode == 0,
            "stdout": stdout,
            "stderr": stderr,
            "returncode": proc.returncode,
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "stdout": "",
            "stderr": f"Execution timed out after {timeout_sec:.1f}s.",
            "returncode": -1,
        }
