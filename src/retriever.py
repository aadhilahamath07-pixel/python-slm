"""Lightweight TF-IDF Python knowledge retriever for transparent RAG fallback.

Indexes the curated Python code & Q&A corpus using pure-Python TF-IDF cosine
similarity (zero external dependencies) so PySLM can provide a verified Python
reference when the small from-scratch PyGPT model drifts or produces invalid syntax.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from src.guard import IntentType, validate_python_syntax
from src.python_corpus import PythonExample, build_curated_corpus

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "in",
        "on",
        "of",
        "to",
        "for",
        "with",
        "and",
        "or",
        "how",
        "do",
        "does",
        "can",
        "you",
        "me",
        "i",
        "write",
        "generate",
        "create",
        "make",
        "give",
        "python",
        "code",
        "program",
        "function",
        "script",
        "please",
        "explain",
        "what",
        "tell",
        "about",
    }
)

_SYNONYMS: dict[str, list[str]] = {
    "adding": ["add", "sum"],
    "addition": ["add", "sum"],
    "sum": ["add"],
    "subtracting": ["subtract", "difference"],
    "multiplying": ["multiply", "product"],
    "dividing": ["divide", "division"],
    "largest": ["max", "maximum"],
    "maximum": ["max", "largest"],
    "smallest": ["min", "minimum"],
    "reversing": ["reverse"],
    "sorting": ["sort"],
    "searching": ["search"],
    "differences": ["difference", "compare", "vs"],
    "difference": ["compare", "vs"],
    "compare": ["difference", "vs"],
    "lists": ["list"],
    "tuples": ["tuple"],
    "dicts": ["dict", "dictionary"],
    "dictionary": ["dict"],
    "dictionaries": ["dict", "dictionary"],
    "decorators": ["decorator"],
    "generators": ["generator", "yield"],
    "exceptions": ["exception", "error"],
    "errors": ["error", "exception"],
}


def _tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    raw = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        if remove_stopwords and tok in _STOPWORDS:
            continue
        out.append(tok)
        if tok in _SYNONYMS:
            out.extend(_SYNONYMS[tok])
    return out


@dataclass(frozen=True)
class RetrievalMatch:
    """Closest verified Python example from the curated corpus."""

    prompt: str
    response: str
    category: str
    score: float


class PythonCorpusRetriever:
    """TF-IDF cosine retriever over curated Python code & Q&A examples."""

    def __init__(self, examples: Optional[list[PythonExample]] = None) -> None:
        all_examples = examples if examples is not None else build_curated_corpus(seed=42)
        # Keep only non-refusal examples and deduplicate by prompt
        seen: set[str] = set()
        self.examples: list[PythonExample] = []
        for ex in all_examples:
            if ex.category == "refusal":
                continue
            key = " ".join(ex.prompt.lower().split())
            if key in seen:
                continue
            seen.add(key)
            self.examples.append(ex)

        doc_tokens = [_tokenize(ex.prompt) for ex in self.examples]
        n_docs = max(1, len(doc_tokens))
        df: Counter[str] = Counter()
        for toks in doc_tokens:
            df.update(set(toks))

        self._idf: dict[str, float] = {
            term: math.log((n_docs + 1) / (freq + 1)) + 1.0
            for term, freq in df.items()
        }
        self._doc_vecs: list[dict[str, float]] = [
            self._tfidf_vec(toks) for toks in doc_tokens
        ]

    def _tfidf_vec(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        tf = Counter(tokens)
        vec = {
            t: (count / len(tokens)) * self._idf.get(t, 1.0)
            for t, count in tf.items()
        }
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            vec = {t: v / norm for t, v in vec.items()}
        return vec

    def search(
        self,
        query: str,
        preferred_category: Optional[IntentType] = None,
        min_score: float = 0.25,
    ) -> Optional[RetrievalMatch]:
        """Return the best matching curated Python example above min_score."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            q_tokens = _tokenize(query, remove_stopwords=False)
        q_vec = self._tfidf_vec(q_tokens)
        if not q_vec:
            return None

        best_idx = -1
        best_score = 0.0
        for idx, (ex, d_vec) in enumerate(zip(self.examples, self._doc_vecs)):
            sim = sum(q_vec[t] * d_vec[t] for t in q_vec.keys() & d_vec.keys())
            if preferred_category and ex.category == preferred_category:
                sim *= 1.15
            if sim > best_score:
                best_score = sim
                best_idx = idx

        if best_idx < 0 or best_score < min_score:
            return None
        match = self.examples[best_idx]
        return RetrievalMatch(
            prompt=match.prompt,
            response=match.response,
            category=match.category,
            score=round(min(1.0, best_score), 4),
        )


def is_slm_output_reliable(
    prompt: str,
    response: str,
    intent: IntentType,
) -> bool:
    """Heuristic quality check for raw PyGPT output before deciding on fallback."""
    text = response.strip()
    if len(text) < 12:
        return False
    # Reject accidental refusal leakage on valid Python prompts
    if "Python-only Small Language Model" in text or "non-programming questions" in text:
        return False

    if intent == "python_code":
        ok, _ = validate_python_syntax(text)
        if not ok:
            return False
        # Require at least one keyword overlap between prompt content tokens and generated code
        p_toks = set(_tokenize(prompt))
        r_toks = set(_tokenize(text, remove_stopwords=False))
        # Map common code verbs to code symbols/identifiers
        if "add" in p_toks and ("+" in text or "add" in r_toks or "sum" in r_toks):
            return True
        if "subtract" in p_toks and ("-" in text or "subtract" in r_toks):
            return True
        if "multiply" in p_toks and ("*" in text or "multiply" in r_toks):
            return True
        if "divide" in p_toks and ("/" in text or "divide" in r_toks):
            return True
        if p_toks and not (p_toks & r_toks):
            return False
        return True

    # For python_qa: ensure it isn't broken markdown/code gibberish
    if text.count("```") % 2 != 0:
        return False
    if text.startswith("`") and text.count("`") % 2 != 0:
        return False
    p_toks = set(_tokenize(prompt))
    r_toks = set(_tokenize(text, remove_stopwords=False))
    if p_toks and len(p_toks & r_toks) == 0:
        return False
    # Ensure multi-topic queries like "list and tuple" mention key terms
    for must_pair in (("list", "tuple"), ("append", "extend"), ("shallow", "deep")):
        if all(w in p_toks for w in must_pair) and not all(w in r_toks for w in must_pair):
            return False
    return True
