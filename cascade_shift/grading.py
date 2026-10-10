"""Answer normalisation and matching (METHODOLOGY §8).

A prediction is correct if, after normalisation, it exactly matches a gold alias, or it contains a
gold alias as a whole-word span and is at most `MAX_EXTRA_WORDS` words longer than that alias.
Rows where the two rules disagree are flagged as ambiguous for the manual audit.
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections.abc import Iterable, Sequence

MAX_EXTRA_WORDS = 5

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_DELETE = {".", "'", "‘", "’"}  # "U.S.A." -> "usa", "O'Brien" -> "obrien"
_PUNCT = (set(string.punctuation) | {"“", "”", "–", "—", "…"}) - _DELETE
_PREFIX = re.compile(r"^\s*(final answer|answer|a)\s*:\s*", re.IGNORECASE)


def normalize_answer(text: str) -> str:
    """SQuAD-style normalisation plus accent folding."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = "".join("" if ch in _DELETE else " " if ch in _PUNCT else ch for ch in text)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def clean_prediction(raw: str) -> str:
    """First line of the generation, without an 'Answer:' prefix or wrapping quotes."""
    line = raw.strip().split("\n", 1)[0] if raw.strip() else ""
    line = _PREFIX.sub("", line)
    return line.strip().strip("\"'`*").strip()


def _norm_golds(golds: Iterable[str]) -> list[str]:
    out = []
    for g in golds:
        n = normalize_answer(str(g))
        if n and n not in out:
            out.append(n)
    return out


def exact_match(pred: str, golds: Sequence[str]) -> bool:
    p = normalize_answer(clean_prediction(pred))
    return bool(p) and p in _norm_golds(golds)


_HEDGES = {"not", "no", "never", "or", "nor", "neither", "either"}


def contains_match(pred: str, golds: Sequence[str], max_extra_words: int = MAX_EXTRA_WORDS) -> bool:
    """Whole-word containment, rejected when the extra words negate the answer or list alternatives
    ("not Mars", "Paris or London"), unless those words are part of the gold alias itself."""
    raw = clean_prediction(pred)
    p = normalize_answer(raw)
    if not p:
        return False
    p_words = p.split()
    padded = f" {p} "
    for g in _norm_golds(golds):
        if f" {g} " not in padded or len(p_words) > len(g.split()) + max_extra_words:
            continue
        extra = set(p_words) - set(g.split())
        if extra & _HEDGES or (len(p_words) > len(g.split()) and any(c in raw for c in ",/;")):
            continue
        return True
    return False


def grade(pred: str, golds: Sequence[str]) -> dict[str, bool]:
    em = exact_match(pred, golds)
    contains = contains_match(pred, golds)
    return {"em": em, "contains": contains, "correct": em or contains, "ambiguous": em != contains}
