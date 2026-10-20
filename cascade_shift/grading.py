"""Answer normalisation and matching (METHODOLOGY C.1).

A prediction is correct if, after canonicalisation, it
  * exactly matches a gold alias (exact rule), or
  * contains an alias as a contiguous whole-word span, with at most `MAX_EXTRA_WORDS` extra words that are
    not restated question words, no negation/alternative/"and" marker and no list separator (containment rule), or
  * is a comma/semicolon/"and" list whose every item exactly matches an alias (list rule).

`normalize_answer` is the plain normaliser (also used to de-duplicate questions). `canonical` adds number
words -> digits, a leading possessive determiner strip and plural folding; it is used for grading only.
`relaxed` marks answers accepted only thanks to the canonicalisation, question-word or list relaxations
(versions 1 of the grader rejected them); such answers are flagged `ambiguous` for the manual audit.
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
_HEDGES = {"not", "no", "never", "or", "nor", "neither", "either", "and"}  # negation / alternatives / lists
_LEADING_DETERMINERS = {"his", "her", "its", "their", "my", "our", "your"}
_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_LIST_SPLIT = re.compile(r"\s*(?:,|;|&|\band\b)\s*", re.IGNORECASE)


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


def _fold_plural(word: str) -> str:
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")) \
            and not any(ch.isdigit() for ch in word):
        return word[:-1]
    return word


def canonical(text: str) -> str:
    """Grading canonical form: normalise, strip one leading possessive, numbers to digits, fold plurals."""
    words = normalize_answer(text).split()
    if len(words) > 1 and words[0] in _LEADING_DETERMINERS:
        words = words[1:]
    return " ".join(_fold_plural(_NUMBER_WORDS.get(w, w)) for w in words)


def _canon_golds(golds: Iterable[str]) -> list[str]:
    out: list[str] = []
    for g in golds:
        n = canonical(str(g))
        if n and n not in out:
            out.append(n)
    return out


def exact_match(pred: str, golds: Sequence[str]) -> bool:
    p = canonical(clean_prediction(pred))
    return bool(p) and p in _canon_golds(golds)


def contains_match(pred: str, golds: Sequence[str], question: str | None = None,
                   max_extra_words: int = MAX_EXTRA_WORDS) -> bool:
    """Whole-word containment. Extra words that restate the question are not counted towards the limit.
    Rejected when the extra words negate the answer or list alternatives ("not Mars", "Paris or London"), or
    when the prediction contains a list separator outside the alias."""
    raw = clean_prediction(pred)
    p_words = canonical(raw).split()
    if not p_words:
        return False
    q_words = set(canonical(question).split()) if question else set()
    for g in _canon_golds(golds):
        g_words = g.split()
        start = next((i for i in range(len(p_words) - len(g_words) + 1)
                      if p_words[i:i + len(g_words)] == g_words), None)
        if start is None:
            continue
        extra = p_words[:start] + p_words[start + len(g_words):]
        if sum(1 for w in extra if w not in q_words) > max_extra_words:
            continue
        if set(extra) & _HEDGES or (extra and any(c in raw for c in ",/;&+")):
            continue
        return True
    return False


def list_match(pred: str, golds: Sequence[str]) -> bool:
    """A list of two or more items is correct only if every item exactly matches an alias."""
    parts = _LIST_SPLIT.split(clean_prediction(pred))
    return len(parts) >= 2 and all(p.strip() for p in parts) and all(exact_match(p, golds) for p in parts)


def _legacy_correct(pred: str, golds: Sequence[str]) -> bool:
    """The first version of the rules (plain normaliser, no relaxations), kept to flag relaxed acceptances."""
    raw = clean_prediction(pred)
    p = normalize_answer(raw)
    gs = []
    for g in golds:
        n = normalize_answer(str(g))
        if n and n not in gs:
            gs.append(n)
    if not p:
        return False
    if p in gs:
        return True
    p_words = p.split()
    padded = f" {p} "
    for g in gs:
        if f" {g} " not in padded or len(p_words) > len(g.split()) + MAX_EXTRA_WORDS:
            continue
        extra = set(p_words) - set(g.split())
        if extra & _HEDGES or (len(p_words) > len(g.split()) and any(c in raw for c in ",/;")):
            continue
        return True
    return False


def grade(pred: str, golds: Sequence[str], question: str | None = None) -> dict[str, bool]:
    em = exact_match(pred, golds)
    contains = contains_match(pred, golds, question)
    listed = list_match(pred, golds)
    correct = em or contains or listed
    relaxed = correct and not _legacy_correct(pred, golds)
    return {"em": em, "contains": contains, "listed": listed, "correct": correct, "relaxed": relaxed,
            "ambiguous": (em != contains) or relaxed}
