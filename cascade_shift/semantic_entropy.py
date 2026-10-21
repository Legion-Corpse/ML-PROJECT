"""Discrete semantic entropy of sampled answers (a baseline escalation score).

Answers are clustered by meaning with the grader's equivalence instead of an entailment model: two
answers are equivalent when their canonical forms are equal or one occurs in the other as a whole-word
span (bidirectional containment on canonical text). The entropy of the cluster frequencies is the
score; higher means the small model is less certain. Empty answers form their own cluster.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from cascade_shift.grading import canonical


def _equivalent(a: str, b: str) -> bool:
    if a == b:
        return True
    if not a or not b:
        return False
    sa, sb = f" {a} ", f" {b} "
    return sa in sb or sb in sa


def clusters(answers: Sequence[str]) -> list[list[int]]:
    """Greedy clustering: each answer joins the first cluster whose representative it is equivalent to."""
    canon = [canonical(x) for x in answers]
    groups: list[list[int]] = []
    for i, c in enumerate(canon):
        for g in groups:
            if _equivalent(canon[g[0]], c):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def semantic_entropy(answers: Sequence[str]) -> float:
    n = len(answers)
    if n == 0:
        return float("nan")
    return float(-sum(len(g) / n * math.log(len(g) / n) for g in clusters(answers)))
