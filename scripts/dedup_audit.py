"""Near-duplicate and shared-entity audit of the question table (methodology B.4 step 4).

    python scripts/dedup_audit.py --questions runs/questions_v2.parquet --out results/dedup_audit.csv

1. Near-duplicates: pairs of retained questions whose normalised token sets have Jaccard overlap >= 0.9
   (exact duplicates were already removed by `dedup_questions`). Pairs are counted by the two questions'
   (dataset, split) cells, so the rows that matter are those linking a probe-training, validation or
   calibration question to a test question, or a source question to a target question.
2. Shared PopQA subjects: questions whose subject entity (`subj_id` on the hub) also occurs in another
   split or band. Needs the `datasets` package and internet; skipped with --no-entities.
Writes one row per (kind, cell pair) with the number of pairs and of distinct questions involved.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from cascade_shift.grading import normalize_answer

THRESHOLD = 0.9


def near_duplicate_pairs(questions: pd.Series, threshold: float = THRESHOLD, chunk: int = 2000) -> pd.DataFrame:
    """(i, k, jaccard) for every pair i < k of positions whose token sets overlap by at least `threshold`."""
    X = CountVectorizer(binary=True, token_pattern=r"\S+").fit_transform(questions.map(normalize_answer))
    X = X.astype(np.float32).tocsr()
    size = np.asarray(X.sum(1)).ravel()
    parts = []
    for s in range(0, X.shape[0], chunk):
        inter = (X[s:s + chunk] @ X.T).tocoo()
        i, k, v = inter.row + s, inter.col, inter.data
        keep = i < k
        i, k, v = i[keep], k[keep], v[keep]
        jac = v / (size[i] + size[k] - v)
        hit = jac >= threshold
        parts.append(pd.DataFrame({"i": i[hit], "k": k[hit], "jaccard": jac[hit]}))
    return pd.concat(parts, ignore_index=True)


def cell(q: pd.DataFrame) -> pd.Series:
    """Dataset (PopQA band) and split of every question, e.g. 'triviaqa/test' or 'popqa:T1/label_pool'."""
    ds = np.where(q["dataset"] == "popqa", "popqa:" + q["band"].fillna(""), q["dataset"])
    return pd.Series(ds, index=q.index) + "/" + q["split"]


def summarise(pairs: pd.DataFrame, cells: pd.Series, kind: str) -> pd.DataFrame:
    a, b = cells.to_numpy()[pairs.i], cells.to_numpy()[pairs.k]
    key = [" ~ ".join(sorted(x)) for x in zip(a, b)]
    g = pairs.assign(cells=key).groupby("cells")
    return pd.DataFrame({"kind": kind, "pairs": g.size(),
                         "questions": g.apply(lambda d: len(set(d.i) | set(d.k)))}).reset_index()


def popqa_subjects(qids: pd.Series) -> pd.Series:
    from datasets import load_dataset

    from cascade_shift.config import DATASET_SOURCES

    path, config = DATASET_SOURCES["popqa"]
    ds = load_dataset(path, config, split="test")
    subj = pd.Series(ds["subj_id"], index=[f"popqa:{i}" for i in ds["id"]])
    return qids.map(subj)


def entity_overlap(q: pd.DataFrame, cells: pd.Series) -> pd.DataFrame:
    pop = q[q["dataset"] == "popqa"].assign(cell=cells[q["dataset"] == "popqa"])
    pop = pop.assign(subj=popqa_subjects(pop["qid"]))
    rows = []
    for subj, g in pop.groupby("subj"):
        cs = sorted(set(g["cell"]))
        for x in range(len(cs)):
            for y in range(x + 1, len(cs)):
                rows.append((subj, cs[x], cs[y], int((g["cell"] == cs[x]).sum() + (g["cell"] == cs[y]).sum())))
    if not rows:
        return pd.DataFrame(columns=["kind", "cells", "pairs", "questions"])
    d = pd.DataFrame(rows, columns=["subj", "a", "b", "n"])
    d["cells"] = d["a"] + " ~ " + d["b"]
    out = d.groupby("cells").agg(pairs=("subj", "size"), questions=("n", "sum")).reset_index()
    return out.assign(kind="shared PopQA subject")[["kind", "cells", "pairs", "questions"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-entities", action="store_true", help="skip the PopQA subject audit (no internet)")
    args = ap.parse_args()
    q = pd.read_parquet(args.questions).reset_index(drop=True)
    cells = cell(q)
    pairs = near_duplicate_pairs(q["question"])
    res = [summarise(pairs, cells, f"near-duplicate (Jaccard >= {THRESHOLD})")]
    if not args.no_entities:
        res.append(entity_overlap(q, cells))
    out = pd.concat(res, ignore_index=True).sort_values(["kind", "pairs"], ascending=[True, False])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(q)} questions, {len(pairs)} near-duplicate pairs")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
