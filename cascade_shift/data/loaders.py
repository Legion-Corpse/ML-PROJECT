"""Load the five QA datasets into one schema.

Unified columns: qid, dataset, orig_split, question, answers (list[str]), popularity, relation.
Each dataset has a pure `convert_*` function (unit-tested on fixture rows) and a `load_*` wrapper
that pulls rows from the Hugging Face hub. Field names follow the hub versions as of 2026; if a
loader raises `SchemaError`, compare against the dataset card and patch the converter.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping

import pandas as pd

from cascade_shift.config import DATASET_SOURCES

COLUMNS = ["qid", "dataset", "orig_split", "question", "answers", "popularity", "relation"]


class SchemaError(KeyError):
    pass


def _get(row: Mapping, key: str, dataset: str):
    try:
        return row[key]
    except KeyError as e:
        raise SchemaError(
            f"{dataset}: field {key!r} missing; available: {sorted(row.keys())}"
        ) from e


def _dedup(answers: Iterable) -> list[str]:
    out: list[str] = []
    for a in answers:
        a = str(a).strip()
        if a and a not in out:
            out.append(a)
    return out


def _frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(records, columns=COLUMNS)
    return df[df["answers"].map(len) > 0].reset_index(drop=True)


def convert_triviaqa(rows: Iterable[Mapping], split: str) -> pd.DataFrame:
    recs = []
    for r in rows:
        ans = _get(r, "answer", "triviaqa")
        recs.append(dict(
            qid=f"triviaqa:{_get(r, 'question_id', 'triviaqa')}",
            dataset="triviaqa", orig_split=split, question=_get(r, "question", "triviaqa"),
            answers=_dedup([ans["value"], *ans.get("aliases", [])]),
            popularity=math.nan, relation=None,
        ))
    return _frame(recs)


def convert_nq_open(rows: Iterable[Mapping], split: str) -> pd.DataFrame:
    recs = [
        dict(qid=f"nq_open:{split}-{i}", dataset="nq_open", orig_split=split,
             question=_get(r, "question", "nq_open"), answers=_dedup(_get(r, "answer", "nq_open")),
             popularity=math.nan, relation=None)
        for i, r in enumerate(rows)
    ]
    return _frame(recs)


# Questions that only make sense with the multiple-choice options shown; asked open-form they are unanswerable.
_SCIQ_NEEDS_OPTIONS = re.compile(r"\b(?:of the following|of these|following (?:is|are)|above)\b", re.IGNORECASE)


def convert_sciq(rows: Iterable[Mapping], split: str) -> pd.DataFrame:
    recs = [
        dict(qid=f"sciq:{split}-{i}", dataset="sciq", orig_split=split,
             question=_get(r, "question", "sciq"), answers=_dedup([_get(r, "correct_answer", "sciq")]),
             popularity=math.nan, relation=None)
        for i, r in enumerate(rows)
    ]
    df = _frame(recs)
    return df[~df["question"].str.contains(_SCIQ_NEEDS_OPTIONS)].reset_index(drop=True)


def convert_hotpotqa(rows: Iterable[Mapping], split: str) -> pd.DataFrame:
    recs = []
    for r in rows:
        answer = str(_get(r, "answer", "hotpotqa")).strip()
        if answer.lower() in {"yes", "no"}:  # closed-book yes/no is a coin flip; excluded
            continue
        recs.append(dict(
            qid=f"hotpotqa:{_get(r, 'id', 'hotpotqa')}", dataset="hotpotqa", orig_split=split,
            question=_get(r, "question", "hotpotqa"), answers=_dedup([answer]),
            popularity=math.nan, relation=None,
        ))
    return _frame(recs)


def convert_popqa(rows: Iterable[Mapping], split: str) -> pd.DataFrame:
    recs = []
    for r in rows:
        answers = _get(r, "possible_answers", "popqa")
        if isinstance(answers, str):
            answers = json.loads(answers)
        recs.append(dict(
            qid=f"popqa:{_get(r, 'id', 'popqa')}", dataset="popqa", orig_split=split,
            question=_get(r, "question", "popqa"), answers=_dedup(answers),
            popularity=float(_get(r, "s_pop", "popqa")), relation=str(_get(r, "prop", "popqa")),
        ))
    return _frame(recs)


# dataset -> (converter, hub splits to load, stream?)
_SPECS = {
    "triviaqa": (convert_triviaqa, ("train", "validation"), False),
    "nq_open": (convert_nq_open, ("train", "validation"), False),
    "sciq": (convert_sciq, ("train", "validation", "test"), False),
    # Streaming avoids downloading the large distractor contexts for the unused train split.
    "hotpotqa": (convert_hotpotqa, ("validation",), True),
    "popqa": (convert_popqa, ("test",), False),
}


def load_dataset_frame(name: str) -> pd.DataFrame:
    """Download one dataset from the hub and convert it (needs the `datasets` package + internet)."""
    from datasets import load_dataset

    path, config = DATASET_SOURCES[name]
    convert, splits, stream = _SPECS[name]
    frames = []
    for split in splits:
        ds = load_dataset(path, config, split=split, streaming=stream)
        frames.append(convert(ds, split))
    return pd.concat(frames, ignore_index=True)


def load_all(names: Iterable[str] = tuple(_SPECS)) -> pd.DataFrame:
    return pd.concat([load_dataset_frame(n) for n in names], ignore_index=True)
