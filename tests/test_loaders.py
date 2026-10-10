import json
import math

import pytest

from cascade_shift.data.loaders import (
    COLUMNS,
    SchemaError,
    convert_hotpotqa,
    convert_nq_open,
    convert_popqa,
    convert_sciq,
    convert_triviaqa,
)


def test_triviaqa_merges_value_and_aliases():
    rows = [{"question": "Q1?", "question_id": "tc_1",
             "answer": {"value": "Paris", "aliases": ["Paris", "City of Light"], "normalized_value": "paris"}}]
    df = convert_triviaqa(rows, "train")
    assert list(df.columns) == COLUMNS
    r = df.iloc[0]
    assert r["qid"] == "triviaqa:tc_1" and r["orig_split"] == "train"
    assert r["answers"] == ["Paris", "City of Light"]
    assert math.isnan(r["popularity"]) and r["relation"] is None


def test_nq_open_and_sciq_ids_are_positional():
    nq = convert_nq_open([{"question": "a", "answer": ["x", "y"]}, {"question": "b", "answer": ["z"]}], "validation")
    assert nq["qid"].tolist() == ["nq_open:validation-0", "nq_open:validation-1"]
    sciq = convert_sciq([{"question": "c", "correct_answer": "mitochondria", "distractor1": "d"}], "test")
    assert sciq.iloc[0]["answers"] == ["mitochondria"]


def test_hotpotqa_drops_yes_no():
    rows = [{"id": "h1", "question": "Is X?", "answer": "yes"},
            {"id": "h2", "question": "Who?", "answer": "Alan Turing"},
            {"id": "h3", "question": "Same?", "answer": "No"}]
    df = convert_hotpotqa(rows, "validation")
    assert df["qid"].tolist() == ["hotpotqa:h2"]


def test_popqa_parses_json_answers_and_popularity():
    rows = [{"id": 7, "question": "What is X's occupation?", "possible_answers": json.dumps(["poet", "writer"]),
             "s_pop": 1234, "prop": "occupation"}]
    r = convert_popqa(rows, "test").iloc[0]
    assert r["qid"] == "popqa:7" and r["answers"] == ["poet", "writer"]
    assert r["popularity"] == 1234.0 and r["relation"] == "occupation"


def test_rows_without_answers_are_dropped():
    df = convert_nq_open([{"question": "a", "answer": []}, {"question": "b", "answer": [" "]}], "train")
    assert len(df) == 0


def test_missing_field_raises_schema_error_naming_available_fields():
    with pytest.raises(SchemaError, match="available"):
        convert_sciq([{"question": "q", "answer": "a"}], "train")


def test_sciq_drops_questions_that_need_the_options():
    rows = [{"question": "Which of the following is a mammal?", "correct_answer": "whale"},
            {"question": "What organelle produces energy?", "correct_answer": "mitochondria"},
            {"question": "All of the above describe what process?", "correct_answer": "x"}]
    df = convert_sciq(rows, "train")
    assert df["qid"].tolist() == ["sciq:train-1"]
