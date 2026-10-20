import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from cascade_shift.manifest import collect_manifest, write_manifest
from test_splits import SMALL, _raw
from cascade_shift.data.splits import assign_splits


@pytest.fixture()
def run(tmp_path):
    q = assign_splits(_raw(), SMALL, seed=1)
    qpath = tmp_path / "questions.parquet"
    q.to_parquet(qpath, index=False)
    shard = tmp_path / "run" / "raw" / "qwen05" / "small" / "triviaqa" / "shard_0000.parquet"
    shard.parent.mkdir(parents=True)
    pd.DataFrame({"qid": q["qid"].head(7)}).to_parquet(shard, index=False)
    return q, qpath, tmp_path / "run"


def test_manifest_contents_offline(run):
    q, qpath, root = run
    m = collect_manifest(root, qpath, "qwen05", fetch_hub=False)
    assert m["small_model"] == "Qwen/Qwen2.5-0.5B-Instruct" and m["large_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert m["questions"]["sha256"] == hashlib.sha256(qpath.read_bytes()).hexdigest()
    assert m["questions"]["rows"] == len(q) and sum(m["questions"]["rows_by_dataset"].values()) == len(q)
    assert m["generation"]["repetition_penalty"] == 1.0 and len(m["generation"]["fewshot"]) == 5
    assert m["shards"] == {"small": {"shards": 1, "rows": 7}, "large": {"shards": 0, "rows": 0}}
    assert "hub_revisions" not in m and m["libraries"]["numpy"] == np.__version__
    json.dumps(m)  # serialisable


def test_write_manifest_file(run):
    _, qpath, root = run
    path = write_manifest(root, qpath, "qwen05", fetch_hub=False)
    assert path.name == "manifest_qwen05.json" and json.loads(path.read_text())["pair"] == "qwen05"
