"""End-to-end smoke test: questions -> run_generation (small, large) -> resume -> pilot_report."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from cascade_shift.config import ModelPair  # noqa: E402
from cascade_shift.data.splits import assign_splits  # noqa: E402
from cascade_shift.io import load_features, load_role  # noqa: E402
from test_generation import tiny  # noqa: E402,F401  (fixture)
from test_splits import SMALL, _raw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "submission" / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(mod, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", [mod.__name__, *map(str, argv)])
    mod.main()


def test_pilot_pipeline(tiny, tmp_path, monkeypatch, capsys):  # noqa: F811
    model, tok = tiny
    model_dir = tmp_path / "tiny"
    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)

    qpath = tmp_path / "questions.parquet"
    assign_splits(_raw(), SMALL, seed=1).to_parquet(qpath, index=False)
    root = tmp_path / "pilot"

    gen = _script("run_generation")
    monkeypatch.setattr(gen, "PAIRS", {"tiny": ModelPair("tiny", str(model_dir), str(model_dir), (1, 2, 4))})
    common = ["--questions", qpath, "--root", root, "--pair", "tiny", "--pilot", "--shard-size", "5",
              "--dtype", "float32", "--max-new-tokens", "4"]
    _run(gen, [*common, "--role", "small"], monkeypatch)
    _run(gen, [*common, "--role", "large"], monkeypatch)

    small, large = load_role(root, "tiny", "small"), load_role(root, "tiny", "large")
    assert len(small) == len(large) == 5 * 8  # 5 datasets x 8 pilot rows
    qids, feats, layers = load_features(root, "tiny", "triviaqa")
    assert feats.shape == (8, 3, 3, 32) and list(layers) == [1, 2, 4]
    assert set(qids) == set(small[small["dataset"] == "triviaqa"]["qid"])

    # rerun: every shard already exists, so nothing is regenerated
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*.parquet")}
    _run(gen, [*common, "--role", "small"], monkeypatch)
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*.parquet")}

    report = _script("pilot_report")
    _run(report, ["--questions", qpath, "--root", root, "--pair", "tiny"], monkeypatch)
    out = capsys.readouterr().out
    assert "=== GATES ===" in out and "G2 headroom [triviaqa]" in out and "G2 headroom [popqa/source]" in out
    summary = json.loads((root / "pilot_summary.json").read_text())
    assert summary["throughput"]["small"]["pilot_questions"] == 40

    audit = pd.read_csv(root / "audit.csv")
    audit["manual_correct"] = audit["auto_correct"]
    audit.loc[0, "manual_correct"] = 1 - audit.loc[0, "auto_correct"]
    audit.to_csv(root / "audit_filled.csv", index=False)
    _run(report, ["--questions", qpath, "--root", root, "--pair", "tiny", "--audit", root / "audit_filled.csv"],
         monkeypatch)
    g1 = json.loads((root / "pilot_summary.json").read_text())["gates"]["G1 grader"]
    assert g1["labelled"] == len(audit) and g1["agreement"] == pytest.approx(1 - 1 / len(audit))
    assert np.isfinite(g1["agreement"])
