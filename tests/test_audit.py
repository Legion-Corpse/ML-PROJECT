import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "submission" / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _merged(n=400, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"qid": [f"q{i}" for i in range(n)], "dataset": rng.choice(["a", "b"], n),
                      "split": rng.choice(["probe_train", "calib", "test"], n), "question": "q?",
                      "answers": [np.array(["x"])] * n})
    for role in ("small", "large"):
        d[f"pred_{role}"] = "x"
        d[f"correct_{role}"] = rng.integers(0, 2, n)
        d[f"ambiguous_{role}"] = rng.random(n) < 0.2
        d[f"relaxed_{role}"] = d[f"ambiguous_{role}"] & (rng.random(n) < 0.5)
    return d


def test_sheet_uses_only_non_test_rows_and_records_strata():
    mk = _script("make_final_audit")
    df = _merged()
    sheet = mk.build_sheet(df, per_flagged=5, per_unflagged=8, seed=1)
    assert not set(sheet.qid) & set(df[df.split == "test"].qid)  # no test row is ever sampled
    assert sheet.id.tolist() == list(range(1, len(sheet) + 1)) and sheet.manual_correct.eq("").all()
    for (_, _, st), g in sheet.groupby(["dataset", "role", "stratum"]):
        assert len(g) == g.n_sampled.iloc[0] <= (5 if st == "flagged" else 8) and g.qid.is_unique
    again = mk.build_sheet(df, 5, 8, 1)
    pd.testing.assert_frame_equal(sheet, again)  # deterministic


def test_weighted_rates_and_estimates():
    au = _script("audit_grader")
    p, lo, hi, n_eff = au.weighted_rate(pd.Series([1, 1, 0, 0]), pd.Series([1.0, 1.0, 1.0, 1.0]))
    assert p == pytest.approx(0.5) and lo < 0.5 < hi and n_eff == pytest.approx(4)
    # a heavy stratum dominates the weighted estimate
    p, *_ = au.weighted_rate(pd.Series([1, 0]), pd.Series([9.0, 1.0]))
    assert p == pytest.approx(0.9)
    d = pd.DataFrame({"stratum": ["flagged"] * 4 + ["unflagged"] * 4, "auto_correct": [1, 1, 1, 1, 1, 1, 0, 0],
                      "manual_correct": [1, 1, 1, 0, 1, 1, 1, 0], "w": 1.0})
    s = au.summarise(d)
    assert s["precision of flagged acceptances"][0] == pytest.approx(0.75)
    assert s["false positives among unflagged accepted"][0] == pytest.approx(0.0)
    assert s["false negatives among rejected"][0] == pytest.approx(0.5)
