"""Tests for the analysis scripts that run on committed outputs (dedup audit, summary tables, results files)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_near_duplicates_find_reordered_questions_only():
    dedup = _script("dedup_audit")
    q = pd.Series([
        "What colour on the London underground map is the District Line",
        "On the London Underground map, what colour is the District Line?",  # same tokens, other order
        "What colour on the London underground map is the Central Line",  # one token differs: Jaccard < 0.9
        "Who wrote Pride and Prejudice?",
    ])
    pairs = dedup.near_duplicate_pairs(q, chunk=2)
    assert list(zip(pairs.i, pairs.k)) == [(0, 1)]
    assert pairs.jaccard.iloc[0] == pytest.approx(1.0)


def test_dedup_cells_name_dataset_band_and_split():
    dedup = _script("dedup_audit")
    q = pd.DataFrame(dict(dataset=["triviaqa", "popqa"], band=[None, "T1"], split=["test", "label_pool"]))
    assert dedup.cell(q).tolist() == ["triviaqa/test", "popqa:T1/label_pool"]


def _points(rng):
    rows = []
    for router in ("benefit", "correctness"):
        for fam, targets in (("A", ("nq_open", "hotpotqa", "sciq")), ("B", ("T1", "T2", "T3"))):
            for target in targets:
                for variant in (("drawn",) if fam == "A" else ("drawn", "relstrat")):
                    for seed in range(2):
                        for alpha in np.round(np.linspace(0, 1, 11), 1):
                            for lam in (0.1, 0.2):
                                ttr = 0.004 + 0.05 * alpha
                                rows.append(dict(router=router, family=fam, target=target, variant=variant, seed=seed,
                                                 alpha=alpha, lam=lam, ttr=ttr, ece=ttr + rng.normal(0, 1e-4),
                                                 auroc_helps=0.7 - 0.1 * alpha, score_ks=rng.random(), r=0.9 - 0.5 * lam,
                                                 loss=0.3 * alpha, d_cap=0.2 * alpha, d_head=0.01 * alpha,
                                                 d_eff=0.02 * alpha, d_trans=0.07 * alpha))
    return pd.DataFrame(rows)


def test_summary_tables_on_synthetic_points():
    st = _script("summary_tables")
    p = _points(np.random.default_rng(0))
    pred = st.ttr_predictors(p)
    ece = pred[(pred.router == "benefit") & (pred.predictor.str.contains("ECE"))].iloc[0]
    assert ece.n == 50 and ece.spearman_rho > 0.99  # confirmatory targets only (SciQ excluded), alpha > 0
    dec = st.decomposition_by_lambda(p)
    assert set(dec.target) == {"nq_open", "hotpotqa", "T1", "T2", "T3"}
    row = dec[(dec.target == "nq_open") & (dec.lam == 0.2)].iloc[0]
    assert row.d_cap_share == pytest.approx(0.2 / 0.3) and row.r_source == pytest.approx(0.8)
    shares = dec[["d_cap_share", "d_head_share", "d_eff_share", "d_trans_share"]].sum(axis=1)
    assert np.allclose(shares, 1.0)  # the four terms add up to the loss


@pytest.mark.skipif(not (ROOT / "results" / "static_points.csv").exists(), reason="committed results not present")
def test_committed_results_reproduce_the_reported_numbers():
    st = _script("summary_tables")
    p = pd.read_csv(ROOT / "results" / "static_points.csv")
    pred = st.ttr_predictors(p).set_index(["router", "predictor"]).spearman_rho
    assert pred["benefit", "calibration error (ECE)"] == pytest.approx(0.88, abs=0.005)
    assert pred["benefit", "drop in 'helps' AUROC"] == pytest.approx(0.78, abs=0.005)
    assert pred["benefit", "score shift (KS)"] == pytest.approx(0.52, abs=0.005)
    assert pred["correctness", "calibration error (ECE)"] == pytest.approx(0.04, abs=0.005)
    o = pd.read_csv(ROOT / "results" / "outcomes.csv.gz")
    t = o[(o.split == "test") & (o.dataset == "triviaqa")]
    assert (round(t.s.mean(), 3), round(t.l.mean(), 3)) == (0.153, 0.541)
    assert len(o) == 57_794 and o.qid.is_unique


def test_relabel_assignment_is_balanced_and_distinct():
    mk = _script("make_relabel_sheets")
    rows = mk.assign(896, ["a", "b", "c", "d"], per_row=2, seed=0)
    assert {len(r) for r in rows.values()} == {448}
    counts = np.bincount(np.concatenate(list(rows.values())), minlength=896)
    assert (counts == 2).all()  # every row twice, never twice by the same annotator
    with pytest.raises(ValueError):
        mk.assign(10, ["a", "b"], per_row=3, seed=0)


def test_merge_relabels_kappa_and_pairs():
    mr = _script("merge_relabels")
    a, b = pd.Series([1, 1, 0, 0, 1, 0]), pd.Series([1, 1, 0, 0, 0, 1])
    assert mr.cohen_kappa(a, b) == pytest.approx((4 / 6 - 0.5) / 0.5)
    long = pd.DataFrame(dict(id=[1, 1, 2, 2, 3], annotator=["x", "y", "x", "y", "x"], label=[1, 0, 1, 1, 0], note=""))
    p = mr.pair_table(long)
    assert p.index.tolist() == [1, 2] and p.a.tolist() == [1, 1] and p.b.tolist() == [0, 1]
