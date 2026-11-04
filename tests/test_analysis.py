import numpy as np
import pandas as pd
import pytest

from cascade_shift import analysis as A
from cascade_shift.config import ALPHA_GRID, LAMBDA_GRID, MIXTURE_SIZE


def _frame(n_src=400, n_tgt=400, seed=0):
    """Family A source/target rows plus PopQA rows, with a relation column for the stratified mixtures."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_src):
        rows.append(dict(qid=f"triviaqa:{i}", dataset="triviaqa", band=None, split="test" if i % 2 else "calib", relation=None))
    for i in range(n_tgt):
        rows.append(dict(qid=f"nq_open:{i}", dataset="nq_open", band=None, split="test" if i % 4 else "label_pool", relation=None))
    for i in range(n_src):  # PopQA source: relation a (80%) / b (20%)
        rows.append(dict(qid=f"popqa:s{i}", dataset="popqa", band="source", split="test",
                         relation="a" if rng.random() < 0.8 else "b"))
    for i in range(n_tgt):  # PopQA T1: relation a (20%) / b (70%) / c (10%, absent from the source)
        u = rng.random()
        rows.append(dict(qid=f"popqa:t{i}", dataset="popqa", band="T1", split="test",
                         relation="a" if u < 0.2 else "b" if u < 0.9 else "c"))
    return pd.DataFrame(rows)


def test_grids_come_from_config():
    assert A.ALPHAS == tuple(float(a) for a in ALPHA_GRID) == tuple(round(0.1 * i, 1) for i in range(11))
    assert A.LAMBDAS == LAMBDA_GRID
    assert {f: A.FAMILIES[f]["mix_n"] for f in "AB"} == MIXTURE_SIZE


def test_masks_select_family_source_and_target():
    df = _frame()
    assert A.family_mask(df, "A").sum() == 800 and A.family_mask(df, "B").sum() == 800
    assert A.source_mask(df, "A", "test").sum() == 200 and A.source_mask(df, "A", "calib").sum() == 200
    assert A.source_mask(df, "B", "test").sum() == 400
    assert A.target_mask(df, "A", "nq_open", "label_pool").sum() == 100
    assert A.target_mask(df, "B", "T1", "test").sum() == 400
    assert not (A.source_mask(df, "B", "test") & A.target_mask(df, "B", "T1", "test")).any()
    assert A.is_exploratory("sciq") and not A.is_exploratory("nq_open")


def test_mixtures_have_exact_size_composition_and_are_nested():
    df = _frame()
    src, tgt = A.mixture_orders(df, "A", "nq_open", "drawn", seed=3)
    assert set(src) == set(np.flatnonzero(A.source_mask(df, "A", "test")))
    assert set(tgt) == set(np.flatnonzero(A.target_mask(df, "A", "nq_open", "test")))
    n, prev = 200, None
    for a in A.ALPHAS:
        idx, n_s = A.mixture(src, tgt, a, n, seed=3)
        assert len(idx) == n == len(set(idx)) and n_s == n - int(round(a * n))
        assert np.isin(idx, src).sum() == n_s
        if prev is not None:  # common random numbers: each severity reuses the previous one's target rows
            assert set(prev[np.isin(prev, tgt)]) <= set(idx[np.isin(idx, tgt)])
        prev = idx
    assert np.isin(A.mixture(src, tgt, 0.0, n, 3)[0], src).all()
    assert np.isin(A.mixture(src, tgt, 1.0, n, 3)[0], tgt).all()


def test_mixture_orders_are_deterministic_per_seed():
    df = _frame()
    a1, b1 = A.mixture_orders(df, "A", "nq_open", "drawn", 0)
    a2, b2 = A.mixture_orders(df, "A", "nq_open", "drawn", 0)
    a3, _ = A.mixture_orders(df, "A", "nq_open", "drawn", 1)
    assert (a1 == a2).all() and (b1 == b2).all() and not (a1 == a3).all()


def test_relation_stratified_order_imposes_the_source_relation_mix():
    df = _frame(n_src=2000, n_tgt=4000)
    _, drawn = A.mixture_orders(df, "B", "T1", "drawn", 0)
    _, strat = A.mixture_orders(df, "B", "T1", "relstrat", 0)
    rel = df["relation"].to_numpy()
    share_a = lambda order, k: np.mean(rel[order[:k]] == "a")  # noqa: E731
    assert share_a(drawn, 300) == pytest.approx(0.2, abs=0.07)
    assert share_a(strat, 300) == pytest.approx(0.8, abs=0.07)  # source mix, although only 20% of T1 is "a"
    assert (rel[strat[-np.sum(rel[strat] == "c"):]] == "c").all()  # relations unseen in the source come last


def test_rng_for_is_keyed_and_reproducible():
    x = A.rng_for("A", "nq_open", 0, 0.3).random(4)
    assert (x == A.rng_for("A", "nq_open", 0, 0.3).random(4)).all()
    assert not (x == A.rng_for("A", "nq_open", 1, 0.3).random(4)).all()


def test_load_family_joins_scores_and_maps_empty_answers_to_maximum_escalation(tmp_path):
    out = pd.DataFrame(dict(qid=["triviaqa:1", "triviaqa:2", "popqa:1"], dataset=["triviaqa", "triviaqa", "popqa"],
                            mean_logprob=[-0.5, np.nan, -1.0], min_logprob=[-2.0, np.nan, -3.0],
                            empty_small=[False, True, False]))
    out.to_parquet(tmp_path / "outcomes.parquet")
    pd.DataFrame(dict(family="A", target=["benefit", "correctness"], layer=[7, 11], pooling=["answer_mean", "prompt_last"],
                      headline=True)).to_csv(tmp_path / "probe_selection.csv", index=False)
    pd.DataFrame({"qid": ["triviaqa:1", "triviaqa:2"], "benefit_L7_answer_mean": [0.1, 0.2],
                  "correctness_L11_prompt_last": [0.3, 0.4]}).to_parquet(tmp_path / "scores_A.parquet")
    df, v, head = A.load_family(tmp_path, "A")
    assert list(df.qid) == ["triviaqa:1", "triviaqa:2"]
    assert v["benefit"].tolist() == pytest.approx([0.1, 0.2]) and v["correctness"].tolist() == pytest.approx([0.3, 0.4])
    assert v["logprob_mean"][0] == pytest.approx(0.5) and v["logprob_min"][0] == pytest.approx(2.0)
    assert v["logprob_mean"][1] == v["logprob_min"][1] == 1e6
    assert int(head.loc["benefit", "layer"]) == 7
