import dataclasses

import numpy as np
import pandas as pd
import pytest

from cascade_shift.config import SplitSizes
from cascade_shift.data.splits import assign_splits, build_mixtures, dedup_questions, resplit_popqa_source

SMALL = SplitSizes(
    triviaqa_probe_train=40, triviaqa_probe_val=10, triviaqa_calib=10, triviaqa_test=20,
    target_total=30, target_label_pool=10,
    popqa_source_frac=0.4, popqa_probe_train=20, popqa_probe_val=5, popqa_calib=5,
    popqa_band_label_pool=5, pilot_per_dataset=8,
)


def _raw(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    recs = []

    def add(ds, split, n, pop=False):
        for i in range(n):
            recs.append(dict(qid=f"{ds}:{split}-{i}", dataset=ds, orig_split=split, question=f"{ds} {split} q{i}?",
                             answers=["a"], popularity=float(rng.integers(1, 10**6)) if pop else np.nan,
                             relation="occupation" if pop else None))

    add("triviaqa", "train", 120)
    add("triviaqa", "validation", 40)
    for ds in ("nq_open", "sciq", "hotpotqa"):
        add(ds, "validation", 45)
    add("popqa", "test", 150, pop=True)
    return pd.DataFrame(recs)


def test_split_sizes_and_disjointness():
    q = assign_splits(_raw(), SMALL, seed=1)
    assert q["qid"].is_unique
    tq = q[q["dataset"] == "triviaqa"]
    assert tq["split"].value_counts().to_dict() == {"probe_train": 40, "test": 20, "probe_val": 10, "calib": 10}
    assert set(tq[tq["split"] == "test"]["orig_split"]) == {"validation"}
    assert set(tq[tq["split"] != "test"]["orig_split"]) == {"train"}
    for ds in ("nq_open", "sciq", "hotpotqa"):
        assert q[q["dataset"] == ds]["split"].value_counts().to_dict() == {"test": 20, "label_pool": 10}
    assert set(q["family"]) == {"A", "B"}


def test_popqa_bands_are_ordered_by_popularity():
    q = assign_splits(_raw(), SMALL, seed=1)
    pop = q[q["dataset"] == "popqa"]
    assert (pop["band"] == "source").sum() == 60  # 40% of 150
    meds = pop.groupby("band")["popularity"].min()
    maxs = pop.groupby("band")["popularity"].max()
    assert meds["source"] >= maxs["T1"] and meds["T1"] >= maxs["T2"] and meds["T2"] >= maxs["T3"]
    src = pop[pop["band"] == "source"]["split"].value_counts().to_dict()
    assert src == {"test": 30, "probe_train": 20, "probe_val": 5, "calib": 5}


def test_deterministic_and_seed_sensitive():
    a = assign_splits(_raw(), SMALL, seed=1)
    b = assign_splits(_raw().sample(frac=1, random_state=3), SMALL, seed=1)  # input order must not matter
    pd.testing.assert_frame_equal(a, b)
    c = assign_splits(_raw(), SMALL, seed=2)
    assert not a[["qid", "split"]].equals(c[["qid", "split"]])


def test_pilot_subset_per_dataset_avoids_calibration_and_test():
    q = assign_splits(_raw(), SMALL, seed=1)
    assert q.groupby("dataset")["pilot"].sum().eq(8).all()
    assert set(q[q["pilot"]]["split"]) <= {"probe_train", "label_pool"}


def test_dedup_removes_duplicates_and_fewshot_exemplars():
    raw = pd.DataFrame(dict(
        qid=["d:1", "d:2", "d:3", "e:1"], dataset=["d", "d", "d", "e"], orig_split="x",
        question=["Who wrote the novel Pride and Prejudice?", "What is X?", "what is x", "What is X?"],
        answers=[["a"]] * 4, popularity=np.nan, relation=None))
    out = dedup_questions(raw)
    assert out["qid"].tolist() == ["d:2"]  # "What is X?" also dropped from dataset e (cross-dataset)

    cross = pd.DataFrame(dict(qid=["sciq:1", "triviaqa:1"], dataset=["sciq", "triviaqa"], orig_split="x",
                              question=["Same question?", "same question"], answers=[["a"]] * 2,
                              popularity=np.nan, relation=None))
    assert dedup_questions(cross)["qid"].tolist() == ["triviaqa:1"]  # kept in the higher-priority dataset


def test_mixtures_are_nested_with_exact_proportions():
    src = [f"s{i}" for i in range(100)]
    tgt = [f"t{i}" for i in range(100)]
    mix = build_mixtures(src, tgt, [0.0, 0.3, 1.0], n=50, seed=0)
    assert all(len(v) == 50 for v in mix.values())
    assert sum(x.startswith("t") for x in mix[0.3]) == 15
    assert set(mix[0.0]) == set(src) & set(mix[0.0])
    # nested: the target part at alpha=0.3 is a prefix of the target part at alpha=1.0
    t03 = [x for x in mix[0.3] if x.startswith("t")]
    assert t03 == list(mix[1.0][:15])
    with pytest.raises(ValueError):
        build_mixtures(src[:10], tgt, [0.0], n=50, seed=0)


SMALL_V2 = dataclasses.replace(SMALL, popqa_v2_probe_train=25, popqa_v2_probe_val=8, popqa_v2_calib=10)


def test_popqa_resplit_sizes_pilot_pinned_and_everything_else_unchanged():
    v1 = assign_splits(_raw(), SMALL, seed=1)
    v2 = resplit_popqa_source(v1, SMALL_V2, seed=1)
    sel = (v1.dataset == "popqa") & (v1.band == "source")
    assert v2[sel].split.value_counts().to_dict() == {"probe_train": 25, "probe_val": 8, "calib": 10, "test": 17}
    assert (v2[sel & v1.pilot].split == "probe_train").all()  # pilot rows never reach calibration or test
    pd.testing.assert_frame_equal(v1[~sel].reset_index(drop=True), v2[~sel].reset_index(drop=True))
    pd.testing.assert_frame_equal(v1.drop(columns="split"), v2.drop(columns="split"))
    assert set(v2.loc[sel, "qid"]) == set(v1.loc[sel, "qid"])


def test_popqa_resplit_is_deterministic_and_seeded():
    v1 = assign_splits(_raw(), SMALL, seed=1)
    a, b = resplit_popqa_source(v1, SMALL_V2, seed=1), resplit_popqa_source(v1.sample(frac=1, random_state=4), SMALL_V2, seed=1)
    pd.testing.assert_frame_equal(a.sort_values("qid").reset_index(drop=True), b.sort_values("qid").reset_index(drop=True))
    assert not a.split.equals(resplit_popqa_source(v1, SMALL_V2, seed=2).split)


def test_popqa_resplit_rejects_sizes_larger_than_the_pool():
    v1 = assign_splits(_raw(), SMALL, seed=1)
    with pytest.raises(ValueError):
        resplit_popqa_source(v1, dataclasses.replace(SMALL_V2, popqa_v2_calib=100), seed=1)
