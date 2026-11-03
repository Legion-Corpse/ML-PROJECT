import numpy as np

from cascade_shift.streams import (
    DetectorConfig,
    Detector,
    build_stream,
    false_alarm_rate,
    run_policy,
    schedule,
)


def test_schedules():
    assert schedule("abrupt", 10, 4, alpha1=0.5).tolist() == [0] * 4 + [0.5] * 6
    g = schedule("gradual", 10, 2, end=6)
    assert g[2] == 0 and g[4] == 0.5 and g[6:].tolist() == [1.0] * 4
    assert schedule("recurring", 6, 0, period=2).tolist() == [0, 0, 1, 1, 0, 0]


def test_stream_block_counts_and_no_reuse():
    alpha = schedule("abrupt", 1000, 500, alpha1=0.3)
    rows, is_t = build_stream(np.arange(0, 2000), np.arange(5000, 7000), alpha, np.random.default_rng(0))
    assert len(set(rows)) == len(rows)
    assert is_t[:500].sum() == 0 and is_t[500:600].sum() == 30
    assert np.all((rows >= 5000) == is_t)


def test_cusum_detects_mean_shift_but_not_noise():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=5000)
    cfg = DetectorConfig(1e-12, 0.5, 8.0, use_ks=False)
    det = Detector(cfg, ref)
    assert not any(det.step(x) for x in rng.normal(size=2000))
    det = Detector(cfg, ref)
    hits = [i for i, x in enumerate(rng.normal(1.0, 1, 200)) if det.step(x)]
    assert hits and hits[0] < 50


def test_false_alarm_rate_is_low_for_strict_settings():
    scores = np.random.default_rng(2).normal(size=3000)
    a, e = false_alarm_rate(scores, DetectorConfig(1e-8, 0.5, 30.0), 100, np.random.default_rng(3), n_streams=2, length=5000)
    assert e == 10_000 and a == 0


def test_scheduled_policy_is_prequential():
    n = 1200
    rng = np.random.default_rng(4)
    s, l, v = rng.integers(0, 2, n), rng.integers(0, 2, n), rng.random(n)
    res = run_policy(s, l, v, np.zeros(n, bool), 0.2, 0.5, {"kind": "scheduled", "M": 500, "k": 25, "method": "R3"}, None)
    # labels for queries 500-524 and 1000-1024; the new rule starts after the 25th labelled query
    assert res["labels"].sum() == 50 and res["labels"][500] and not res["labels"][525]
    assert res["updates"] == [525, 1025]
    frozen = run_policy(s, l, v, np.zeros(n, bool), 0.2, 0.5, {"kind": "frozen"}, None)
    assert np.array_equal(res["u"][:525], frozen["u"][:525])


def test_triggered_policy_relabels_after_alarm():
    n = 3000
    rng = np.random.default_rng(5)
    v = np.r_[rng.normal(0, 1, 1000), rng.normal(3, 1, 2000)]
    s, l = rng.integers(0, 2, n), rng.integers(0, 2, n)
    cal = rng.normal(0, 1, 2000)
    res = run_policy(s, l, v, np.zeros(n, bool), 0.2, 0.0, {"kind": "triggered", "k": 25, "method": "R3"}, None,
                     DetectorConfig(1e-6, 0.5, 10.0), cal)
    assert res["alarms"] and 1000 <= res["alarms"][0] < 1100
    a = res["alarms"][0]
    assert res["labels"][a + 1:a + 26].all() and res["updates"][0] == a + 26


def test_outcome_monitor_alarms_when_escalations_stop_paying():
    from cascade_shift.streams import OutcomeMonitor

    mon = OutcomeMonitor(kappa=0.05, h=3.0, lam=0.2)
    # escalated queries that the large model fixes: no alarm
    assert not any(mon.step(0, 1, True) for _ in range(200))
    mon.reset()
    # escalated queries where both models fail: each loses lambda, alarm after about h / (lambda - kappa) steps
    hits = [i for i in range(100) if mon.step(0, 0, True)]
    assert hits and 15 <= hits[0] <= 25


def test_outcome_policy_labels_the_monitoring_sample():
    n = 2000
    rng = np.random.default_rng(6)
    s, l, v = np.zeros(n, int), np.zeros(n, int), rng.random(n)  # nothing is ever fixed
    res = run_policy(s, l, v, np.zeros(n, bool), 0.2, 0.0,
                     {"kind": "outcome", "every": 20, "kappa": 0.05, "h": 3.0, "k": 25, "method": "R3"}, None)
    assert res["alarms"] and res["labels"][19] and res["updates"][0] == res["alarms"][0] + 26
    # after re-tuning on queries where escalation never helps, the cascade stops escalating
    assert res["u"][res["updates"][0]:].min() == 0.0
