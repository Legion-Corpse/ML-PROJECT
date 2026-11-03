"""Prequential streams, label-free drift detectors and recalibration policies (methodology C.10, E.3).

A stream is a sequence of row indices with a severity schedule alpha_i. Every query is answered under
the rule in force when it arrives and scored with its own stored outcome before its label can be used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import ks_2samp
from sklearn.isotonic import IsotonicRegression

from cascade_shift.cascade.simulate import best_threshold

BLOCK = 100
KS_EVERY, WINDOW = 50, 500


# ---------------------------------------------------------------- stream construction


def schedule(kind: str, length: int, onset: int, end: int | None = None, alpha1: float = 1.0,
             period: int | None = None) -> np.ndarray:
    """Severity alpha_i for every step: 'none', 'abrupt' (alpha1 from `onset`), 'gradual' (linear 0 -> 1
    between `onset` and `end`) or 'recurring' (alternating source / target blocks of `period`)."""
    i = np.arange(length)
    if kind == "none":
        return np.zeros(length)
    if kind == "abrupt":
        return np.where(i >= onset, alpha1, 0.0)
    if kind == "gradual":
        return np.clip((i - onset) / (end - onset), 0.0, 1.0)
    if kind == "recurring":
        return ((i // period) % 2).astype(float)
    raise ValueError(kind)


def build_stream(src: np.ndarray, tgt: np.ndarray, alpha: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Row indices and an is-target flag. Each block of 100 steps holds round(mean alpha * 100) target
    queries at random positions; queries are taken without replacement from permuted pools."""
    src, tgt = rng.permutation(src), rng.permutation(tgt)
    is_t = np.zeros(len(alpha), bool)
    for b in range(0, len(alpha), BLOCK):
        size = min(BLOCK, len(alpha) - b)
        n_t = int(round(alpha[b:b + size].mean() * size))
        is_t[b + rng.choice(size, n_t, replace=False)] = True
    n_t, n_s = int(is_t.sum()), int((~is_t).sum())
    if n_t > len(tgt) or n_s > len(src):
        raise ValueError(f"stream needs {n_s} source / {n_t} target queries, pools have {len(src)} / {len(tgt)}")
    rows = np.empty(len(alpha), int)
    rows[is_t], rows[~is_t] = tgt[:n_t], src[:n_s]
    return rows, is_t


# ---------------------------------------------------------------- detectors


@dataclass
class DetectorConfig:
    ks_level: float  # alarm when the KS p-value is below this level
    kappa: float  # CUSUM allowance, in reference standard deviations
    h: float  # CUSUM decision threshold
    use_ks: bool = True
    use_cusum: bool = True


@dataclass
class Detector:
    """KS (every 50 queries, window 500) + two-sided CUSUM on the standardised score.

    After an alarm the detector is silent until `rearm()` installs a new reference window."""

    cfg: DetectorConfig
    ref: np.ndarray
    mu: float = 0.0
    sd: float = 1.0
    gp: float = 0.0
    gm: float = 0.0
    active: bool = True
    hist: list = field(default_factory=list)

    def __post_init__(self):
        self.set_reference(self.ref)

    def set_reference(self, ref: np.ndarray) -> None:
        self.ref = np.sort(np.asarray(ref, float))
        self.mu, self.sd = float(self.ref.mean()), float(self.ref.std())
        self.gp = self.gm = 0.0
        self.hist = []
        self.active = self.sd > 0 or self.cfg.use_ks

    def step(self, v: float) -> bool:
        """Feed one score; True if either detector alarms."""
        if not self.active:
            return False
        self.hist.append(v)
        alarm = False
        if self.cfg.use_cusum and self.sd > 0:
            u = (v - self.mu) / self.sd
            self.gp = max(0.0, self.gp + u - self.cfg.kappa)
            self.gm = max(0.0, self.gm - u - self.cfg.kappa)
            alarm = max(self.gp, self.gm) > self.cfg.h
        if self.cfg.use_ks and not alarm and len(self.hist) >= WINDOW and len(self.hist) % KS_EVERY == 0:
            p = ks_2samp(self.hist[-WINDOW:], self.ref, method="asymp").pvalue
            alarm = p < self.cfg.ks_level
        if alarm:
            self.active = False
        return alarm


def false_alarm_rate(scores: np.ndarray, cfg: DetectorConfig, k: int, rng: np.random.Generator,
                     n_streams: int = 20, length: int = 50_000) -> tuple[int, int]:
    """(alarms, exposure) on source-only streams resampled from `scores`, with the deployed reset logic:
    after an alarm the detector waits k labelled queries plus a new reference window of 500."""
    alarms = exposure = 0
    for _ in range(n_streams):
        stream = rng.choice(scores, length, replace=True)
        det = Detector(cfg, scores)
        i = 0
        while i < length:
            if det.step(stream[i]):
                alarms += 1
                start = i + 1 + k
                if start + WINDOW > length:
                    break
                det.set_reference(stream[start:start + WINDOW])
                i = start + WINDOW
                continue
            i += 1
        exposure += length
    return alarms, exposure


@dataclass
class OutcomeMonitor:
    """Two one-sided CUSUMs on the net gain of escalation, g = l - s - lambda, of sampled labelled queries.

    Under a well-placed threshold, escalated queries gain on average (E[g] > 0) and the others would lose
    (E[g] < 0). `up` accumulates escalations that do not pay, `down` non-escalated queries that would pay;
    either crossing h is an alarm. No reference distribution is needed: the break-even point is lambda.
    """

    kappa: float
    h: float
    lam: float
    up: float = 0.0
    down: float = 0.0

    def step(self, s: float, l: float, escalated: bool) -> bool:
        g = (l - s) - self.lam
        if escalated:
            self.up = max(0.0, self.up - g - self.kappa)
        else:
            self.down = max(0.0, self.down + g - self.kappa)
        return self.up > self.h or self.down > self.h

    def reset(self) -> None:
        self.up = self.down = 0.0


def outcome_false_alarm_rate(s, l, v, t: float, lam: float, every: int, kappa: float, h: float, k: int,
                             rng: np.random.Generator, n_streams: int = 20, length: int = 50_000) -> tuple[int, int]:
    """(alarms, exposure) of the outcome monitor on source-only streams resampled from labelled calibration
    data under the fixed source threshold t; after an alarm the monitor restarts k queries later."""
    alarms = exposure = 0
    for _ in range(n_streams):
        idx = rng.integers(0, len(s), length)
        mon = OutcomeMonitor(kappa, h, lam)
        i = every - 1
        while i < length:
            j = idx[i]
            if mon.step(s[j], l[j], v[j] > t):
                alarms += 1
                mon.reset()
                i += k + every
                continue
            i += every
        exposure += length
    return alarms, exposure


# ---------------------------------------------------------------- recalibration rules


def threshold_rule(t: float):
    return lambda v: v > t


def recalibrate(method: str, s, l, v, lam: float, cal: tuple | None = None):
    """Escalation rule from the labelled queries (s, l, v): 'R3' re-tunes the threshold on them alone;
    'R4' fits the isotonic benefit map on the calibration split pooled with them (equal total weight)."""
    if method == "R3":
        return threshold_rule(best_threshold(s, l, v, lam))
    if method == "R4":
        cs, cl, cv = cal
        vv = np.r_[cv, v]
        y = np.r_[cl - cs, l - s]
        w = np.r_[np.ones(len(cv)), np.full(len(v), len(cv) / len(v))]
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(vv, y, sample_weight=w)
        return lambda x: iso.predict(x) > lam
    raise ValueError(method)


def per_query_utility(s, l, esc, lam: float) -> np.ndarray:
    return np.where(esc, l, s) - lam * esc


def run_policy(s, l, v, is_t, lam: float, t_source: float, policy: dict, cal: tuple,
               detector_cfg: DetectorConfig | None = None, cal_scores: np.ndarray | None = None) -> dict:
    """Simulate one policy on one stream, prequentially.

    policy: {'kind': 'frozen' | 'scheduled' | 'triggered' | 'outcome' | 'hybrid', 'M': period,
    'k': labels per update, 'method': 'R3' | 'R4', and for outcome / hybrid 'every', 'kappa', 'h'}. Scheduled: labels are requested for the k queries served after every M-th
    query. Triggered: an alarm requests labels for the next k queries. Either way the new rule takes
    effect from the query after the k-th labelled one, so no label is used before its query is scored.
    Returns per-query utility, label masks, alarm and update steps.
    """
    n = len(s)
    kind, k = policy["kind"], policy.get("k", 0)
    segments = [(0, threshold_rule(t_source))]
    labels = np.zeros(n, bool)
    alarms, updates = [], []

    def update(first: int) -> int | None:
        last = first + k
        if last > n:
            return None
        labels[first:last] = True
        idx = np.arange(first, last)
        segments.append((last, recalibrate(policy["method"], s[idx], l[idx], v[idx], lam, cal)))
        updates.append(last)
        return last

    if kind == "scheduled":
        for first in range(policy["M"], n, policy["M"]):
            if update(first) is None:
                break
    elif kind == "triggered":
        det = Detector(detector_cfg, cal_scores)
        i = 0
        while i < n:
            if det.step(v[i]):
                alarms.append(i)
                last = update(i + 1)
                if last is None or last + WINDOW > n:
                    break
                det.set_reference(v[last:last + WINDOW])  # silent until the new reference window is complete
                i = last + WINDOW
                continue
            i += 1
    elif kind in ("outcome", "hybrid"):
        # a monitoring label for every `every`-th query feeds the outcome monitor; "hybrid" also runs the
        # score detectors, and an alarm from either one requests k labels and recalibrates
        mon = OutcomeMonitor(policy["kappa"], policy["h"], lam)
        det = Detector(detector_cfg, cal_scores) if kind == "hybrid" else None
        det_from, every = 0, policy["every"]
        i = 0
        while i < n:
            alarm = det is not None and i >= det_from and det.step(v[i])
            if i % every == every - 1:
                labels[i] = True
                alarm = mon.step(s[i], l[i], bool(segments[-1][1](v[i:i + 1])[0])) or alarm
            if alarm:
                alarms.append(i)
                last = update(i + 1)
                if last is None:
                    break
                mon.reset()
                if det is not None:
                    if last + WINDOW > n:
                        det = None
                    else:
                        det.set_reference(v[last:last + WINDOW])
                        det_from = last + WINDOW
                i = last
                continue
            i += 1
    esc = np.zeros(n, bool)
    bounds = [b for b, _ in segments] + [n]
    for (start, rule), end in zip(segments, bounds[1:]):
        if end > start:
            esc[start:end] = rule(v[start:end])
    return dict(u=per_query_utility(s, l, esc, lam), labels=labels, target_labels=labels & is_t,
                alarms=alarms, updates=updates)
