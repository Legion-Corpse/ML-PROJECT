"""Synthetic cascade data with controllable shift, for tests and for building analysis code early.

Generative story for one query:
  z ~ Bernoulli(alpha)                      domain (0 = source, 1 = target)
  d ~ N(z * difficulty_shift, 1)            latent difficulty
  h = d * u_z + z * domain_offset * w + noise   hidden-state features (d_feat dims)
  s ~ Bernoulli(sigmoid(-slope * d + bias_small))
  l ~ Bernoulli(sigmoid(-slope * d + bias_small + large_gap))
In the target domain the direction that encodes difficulty is rotated by `rotation` radians, so a
probe fitted on source loses ranking quality as alpha grows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticShift:
    d_feat: int = 32
    difficulty_shift: float = 0.8
    rotation: float = 0.9
    domain_offset: float = 1.5
    noise: float = 1.0
    slope: float = 1.5
    bias_small: float = 0.0
    large_gap: float = 1.2


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sample(n: int, alpha: float, seed: int, cfg: SyntheticShift = SyntheticShift()) -> dict[str, np.ndarray]:
    basis = np.random.default_rng(12345)  # fixed geometry shared by every call
    u0, u_perp, w = np.linalg.qr(basis.normal(size=(cfg.d_feat, 3)))[0].T
    u1 = np.cos(cfg.rotation) * u0 + np.sin(cfg.rotation) * u_perp

    rng = np.random.default_rng(seed)
    z = (rng.random(n) < alpha).astype(int)
    d = rng.normal(z * cfg.difficulty_shift, 1.0)
    direction = np.where(z[:, None] == 1, u1, u0)
    h = (d[:, None] * direction + (z * cfg.domain_offset)[:, None] * w
         + rng.normal(0, cfg.noise, (n, cfg.d_feat)))
    logit_s = -cfg.slope * d + cfg.bias_small
    s = (rng.random(n) < _sigmoid(logit_s)).astype(int)
    l = (rng.random(n) < _sigmoid(logit_s + cfg.large_gap)).astype(int)
    return {"h": h, "s": s, "l": l, "difficulty": d, "domain": z}
