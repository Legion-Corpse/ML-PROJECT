# Hidden-State Cascade Stability Under Query Distribution Shift

Frontier deformation, threshold transfer regret, and drift-triggered recalibration in open-weight language model cascades.

## Overview

The system under study is a two-model LLM cascade:

1. A **small open-weight model** answers the query.
2. A **lightweight probe** reads the small model's hidden activations and estimates whether that answer is correct.
3. An **escalation threshold** on the probe score decides whether to call a **larger model** instead.

The threshold is calibrated on a source query distribution. The project studies what happens to the cascade once deployment traffic drifts away from that distribution.

## Research questions

- **RQ1, frontier stability under shift:** How does the full accuracy-cost frontier of the cascade change as query shift increases, beyond AUROC or accuracy at a single operating point?
- **RQ2, failure attribution:** Is the degradation driven by changes in small/large model capability, by loss of probe ranking quality, by score miscalibration, or by transport error in the source-calibrated threshold?
- **RQ3, recovery efficiency:** When a frozen threshold becomes unreliable, how many target labels do scheduled or drift-triggered recalibration need to recover a useful routing region, compared with leaving the threshold frozen?

## Proposed measures

- **Frontier Deformation Area (FDA):** how far the shifted cost-accuracy curve departs from its source-calibrated counterpart.
- **Threshold Transfer Regret (TTR):** accuracy lost purely by carrying the source threshold into the shifted setting.
- **Safe Routing Envelope (SRE):** the shift severities and cost budgets within which the cascade still beats trivial always-escalate / never-escalate policies (equivalently, random routing at equal cost).

Full definitions, including NRQ and the exact RQ2 decomposition, are in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Repository layout

```
docs/
  literature_review.pdf            Literature survey (15 papers) and research gap
  literature_review_addendum.md    Corrections, missing related work, revised D.2 text
  METHODOLOGY.md                   Formal setup, metrics, decomposition, hypotheses
  PROJECT_PLAN.md                  Scope, Kaggle compute plan, phases, next steps
```

Start with [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).
