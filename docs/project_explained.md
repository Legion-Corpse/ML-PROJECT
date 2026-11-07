# Hidden-State Cascade Stability Under Query Distribution Shift: The Project Explained

A complete guide to what we built, why we built it, what we found, and why it matters. It starts from the
basics, so anyone on the team can explain any part of the paper and defend it under questioning. Every number
here comes from the final report ([`final_report.pdf`](final_report.pdf)); the full analysis is in
[`results_document.md`](results_document.md).

---

## 0. The thirty-second version

Large language models are expensive, so real systems often use a **cascade**: a small, cheap model answers
first, and only the questions it is likely to get wrong are passed ("escalated") to a big, expensive model. The
decision to escalate is made by a tiny classifier (a **probe**) that reads the small model's internal
activations, plus a **threshold** on the probe's score.

That threshold is tuned once, on one kind of traffic. **We asked what happens when the traffic changes.** We
built a controlled experiment in which we can dial the amount of change from 0% to 100%, measured exactly how
much value the cascade loses, worked out *where* the loss comes from with an exact accounting formula, and
tested seven ways to repair it, both on fixed test sets and on live-style streams.

The headline answers:

1. **A better error detector is not a better router.** The probe that best detects the small model's mistakes
   (AUROC 0.85) routes no better than random, because most of those mistakes are questions the big model also
   gets wrong. A probe trained on *both* models' outcomes routes well.
2. **The standard metric hides the damage.** Under moderate shift the probe's AUROC barely moves while the
   cascade's deployed utility is already falling.
3. **Most of the loss is not the router's fault, but the part that is lives in the threshold.** 72–87% of the
   domain-shift loss is the big model losing its advantage; the largest *recoverable* part is the stale
   threshold, and it grows to 23–37% of the loss when escalation is expensive.
4. **The fix is cheap.** Re-tuning just the threshold on 25–250 labelled examples recovers 90% of the
   recoverable loss. Label-free fixes do not work.
5. **Knowing when to fix it is the hard part.** Monitoring the probe's scores catches a domain shift within
   about 120 queries using a third of the labels a fixed schedule needs, but it misses most popularity shifts,
   which a small fixed label budget catches.
6. **It replicates** on a second model family (Llama) and on a mixed-family cascade.

---

## 1. The basics, from zero

### 1.1 Why cascades exist

Language models differ in cost by orders of magnitude. A 7-billion-parameter model costs many times more per
query than a 0.5-billion-parameter one, in compute, latency and money. Yet many queries are easy enough for
the small model. A **cascade** exploits this:

```mermaid
flowchart LR
    Q[Question] --> S[Small model answers]
    S --> P["Probe reads the small model's hidden states and gives a score v"]
    P -->|v ≤ t| K[Keep the small model's answer]
    P -->|v > t| L[Ask the large model instead]
```

![The cascade as run](figures/fig1_cascade_asrun.png)

An everyday analogy is a hospital: a general practitioner sees every patient (cheap), and only some patients
are referred to a specialist (expensive). The referral rule decides how good and how expensive the whole
system is.

### 1.2 What a probe is, and why we read hidden states

When a language model processes a question, every layer produces a vector of numbers (its *hidden state*).
Earlier research showed that these internal states encode whether the model is likely to be right, often more
reliably than the probabilities it outputs [6]–[8]. A **probe** is a small classifier (here, logistic
regression) trained on these vectors.

Why this is attractive for a cascade:

- **It is almost free.** The small model computes the hidden states anyway; a linear probe is one dot
  product.
- **It needs no extra model calls,** unlike methods that sample the model many times (semantic entropy, which
  we test as a baseline).
- **It can even work before the answer is generated:** the state at the end of the prompt is a usable signal.

We extract hidden states from 7 of the small model's 24 layers, each summarised three ways (the last prompt
token, the last answer token, and the mean over answer tokens), and train probes on every combination.

### 1.3 The threshold: one number that decides everything

The probe outputs a score *v*. The cascade escalates when *v* is above a threshold *t*. Choosing *t* is
choosing an operating point:

- a low threshold escalates almost everything (accurate, expensive);
- a high threshold escalates almost nothing (cheap, less accurate).

The threshold is tuned once, on a development set. **The whole project is about what happens to this number
when the world changes.**

### 1.4 Utility: putting accuracy and cost on one scale

To judge a cascade we need a single score that rewards accuracy and penalises cost. We use

> **Utility = accuracy − λ × escalation rate**

where λ (lambda) is the price of one escalation in accuracy points. Our headline value is λ = 0.2: calling the
big model is worth it only if it raises the chance of a correct answer by more than 20 percentage points for
that question. We also report λ = 0.05, 0.1, 0.3 and 0.5.

**Worked example (TriviaQA, our source data):**

| Policy | Accuracy | Escalation rate | Utility at λ = 0.2 |
|---|---:|---:|---:|
| Never escalate (small model only) | 0.153 | 0 | 0.153 |
| Always escalate (large model only) | 0.541 | 1 | 0.541 − 0.2 = **0.341** |
| A good cascade | between the two | in between | can beat both |

Escalating one question changes utility by (large correct − small correct − λ). So escalation pays only when
the large model is likely to fix a mistake the small model makes. This one line is the seed of our most
important finding (Section 4.1).

### 1.5 Distribution shift

A model or threshold tuned on one kind of data is deployed on data that drifts. We study two realistic kinds:

- **Domain shift (Family A):** the *type* of question changes. Source: TriviaQA (trivia). Targets: NQ-Open
  (real search-engine questions) and HotpotQA (multi-hop questions); SciQ (science) is exploratory.
- **Popularity shift (Family B):** the questions stay the same type but ask about **less famous entities**.
  PopQA records how popular each question's subject is, so we use the 40% most popular entities as the source
  and three progressively more obscure bands (T1, T2, T3) as targets.

Popularity shift is the subtle one: the questions *look* the same, but models know far less about obscure
entities. Real deployments see both kinds.

---

## 2. Why we chose this project

### 2.1 The practical problem

Cascades and routers are an increasingly common way to cut the cost of language models: FrugalGPT [2] and
RouteLLM [1] report large savings from routing between models. Hidden-state probes are among the cheapest and
strongest routing signals. But every deployed system faces drift, and a threshold tuned once is never
re-examined in most pipelines. If it silently stops being right, the system either wastes money (escalating
too much) or loses accuracy (escalating too little), and nobody notices until someone measures it.

### 2.2 The research gap

When we surveyed the literature, the two halves of this system were always studied separately:

- **Uncertainty and probe research** asks whether a signal still *ranks* errors well under shift, using
  ranking and calibration metrics such as AUROC [3], [4]. It never follows the signal into a decision with a
  cost.
- **Routing and cascade research** reports cost–quality curves on **fixed benchmarks** [1], [2]. It does not
  vary the amount of shift in a controlled way.
- **The closest decision-level study** [5] calibrates one model's abstention threshold on one domain and tests
  it on others: one model, not two, and one jump between domains rather than a graded shift.

Nobody in the work we reviewed had measured, along a *controlled, graded* shift:

1. how a hidden-state cascade's accuracy–cost behaviour degrades,
2. **where** the deployed loss comes from, and
3. **how many labels** it costs to recover it, and when to spend them.

These are exactly our three research questions (RQ1, RQ2, RQ3), and the three parts of the title: frontier
deformation (RQ1), threshold transfer regret (RQ2), and drift-triggered recalibration (RQ3).

### 2.3 Why the design choices make sense

| Choice | Reason |
|---|---|
| **Open-weight models** (Qwen2.5, Llama-3) | Probes need access to hidden states, which closed APIs do not expose; open weights also make the study reproducible. |
| **Closed-book short-answer QA** | Answers can be graded objectively against gold answers, so "correct" is measurable at scale (115,588 graded answers). |
| **Mixtures with exact severity** | Comparing benchmark A with benchmark B gives one data point; mixing them at 0%, 10%, …, 100% gives a dose–response curve, like a drug trial. |
| **Generate once, analyse offline** | Both models answer every question once (3.1 GPU-hours on free Kaggle GPUs); every analysis after that is CPU-only and repeatable. |
| **Pre-specified rules and hypotheses** | Model choice, probe selection and the six hypotheses were fixed before looking at results, so results cannot be cherry-picked. |

---

## 3. What we built, step by step

### 3.1 Data

- **57,794 questions** from five datasets: TriviaQA, NQ-Open, HotpotQA, SciQ and PopQA.
- Questions are de-duplicated within and across datasets. An audit of near-duplicates (token overlap ≥ 0.9)
  found only **2 of 15,000** Family A target questions resembling a TriviaQA question, and **no PopQA
  subject** shared between the popular source and the obscure target bands. So the shift is genuine: the
  target questions are not hidden copies of training questions.
- Fixed splits: probe-training, probe-validation and calibration data come only from the **source**; target
  data is never used for any design choice.

### 3.2 Models, chosen by a pre-registered rule

- **Main pair:** Qwen2.5-0.5B-Instruct (small) → Qwen2.5-7B-Instruct (large).
- Before the full run we did a **pilot**: a small trial run (500 questions per dataset) to check that the
  setup is worth spending the GPU budget on. Each check in the pilot is a **gate**, a pass/fail test written
  down *before* the pilot, together with what we would do if it failed. There were three:
  - **G1, grader:** the automatic grader agrees with careful manual grading on at least 95% of answers.
  - **G2, headroom:** on source questions the large model fixes at least 10% of the small model's mistakes
    (small wrong, large right) and is at least 10 accuracy points better overall. Without this headroom
    there is little for the router to win, so the study would be meaningless.
  - **G3, probe:** the best probe reaches AUROC ≥ 0.75 on held-out source data, so the hidden states carry
    a usable signal.
- We originally planned Qwen2.5-1.5B as the small model, but it **failed G2 on PopQA**: the 7B model fixed
  only 8.4% of questions and was 6.5 points better. The fallback written down in advance was the 0.5B model,
  which passed all three gates (G2 on PopQA: 15.9% fixed, 14.3 points better). We followed our own rule
  rather than our preference, which is what a pre-registered design requires.
- **Replications:** Llama-3.2-1B → Llama-3.1-8B, and a mixed-family cascade, Qwen2.5-0.5B → Llama-3.1-8B.
- Same prompt for all models: the model's own chat template, five hand-written examples, greedy decoding, at
  most 32 new tokens.

### 3.3 Grading the answers

Answers are graded against all accepted aliases: an exact match, or the alias appearing inside the answer
with at most five extra words and no hedging, negation or list. Grading is checked three ways:

1. **Stratified audit** of 896 answers: 96.1% agreement (95% interval 92.6–98.0%). SciQ reached only 82.8%,
   below the 90% line we fixed in advance, so **SciQ is reported as exploratory only.**
2. **Exact-match-only grading:** changes the key regret numbers by at most 0.003.
3. **An LLM judge** (Llama-3.1-8B-Instruct) re-graded all 115,588 answers: 97.6% agreement with the audit
   labels. All qualitative conclusions hold under it.

### 3.4 Two probes with different goals (the key design idea)

| Probe | What it predicts | Escalation score |
|---|---|---|
| **Correctness probe** | Will the *small* model be right? | 1 − P(small correct) |
| **Benefit probe** | Which of the four joint outcomes happens: both right, only small right, only large right, both wrong? | P(only large right) − P(only small right) = the **expected gain** from escalating |

The correctness probe is what most work would build: it detects the small model's errors. The benefit probe
directly estimates the quantity the decision depends on (Section 1.4). Each probe is trained for every layer ×
pooling combination (42 configurations per family, 84 per model pair), and the configuration is chosen on
validation data only.

Baselines: the answer's mean and minimum token log-probability, semantic entropy over five sampled answers, a
one-hidden-layer MLP probe, random routing, the two trivial policies, and an oracle router.

### 3.5 Controlled shift: the dose–response design

For a source and a target, the test set at severity α is a mixture: (1 − α) source questions and α target
questions, for α = 0, 0.1, …, 1. Mixtures are 3,000 questions (Family A) or 1,200 (Family B), drawn as nested
prefixes of fixed random orderings so neighbouring severities share questions (which smooths the curves), and
repeated over **five random seeds**.

For popularity shift we also run a **relation-stratified** control that keeps the mix of question types
(occupation, country, sport…) the same as the source, so we can separate "less famous entities" from "different
kinds of questions".

### 3.6 The metrics, in plain words

| Metric | Plain meaning | Why we need it |
|---|---|---|
| **Routing curve** | Accuracy if you escalate the top x% of questions by probe score, for every x. | Describes a router without picking a threshold. |
| **NRQ** (normalised routing quality) | Where the routing curve sits between random routing (0) and a perfect oracle (1). | One number for "how good is the ranking for *this* decision". |
| **FDA** (frontier deformation area) | Area between the routing curve before and after shift. | How far the whole accuracy–cost trade-off moved (RQ1). |
| **TTR** (threshold transfer regret) | Utility lost by keeping the old threshold instead of the best threshold for the new data. | The cost of not re-tuning (RQ2). |
| **AG** (adaptation gain) | TTR measured honestly: re-tune on half the data, evaluate on the other half. | Proves TTR is real, not overfitting. |
| **SRE** (safe routing envelope) | The severities and prices at which the frozen cascade still beats both trivial policies with 95% confidence. | Tells an engineer how far the system can be trusted. |

### 3.7 The loss decomposition: an exact accounting of where value goes

The deployed loss is the utility at the source minus the utility after shift, with the threshold left
unchanged. We split it **exactly** (the four parts always add up to the total) into:

| Term | Plain meaning | Can a router fix it? |
|---|---|---|
| **Capability** | The best trivial policy (always or never escalate) got worse: the models simply know less here. | No |
| **Headroom** | There is less room for *any* router to help (fewer questions that escalation fixes). | No |
| **Routing efficiency** | The probe captures a smaller share of the available room: its ranking got worse. | Partly (better probe) |
| **Transport** | The old threshold is in the wrong place for the new data. | **Yes, by re-tuning** |

Analogy: a shop's profit falls. Was it because the market shrank (capability), fewer customers were worth
targeting (headroom), the sales team got worse at picking them (efficiency), or the price list is out of date
(transport)? Only the last two are the shop's fault, and only the price list is cheap to fix. Headroom and
efficiency are split fairly using Shapley values from game theory, so the answer does not depend on the order
of the calculation.

### 3.8 Seven ways to repair the cascade (RQ3)

| Arm | What it does | Labels needed |
|---|---|---|
| R0 | Keep the old threshold (do nothing). | 0 |
| R1 | Keep the same escalation *rate* as at the source. | 0 |
| R2 | Re-tune on old data, re-weighted to look like the new data (importance weighting). | 0 |
| R3 | Re-tune the threshold on k labelled new examples (alone, or pooled with old data). | k |
| R4 | Re-calibrate the probe's scores with isotonic regression. | k |
| R5 | Re-train the probe itself with new labels. | k |
| R6 | Conformal risk control: a threshold with a statistical guarantee on missed fixes. | k |

Each is tested at label budgets k = 10 to 1,000, with 20 random draws per budget and five seeds: about a
quarter of a million recalibration trials for the main pair alone.

### 3.9 Live-style streams: *when* to pay for labels

A real system does not know when the shift happens. We replay streams of 7,000 (Family A) or 3,000 (Family B)
queries with **abrupt, gradual and recurring** shifts, scoring each query before its label could be used
(*prequential* evaluation, so no peeking at the future), and compare:

- **Frozen:** never update.
- **Scheduled:** request 100 labels every 1,000 queries and re-tune.
- **Score-triggered:** a Kolmogorov–Smirnov test and a CUSUM detector watch the probe's scores; an alarm
  triggers re-tuning. Detectors are calibrated beforehand to at most one false alarm per 10,000 queries.
- **Hybrid:** the score detectors plus an outcome monitor that labels one query in 20.

---

## 4. What we found, and why

### 4.1 A good error detector is not a good router

| Router (source data) | AUROC: small model wrong | AUROC: escalation helps | NRQ TriviaQA | NRQ PopQA |
|---|---:|---:|---:|---:|
| **Benefit probe** | 0.58 | **0.68** | **0.34** | **0.47** |
| Correctness probe | **0.85** | 0.48 | −0.03 | −0.21 |
| Mean log-probability | 0.79 | 0.50 | 0.02 | −0.12 |
| Semantic entropy | 0.77 | 0.52 | 0.04 | 0.00 |
| MLP benefit probe | 0.59 | 0.66 | 0.30 | 0.44 |

**What it shows.** The correctness probe is the best detector of the small model's mistakes (AUROC 0.85,
better than log-probabilities and semantic entropy), yet it routes **no better than random**. The benefit
probe is a worse error detector but the only router with clearly positive routing quality.

**Why.** On 44% of TriviaQA questions and 75% of PopQA questions, *both* models are wrong. Escalation fixes
only 41% and 16% respectively. An error detector sends exactly those hopeless questions to the expensive
model. In the hospital analogy, it is a GP who is excellent at spotting sick patients but refers the incurable
ones to the specialist, who cannot help them. The benefit probe asks the right question: *will the specialist
fix this?*

**Why it matters.** The usual way to pick a routing signal, "the one with the best AUROC", picks the wrong
probe. The MLP result shows that the *training target*, not model complexity, is what matters.

### 4.2 RQ1: under shift, the routing curve drops while AUROC looks fine

![Routing curves before and after shift](figures/res_fig3_routing_curves.png)

- Under full domain shift, the benefit probe's routing curve falls by about **0.26 accuracy** on average, at
  every escalation rate (FDA 0.256 on NQ-Open, 0.257 on HotpotQA); under popularity shift by about 0.12.
- NRQ drops from 0.34 to 0.19 (NQ-Open) and 0.12 (HotpotQA), and from 0.47 to 0.22–0.29 on the popularity
  bands.
- **Up to 40% shift, the "escalation helps" AUROC changes by at most 0.025, while threshold regret already
  rises from 0.004 to 0.017.** A team monitoring AUROC would declare the system healthy exactly when it starts
  losing value.

### 4.3 RQ2: where the loss comes from

![Loss decomposition](figures/res_fig6_decomposition.png)

| Target (full shift) | Total loss | Capability | Headroom | Efficiency | Transport |
|---|---:|---:|---:|---:|---:|
| NQ-Open | 0.335 | 0.289 | 0.001 | 0.007 | 0.037 |
| HotpotQA | 0.357 | 0.256 | 0.002 | 0.009 | 0.089 |
| PopQA T1 (relation-stratified) | 0.112 | 0.049 | 0.013 | 0.020 | 0.030 |
| PopQA T2 (relation-stratified) | 0.119 | 0.052 | 0.014 | 0.020 | 0.033 |
| PopQA T3 (relation-stratified) | 0.090 | 0.013 | 0.014 | 0.020 | 0.043 |

- **Domain shift: 72–87% of the loss is capability.** "Always escalate" is worth 0.341 on TriviaQA but −0.007
  on NQ-Open. No router can make the models know more.
- **The largest recoverable term is transport.** The source threshold escalates about 90% of queries, which was
  right on TriviaQA, and keeps doing so on targets where escalation rarely pays: the share of escalations that
  actually fix an answer falls from 0.43 to 0.17 and 0.12.
- **It depends on the price.** When escalation is cheap (λ ≤ 0.1) the cascade escalates 97–99% of queries and
  the loss is almost all capability. When escalation is expensive (λ = 0.3–0.5), transport grows to
  **23–37%** of the loss. The more economical the cascade, the more its threshold matters.
- **Popularity shift spreads the loss over all four terms** (capability 14–44%), so it is a different kind of
  failure.
- **The regret is real.** Re-tuning on half the data and testing on the other half recovers 0.092 on HotpotQA,
  matching the in-sample TTR of 0.093.
- **It is predictable.** The benefit probe's calibration error predicts its extra regret with Spearman
  ρ = 0.88 across 50 (dataset, severity) points; the correctness probe's does not (ρ = 0.04).
- **Grader sensitivity.** Under the LLM judge, transport is 0.009 (NQ-Open) and 0.042 (HotpotQA) instead of
  0.037 and 0.089; capability-largest, transport-largest-recoverable holds under both graders.

### 4.4 RQ3: recovering the loss

![Recovery by recalibration arm](figures/res_fig8_recovery.png)

- **Threshold re-tuning is the efficient repair.** At full shift it recovers 67–88% of the transport loss with
  only **10 labels** and **90% with 25–250 labels.** On HotpotQA, 100 labels take the cascade from −0.009
  (worse than never escalating) to 0.081, within 0.004 of the best possible threshold.
- **Pooling old and new labels** is more stable at moderate shift but caps out at 40–90% at full shift,
  because it effectively tunes for a half-shifted world. Isotonic recalibration (R4) behaves the same.
- **Label-free fixes fail.** Keeping the old escalation rate is no better than doing nothing from 50% shift
  upwards; importance weighting recovers at most 14%. They cannot know that the large model's advantage has
  collapsed, because that information exists only in labels.
- **Re-training the probe** helps only at moderate shift with about 500 labels (0.86–1.07 recovery at 60%
  shift) and never reaches 90% at full shift. The threshold, not the probe, is what broke.
- **Conformal risk control** keeps its guarantee on missed fixes (exceeded by at most 0.004 in three settings)
  but recovers utility only where fixable errors become rare: 89–100% on popularity shift, none on domain
  shift. A guarantee on *recall* is not a guarantee on *utility*, a useful negative result for anyone tempted
  to use it as a drop-in fix.

### 4.5 RQ3 in deployment: when to recalibrate

![Stream regret](figures/res_fig9_stream_regret.png)

Cumulative regret, with labels used in brackets (lower regret is better):

| Stream | Frozen | Scheduled | Score-triggered | Hybrid |
|---|---:|---:|---:|---:|
| Domain, abrupt | 272 | 45 (600) | **41 (190)** | 40 (578) |
| Domain, gradual | 159 | 40 (600) | 51 (285) | **38 (668)** |
| Popularity, abrupt | 82 | **10 (200)** | 54 (73) | 43 (251) |
| Popularity, gradual | 69 | **17 (200)** | 57 (55) | 44 (237) |

- **Domain shift:** score-triggered recalibration matches the fixed schedule with **a third of the labels**,
  detecting an abrupt shift within about 120 queries.
- **Popularity shift:** score detectors catch only 40–65% of shifts. The probe's scores barely move (KS
  statistic 0.06–0.07, against 0.21 for domain shift) even though the large model's success collapses. This
  is a **blind spot** of label-free monitoring.
- Adding a sparse outcome monitor raises detection to 92–95%, but it is slow (median 700–3,200 queries when
  used alone), so a small fixed label budget remains the safest choice for popularity drift.

### 4.6 Replication on two more model pairs

| | Qwen 0.5B → 7B | Llama 1B → 8B | Qwen 0.5B → Llama 8B |
|---|---:|---:|---:|
| Source NRQ, benefit / correctness | 0.34 / −0.03 | 0.38 / 0.30 | 0.33 / 0.15 |
| Capability share of domain-shift loss | 72–87% | 80–87% | 82–100% |
| Transport, NQ-Open / HotpotQA | 0.037 / 0.089 | 0.040 / 0.082 | 0.015 / 0.087 |
| Targets reaching 90% recovery with 25–250 labels | 5 of 5 | 3 of 5 | 4 of 5 |

The benefit probe is the best router in every pair, and capability dominates while transport is the largest
recoverable term everywhere. The differences follow the same mechanism: the stronger Llama-1B shares fewer
failures with its large model (28% of TriviaQA, against 44% for Qwen), so its correctness probe routes
reasonably (NRQ 0.30). Across the three pairs, the advantage of the benefit probe grows with the share of
questions both models fail (28%, 29%, 44%). In the mixed-family cascade, Qwen's hidden states predict when a
*Llama* model will fix Qwen's errors almost as well as for its own family (validation AUROC 0.65–0.69 against
0.67–0.73).

### 4.7 Hypotheses fixed before the analysis

| Hypothesis | Verdict |
|---|---|
| H1: popularity shift hits capability and headroom; domain shift hits routing efficiency and transport | Not supported (reversed in part) |
| H2: AUROC under-predicts the loss; TTR grows where the AUROC change is not significant | Descriptive support |
| H3: middle-layer, answer-mean probes lose less; post-generation states transport better | Partly supported |
| H4: the benefit probe has lower TTR than the correctness probe | Partly supported |
| H5: label-free arms recover much of TTR; re-tuning reaches 90% at ≤ 100 labels; refitting needs far more | Partly supported |
| H6: drift-triggered recalibration matches a schedule with fewer labels | Supported on domain shift only |

Some hypotheses failed, and we report that. Pre-registered hypotheses that can fail are evidence the
analysis was not tuned to tell a story.

---

## 5. What is new, and why it is impressive

### 5.1 Compared with the closest prior work

Based on what each paper reports:

| | Signal under shift | Two-model routing decision | Controlled, graded shift | Deployed cost–utility | Loss attribution | Label cost of repair | Live-stream monitoring |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Probe robustness under shift [3] | ✓ | – | partial | – | – | – | – |
| Uncertainty under dataset shift [4] | ✓ | – | ✓ | – | – | – | – |
| Selective QA under domain shift [5] | ✓ | one model (abstain) | – | partial | – | – | – |
| RouteLLM [1], FrugalGPT [2] | – | ✓ | – | ✓ | – | – | – |
| Cascade deferral theory [9] | – | ✓ | – | ✓ | – | – | – |
| **This project** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

Each strand covers one or two columns. Our study is the only one in this set that connects all of them.

### 5.2 The distinctive contributions

1. **A dose–response design for cascades.** Instead of "model on dataset A versus dataset B", we vary shift
   severity in exact 10% steps over five seeds, for two kinds of shift. This turns an anecdote into a curve
   and lets us find *where* things break (e.g. the cascade stays significantly better than trivial policies up
   to 60–70% domain shift but only 20–30% popularity shift).
2. **An exact accounting identity for deployed loss.** A four-term decomposition that always sums to the total
   (with a Shapley split), separating what no router can fix from what a router can fix. It turns "the
   cascade got worse" into a diagnosis with a prescription.
3. **A counter-intuitive, mechanistically explained, replicated finding.** "The best error detector is a
   random-level router" goes against the default practice of choosing routing signals by AUROC. We explain
   *why* (shared failures), predict *when* it gets worse (more shared failures), and confirm it on three model
   pairs, including across model families.
4. **Evidence that the standard metric is the wrong one for deployment.** AUROC stays flat while regret
   quadruples; calibration error predicts regret at ρ = 0.88. We propose and use deployment-relevant metrics
   (NRQ, FDA, TTR, AG, SRE).
5. **A label-budget comparison of seven repair strategies,** including importance weighting and conformal risk
   control, with a clear practical answer: re-tune the threshold, 25–250 labels.
6. **A realistic monitoring study** with false-alarm-calibrated detectors on prequential streams, which
   exposes a genuine blind spot (popularity drift is invisible to score monitoring) and tests an outcome-aware
   fix.
7. **A price-dependent picture.** The share of the loss that sits in the threshold grows from about 0% to
   23–37% as escalation becomes expensive, so the findings tell an engineer when maintaining the threshold is
   worth the effort.

### 5.3 Rigour and scale from an ML-project standpoint

- **Scale:** 57,794 questions × 2 models = 115,588 graded answers per pair; three model pairs; 84 probe
  configurations per pair; 11 severities × 5 seeds × 9 target variants; about 260,000 recalibration trials
  for the main pair; 8,400 stream runs.
- **Pre-registration:** pilot gates, fallback rules, probe-selection rule and six hypotheses fixed in advance;
  the small model was changed *because* the pre-registered gate said so.
- **No leakage:** every choice uses source data only; target data appears only in evaluation and in
  recalibration; the near-duplicate and shared-entity audit confirms clean splits.
- **Robustness:** five seeds, 1,000 stratified bootstrap resamples, held-out validation of regret (AG), three
  graders (rule, exact match, LLM judge), a relation-stratified control, and two replication pairs.
- **Honesty:** negative results (failed hypotheses, label-free fixes failing, conformal control failing on
  domain shift) are reported, and SciQ was demoted to exploratory when it missed our grading bar.
- **Efficiency and reproducibility:** the whole generation step cost 3.1 GPU-hours on free Kaggle GPUs; all
  analysis is offline; every table and figure regenerates from the committed outputs; the code has an
  automated test suite.

---

## 6. The practical takeaways

1. **Evaluate a cascade by its routing curve and deployed utility, not by the probe's AUROC.** AUROC can stay
   flat while utility falls.
2. **Train the probe on the joint outcome of both models** (the expected benefit of escalating), not on the
   small model's correctness.
3. **Treat the threshold as the component to maintain.** Monitor the score stream and a small sample of
   outcomes, keep a small scheduled label budget for shifts the scores cannot see, and re-tune the threshold on
   25–250 labels when either signal fires.

---

## 7. Limitations, and how to present them

| Limitation | Honest framing |
|---|---|
| Closed-book short-answer QA only | This is what makes correctness objectively measurable at scale; long-form tasks are future work. |
| Three model pairs from two families | Effects replicate across families and in a cross-family cascade; more families would strengthen generality. |
| Grader uncertainty | The rule grader under-credits paraphrases (5.4% false negatives) and the LLM judge is more lenient; the audit labels lie between them. Conclusions hold under both; only the *size* of the domain-shift transport term moves (by a factor of up to about two to four). |
| The decomposition is accounting, not causation | It says where the utility went, not what caused it; that is how we present it. |
| Detectors raised 1.1–2 false alarms per 10,000 queries on held-out traffic | Slightly above the calibrated budget of one; a known effect of calibrating on one split and deploying on another. |
| Small small-model (0.5B) | Chosen by a pre-registered headroom rule; the stronger Llama-1B replicates; the price sweep shows the threshold matters more for selective cascades. |

Acknowledging limitations with numbers attached strengthens the paper: it shows the team knows exactly how
far its claims extend.

---

## 8. Questions a judge may ask, with answers

**Why not just use a bigger, better small model?**
We pre-specified a headroom rule: the large model must fix at least 10% of source questions and beat the small
model by 10 points. The 1.5B model failed it on PopQA, so the rule selected the 0.5B fallback. A stronger
small model (Llama-3.2-1B, about 36% on TriviaQA) gives the same conclusions.

**Is AUROC not enough to evaluate a router?**
No. AUROC measures how well a score ranks errors, not whether escalating them pays. Our correctness probe has
the best AUROC (0.85) and routes at random level; up to 40% shift the benefit probe's AUROC moves by at most
0.025 while regret quadruples.

**How do you know the regret is not just overfitting the best threshold?**
We also measure adaptation gain: re-tune on one half of the shifted data, evaluate on the other half. On
HotpotQA it is 0.092 against an in-sample TTR of 0.093.

**Is the decomposition causal?**
It is an exact accounting identity, not a causal model, and we say so. Its value is diagnostic: it separates
loss no router can fix from loss a threshold update can fix.

**Why mixtures instead of real-world drift?**
Mixtures give an exactly known severity, so we get a dose–response curve and can see where performance
breaks. Real drift is usually a gradual change in the mix of query types, which is what a mixture is. We also
test realistic abrupt, gradual and recurring streams.

**How reliable is your grading?**
A stratified audit of 896 answers gives 96.1% agreement (92.6–98.0%). We also re-ran everything with
exact-match grading (TTR changes by at most 0.003) and with an LLM judge over all 115,588 answers. SciQ missed
our pre-set 90% bar and is excluded from confirmatory claims.

**Could there be data leakage?**
All probe, layer, pooling and threshold choices use source data only. Target data appears only in evaluation
and recalibration. The duplicate audit found 2 near-duplicates among 15,000 domain-shift target questions and
no shared PopQA entity between source and target bands.

**Are the results statistically meaningful?**
Five mixture seeds, 1,000 stratified bootstrap resamples, 20 label draws per budget, 20 stream orders. The safe
routing envelope uses the bootstrap 95% lower bound, and the calibration–regret correlation (ρ = 0.88) is
over 50 points.

**Why logistic-regression probes and not a neural network?**
They are cheap, standard in the probing literature and easy to interpret. We tested a one-hidden-layer MLP: it
does not beat the linear benefit probe (NRQ 0.30 against 0.34). The training target matters more than
capacity.

**Why did conformal risk control not fix the problem?**
It guarantees a missed-fix rate, which is recall of fixable errors. Under domain shift the source threshold
already escalates about 90%, so preserving its recall keeps escalating when escalation no longer pays. It
works where fixable errors become rare (popularity shift: 89–100% recovery).

**Why does score monitoring miss popularity shift?**
The probe reads the small model's state, which looks similar for famous and obscure entities (KS statistic
0.06–0.07). What collapses is the *large* model's knowledge, and that only shows up in labelled outcomes.

**What does this cost to run?**
3.1 GPU-hours on free Kaggle GPUs for the main pair's generation; everything else runs offline on a CPU.

**How would a company use this?**
Train the probe on paired outcomes; track routing curves and utility, not AUROC; monitor scores plus a small
outcome sample; keep a small scheduled label budget; re-tune the threshold on 25–250 labels when an alarm
fires.

**What is the single most important result?**
That the threshold, not the probe, is what needs maintaining, and that it is cheap to maintain: 25–250 labels
recover 90% of what a router can recover, while the probe's AUROC would never have warned you.

---

## 9. Glossary

| Term | Meaning |
|---|---|
| Cascade | Small model answers first; some queries are escalated to a large model. |
| Escalation | Sending a query to the large model. |
| Probe | A small classifier trained on a model's hidden states. |
| Hidden state | The vector a model layer produces for a token. |
| Pooling | How token states are summarised: last prompt token, last answer token, or mean over answer tokens. |
| λ (lambda) | The cost of one escalation, in accuracy points. |
| Utility | Accuracy − λ × escalation rate. |
| Pilot | A small trial run before the full experiment, used to check the setup. |
| Gate | A pass/fail check on the pilot, fixed in advance together with the action to take if it fails. |
| Pre-registration | Writing down hypotheses, rules and fallbacks before seeing the results, so they cannot be tuned to the data. |
| Severity α | The fraction of target questions in a test mixture. |
| AUROC | Probability a score ranks a random positive above a random negative (0.5 = random). |
| Routing curve, NRQ, FDA, TTR, AG, SRE | See Section 3.6. |
| Capability, headroom, efficiency, transport | The four terms of the loss decomposition (Section 3.7). |
| Recovery | The fraction of the threshold regret that a recalibration method wins back. |
| Prequential | Each query is scored before its label is used, as in real deployment. |
| KS test, CUSUM | Statistical tests that detect a change in a stream of numbers. |
| Conformal risk control | A method that picks a threshold with a guarantee on an expected error rate. |

---

## 10. Key numbers at a glance

| Quantity | Value |
|---|---|
| Questions / graded answers per pair | 57,794 / 115,588 |
| Generation compute (main pair) | 3.1 GPU-hours |
| Grader audit agreement | 96.1% (92.6–98.0%) on 896 answers |
| Correctness probe: AUROC / NRQ (TriviaQA) | 0.85 / −0.03 |
| Benefit probe: NRQ TriviaQA / PopQA | 0.34 / 0.47 |
| Both models wrong (TriviaQA / PopQA) | 44% / 75% |
| Routing-curve drop at full domain shift | about 0.26 accuracy |
| AUROC change up to 40% shift vs TTR | ≤ 0.025 vs 0.004 → 0.017 |
| Capability share of domain-shift loss | 72–87% |
| Transport share when escalation is expensive (λ = 0.3–0.5) | 23–37% |
| Calibration error vs regret (Spearman) | 0.88 (correctness probe: 0.04) |
| Labels for 90% recovery (threshold re-tuning) | 25–250 |
| Score-triggered vs scheduled (domain, abrupt) | regret 41 vs 45 with 190 vs 600 labels |
| Popularity shifts caught by score monitoring | 40–65% |

---

## 11. Where to find things

| What | Where |
|---|---|
| Final paper (IEEE format) | [`docs/final_report.pdf`](final_report.pdf), source [`final_report.tex`](final_report.tex) |
| Interactive demo (opens offline in a browser) | [`demo/simulator.html`](../demo/simulator.html) |
| Presenter script for the demo, split among the team | [`docs/demo_script.md`](demo_script.md) |
| Full results, discussion, all tables | [`docs/results_document.md`](results_document.md) |
| Methodology as submitted | [`docs/methodology_document.md`](methodology_document.md) |
| Literature review | [`docs/literature_review.pdf`](literature_review.pdf) |
| Analysis outputs behind every number | [`results/`](../results) |
| Code | [`submission/`](../submission): the `cascade_shift` library, the pipeline scripts and the Kaggle notebooks |

*Reference numbers [1]–[9] above follow the final report's reference list.*
