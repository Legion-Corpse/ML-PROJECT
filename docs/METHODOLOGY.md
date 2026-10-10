# Methodology

> **Superseded in part.** [`methodology_document.md`](methodology_document.md) (the submitted methodology) is authoritative wherever the two differ. It revises: the TTR estimand (empirical maximum, with the held-out adaptation gain reported separately), decomposition naming (capability / headroom / routing efficiency / transport), the signed escalation criterion, the prequential streaming protocol, R5 cross-fitting, label-budget accounting, the outcome-free G4 gate, the pilot drawn from probe-train and label-pool rows only, cross-dataset de-duplication, grader rejection of negations and alternative lists, pointwise SRE, and conditional bootstrap intervals.

This is the formal specification of the system, the shift protocol, the metrics and the experiments. Anything marked **pre-registered** is fixed before any results are seen.

---

## 1. System and notation

| Symbol | Meaning |
|---|---|
| $x \sim P$ | a query from distribution $P$ |
| $f_s, f_L$ | small and large model (greedy decoding) |
| $s(x), l(x) \in \{0,1\}$ | whether the small / large model's answer is correct |
| $h(x)\in\mathbb{R}^d$ | hidden-state feature of $f_s$ on $x$ (layer $\ell$, pooling $\rho$) |
| $v(x)$ | **escalation score** from the probe (higher means escalate) |
| $\pi_t$ | cascade policy: escalate iff $v(x) > t$ |
| $a_s, a_L$ | accuracy of $f_s$ / $f_L$ alone on $P$ |
| $p_{01}, p_{10}$ | $P(s{=}0,l{=}1)$ (escalating helps) and $P(s{=}1,l{=}0)$ (escalating hurts) |

The cascade's correctness on $x$ is $a_t(x) = l(x)$ if escalated, else $s(x)$.

- **Accuracy:** $A(t;P) = \mathbb{E}_P[a_t(x)]$
- **Escalation rate:** $r(t;P) = P(v(x) > t)$

### 1.1 Cost and operating modes
The primary cost axis is the **escalation rate** $r$. A cascade always pays for the small model, so with per-query FLOPs $c_s, c_L$ the normalised cost is $c_s/c_L + r$, an affine function of $r$. FLOP-normalised plots go in the appendix, using token counts $\times$ parameter counts.

Two operating modes are reported:

- **Utility mode (primary).** Maximise $U_\lambda(t;P) = A(t;P) - \lambda\, r(t;P)$. Here $\lambda$ is the price of one escalation in accuracy units: a query is worth escalating only if it fixes an error with probability above $\lambda$. **Pre-registered:** headline $\lambda = 0.2$, sweep $\lambda \in \{0.05, 0.1, 0.2, 0.3, 0.5\}$.
- **Budget mode (secondary).** Escalate a fixed fraction $B$ of traffic. The source threshold is the $(1-B)$-quantile of $v$ on source calibration data. **Pre-registered:** $B \in \{0.2, 0.4\}$.

---

## 2. Tasks, data and shift

**Task:** closed-book short-answer QA. The model answers in a few words with no retrieved context, and an automatic grader checks the answer against gold aliases. HotpotQA questions with a yes/no answer are excluded: closed-book, they are a coin flip and would add label noise.

### 2.1 Family A: domain and format shift (source TriviaQA)

| Split | Size | Use |
|---|---|---|
| TriviaQA train subset | 16,000 | probe training |
| TriviaQA train subset (disjoint) | 4,000 | probe hyperparameters / early stopping |
| TriviaQA train subset (disjoint) | 5,000 | **source calibration** (choosing $t_S$) |
| TriviaQA validation | 5,000 | source test |
| NQ-Open (dev+test) | 5,000 → 1,000 label pool + 4,000 test | near target |
| SciQ, asked open-form (questions that need the options removed) | 5,000 → 1,000 + 4,000 | domain target (science) |
| HotpotQA dev, questions only (yes/no answers excluded) | 5,000 → 1,000 + 4,000 | far target (multi-hop) |

### 2.2 Family B: difficulty shift (PopQA)
PopQA (14,267 questions) records how popular each question's subject entity is (Wikipedia page views).

- **Source:** the top 40% by popularity (~5,700 questions), split into 3,000 probe-train, 500 probe-validation, 1,000 calibration and ~1,200 test.
- **Targets:** the remaining 60%, split into three popularity bands T1 > T2 > T3 (~2,850 each). Each band has a 500-question label pool; the rest is test.
- **Confound:** popularity is correlated with relation type. Run a relation-stratified variant to control for it, where each band is resampled to match the source relation mix.

### 2.3 Graded shift
**Pre-registered:** for target $T$, the test distribution at severity $\alpha$ is the mixture
$$P_\alpha = (1-\alpha)\,P_S + \alpha\,P_T,\qquad \alpha \in \{0, 0.1, \dots, 1\}.$$
Each mixture is a fixed set of 3,000 queries in Family A and 1,200 in Family B (bounded by the PopQA source-test pool), drawn without replacement as nested prefixes of one permutation per pool and seed. Family B is also reported over its natural bands (T1 → T3).

**Measured severity.** Train a logistic domain classifier on PCA-reduced $h(x)$ to separate source-test from $P_\alpha$, and use its held-out AUROC $S(\alpha)\in[0.5,1]$ as the severity. This is the common x-axis when comparing across families.

---

## 3. Probe design factors

| Factor | Levels |
|---|---|
| Layer $\ell$ | Qwen2.5-1.5B (28 layers): {4, 8, 12, 16, 20, 24, 28}; Llama-3.2-1B (16 layers, replication pair only): {2, 4, …, 16}. Reported as relative depth. |
| Pooling $\rho$ | last answer token; mean over answer tokens; **last prompt token** (a pre-generation signal from the same forward pass) |
| Training target | **correctness**: $\hat g(h) \approx P(s{=}1\mid h)$, score $v = 1-\hat g$. **Benefit**: a 4-class head over the joint outcome $(s,l)$, score $v = \hat p_{01} - \hat p_{10} \approx \mathbb{E}[l - s \mid h]$ |
| Probe model | L2-regularised logistic regression on standardised features (primary); 1-hidden-layer MLP (secondary) |

The benefit probe needs no extra GPU time, because both models are run on every query anyway. If it is calibrated, the Bayes-optimal rule in utility mode is simply "escalate iff $v > \lambda$", and that rule would carry over to a new distribution as long as calibration holds there. This is the motivation for hypothesis H4.

**Non-hidden-state baselines** (also free): the small model's mean and minimum token log-probability for its answer. Stretch goal: semantic entropy from 5 samples per query.

---

## 4. Metrics

### 4.1 Frontier and reference curves
The **frontier** on $P_\alpha$ is $A_\alpha(r)$: the accuracy obtained by escalating the top-$r$ fraction of queries ranked by $v$, for $r \in [0,1]$ (101-point grid, trapezoid integration).

> Every threshold lands on a point of this curve. **The frontier therefore depends only on capability and ranking; the threshold only decides which point you land on.** This is what lets frontier deformation (RQ1) and threshold transport (TTR) be separated.

Reference curves on the same $P_\alpha$:

- **Random routing:** $A^{\text{rand}}(r) = a_s + r\,(a_L - a_s)$
- **Oracle routing:** $A^{\text{orc}}(r) = a_s + \min(r, p_{01}) - \max(0,\, r - (1 - p_{10}))$
- **Trivial utility:** $U^{\text{triv}} = \max(a_s,\; a_L - \lambda)$. Utility is linear in $r$, so no random mix beats the better endpoint, and beating $U^{\text{triv}}$ means beating random routing at any matched cost.
- **Oracle utility:** $U^{\text{orc}} = a_s + (1-\lambda)\,p_{01}$

### 4.2 RQ1: frontier deformation
- **FDA** (Frontier Deformation Area, raw accuracy units, signed; positive means degradation):
  $$\mathrm{FDA}(\alpha) = \int_0^1 \big[A_0(r) - A_\alpha(r)\big]\,dr$$
  Also report $\mathrm{FDA}_{[0,0.5]}$, restricted to the practical budget range.
- **NRQ** (Normalised Routing Quality: 0 = random routing, 1 = oracle):
  $$\mathrm{NRQ}(\alpha) = \frac{\int_0^1 (A_\alpha - A^{\text{rand}}_\alpha)\,dr}{\int_0^1 (A^{\text{orc}}_\alpha - A^{\text{rand}}_\alpha)\,dr}$$
  $\Delta\mathrm{NRQ}(\alpha) = \mathrm{NRQ}(0) - \mathrm{NRQ}(\alpha)$ is the part of the deformation due to ranking.
- **APGR** (RouteLLM): $\int_0^1 \frac{A_\alpha(r) - a_s}{a_L - a_s}\,dr$, reported for comparability. Marked undefined when $|a_L - a_s| < 0.03$.
- **Probe-only view, as in the literature:** AUROC, Brier score and ECE of the probe for its own target on $P_\alpha$. These are used to test H2.

### 4.3 Threshold transfer
- **TTR** (Threshold Transfer Regret; non-negative):
  $$\mathrm{TTR}_\lambda(\alpha) = U^*_\lambda(\alpha) - U_\lambda(t_S;P_\alpha),\qquad U^*_\lambda(\alpha) = \max_t U_\lambda(t;P_\alpha)$$
  $U^*$ is computed by **2-fold cross-fitting** (tune $t$ on one half, evaluate on the other, swap), so it is not optimistically biased. **Excess TTR** is $\mathrm{TTR}(\alpha) - \mathrm{TTR}(0)$.
- **Budget drift** (budget mode): $\Delta r_B(\alpha) = r(t_S^B; P_\alpha) - B$.
- **Score shift:** the KS statistic between the source and $P_\alpha$ distributions of $v$.

### 4.4 Safe Routing Envelope
$$\mathrm{SRE} = \{(\alpha,\lambda) : \mathrm{LCB}_{95}\big[U_\lambda(t;P_\alpha) - U^{\text{triv}}_\lambda(\alpha)\big] > 0\}$$
Here $\mathrm{LCB}_{95}$ is the lower end of the 95% bootstrap confidence interval. The envelope is computed for each threshold policy $t$: frozen, and each recalibration arm. It is shown as an $\alpha\times\lambda$ heatmap, with the scalar summary $\alpha_{\max}(\lambda)$, the largest severity at which the cascade is still safe. **How much a recalibration arm enlarges the envelope is the headline RQ3 result.**

---

## 5. RQ2: failure attribution (telescoping decomposition)

For a fixed $\lambda$, define headroom $H(\alpha) = U^{\text{orc}}(\alpha) - U^{\text{triv}}(\alpha)$ and routing efficiency
$$\eta(\alpha) = \frac{U^*(\alpha) - U^{\text{triv}}(\alpha)}{H(\alpha)} \in [0,1]$$
($\eta \ge 0$ because $t=\pm\infty$ recovers both trivial policies; with cross-fitted $U^*$ it can dip just below 0 from estimation noise, which is reported as is). The deployed utility loss $L(\alpha) = U(t_S;P_0) - U(t_S;P_\alpha)$ then decomposes **exactly** as

$$L(\alpha) = \underbrace{U^{\text{triv}}(0) - U^{\text{triv}}(\alpha)}_{\text{capability: marginal}} + \underbrace{\big(H(0)-H(\alpha)\big)\,\eta(0)}_{\text{capability: complementarity}} + \underbrace{H(\alpha)\big(\eta(0)-\eta(\alpha)\big)}_{\text{probe ranking}} + \underbrace{\mathrm{TTR}(\alpha) - \mathrm{TTR}(0)}_{\text{threshold transport}}$$

What each term means:
- **Marginal capability:** both models simply got worse (or better). No router can fix this.
- **Complementarity:** the room any router has to improve on the trivial policies changed, because the two models fail on more or less of the same questions.
- **Ranking:** the probe orders escalation candidates worse than it did on the source.
- **Transport:** the frontier is fine, but the source threshold lands on the wrong point of it. **This is the only term that threshold recalibration can recover.** Refitting the probe can also recover the ranking term. So RQ2 sets the ceiling on what RQ3 can achieve.

The split between complementarity and ranking depends on order. Report its Shapley average, $\tfrac12[(H_0-H_\alpha)(\eta_0+\eta_\alpha)]$ and $\tfrac12[(H_0+H_\alpha)(\eta_0-\eta_\alpha)]$, as the headline, with both orders in the appendix. The identity is enforced by `tests/test_metrics.py` (exact to 1e-12 for all three orders) on synthetic shifted data.

**Calibration** is not an accounting term: for a fixed ranking, the entire loss from a threshold rule is already captured by TTR. Miscalibration is the *mechanism*. Report the probe's ECE and the KS score shift against $\alpha$, and test how well they predict TTR.

---

## 6. RQ3: recovery efficiency

A **label** is one target query on which both models have been run and graded. Every labelled query therefore costs one large-model call, and this cost is reported.

| Arm | Labels $k$ | Method |
|---|---|---|
| R0 Frozen | 0 | $t_S$ unchanged |
| R1 Quantile-preserve | 0 | choose $t$ on the unlabelled target pool so the source escalation rate is kept |
| R2 Importance-weighted | 0 | domain classifier (source-calibration vs unlabelled target) gives weights $w=\hat p/(1-\hat p)$, clipped at the 99th percentile; re-tune $t$ on the weighted source calibration set |
| R3 Threshold re-tune | $k$ | re-tune $t$ on the $k$ target labels (pure-target and pooled-with-source variants) |
| R4 Benefit recalibration | $k$ | fit an isotonic map $v \mapsto \mathbb{E}[l-s\mid v]$ on the $k$ labels plus source calibration (target upweighted); escalate iff the mapped value $> \lambda$ |
| R5 Probe refit | $k$ | retrain the probe on source-train plus the $k$ target labels (target upweighted) |
| R6 Conformal risk control | $k$ | stretch goal |

**Pre-registered:** $k \in \{10, 25, 50, 100, 250, 500, 1000\}$, with 20 random label draws per $k$.

**Recovery fraction:** $\rho = \frac{U_{\text{arm}} - U_{\text{R0}}}{U^*(\alpha) - U_{\text{R0}}}$. It can exceed 1 for R5, because a refit can also recover ranking loss. **Labels-to-Recovery** $k_{90}(\alpha)$ is the smallest $k$ whose mean $\rho \ge 0.9$.

### 6.1 Streaming: drift-triggered vs scheduled recalibration
- **Streams** of 20,000 queries follow three drift schedules:
  1. *abrupt:* $\alpha$ jumps from 0 to $\alpha_1$ at step 5k;
  2. *gradual:* $\alpha$ rises linearly from 0 to 1 over steps 5k–15k;
  3. *recurring:* blocks alternate between source and target.

  A no-drift stream is used to measure false alarms.
- **Scheduled policy:** recalibrate with R3 or R4 every $M$ queries using $k$ labels.
- **Drift-triggered policy:** run a KS test on $v$ over a window of 500 queries against the source reference, plus a CUSUM on the mean of $v$. On an alarm, label the next $k$ queries, recalibrate, and reset the reference.
- **Metrics:** cumulative utility regret against a per-step oracle threshold, total labels used, detection delay, and false alarms per 10k queries. Results are compared as a Pareto curve of regret against labels.

---

## 7. Hypotheses (pre-registered)

- **H1.** Under difficulty shift (Family B), the deformation is dominated by the capability terms. Under domain shift (Family A), the ranking and transport terms dominate.
- **H2.** The drop in probe AUROC under-predicts deployed loss. TTR grows with $\alpha$ even where $\Delta$AUROC is not significant.
- **H3.** Middle-layer, answer-mean-pooled probes have a smaller ranking term than last-layer last-token probes, replicating Stacey et al. [11] inside a cascade. Post-generation states beat the pre-generation prompt state.
- **H4.** At comparable in-distribution AUROC, the benefit probe has lower TTR than the correctness probe.
- **H5.** The label-free arms (R1/R2) recover a substantial part of TTR at $k=0$. Threshold re-tuning reaches $k_{90}$ at $k \le 100$, while probe refitting needs an order of magnitude more labels.
- **H6.** Drift-triggered recalibration reaches the regret of scheduled recalibration with fewer labels.

---

## 8. Generation and grading protocol

- **Prompt:** the model's chat template. System message: *"Answer the question with a short answer only — a few words, no explanation."* Followed by 5 fixed, **hand-written** few-shot exemplars that come from no dataset, identical for every dataset (`cascade_shift/generation/prompts.py`). Any dataset question whose normalised text matches an exemplar is removed, and questions are de-duplicated within each dataset.
- **Decoding:** greedy, `max_new_tokens=32`, with `repetition_penalty=1.0` and sampling parameters explicitly unset, overriding model defaults (Qwen2.5 ships 1.05). The answer is the generated tokens up to EOS or the first newline, skipping leading whitespace tokens.
- **Grader:** normalise the prediction and the gold aliases (accent folding; lowercase; delete periods and apostrophes so that `U.S.A.` → `usa`; other punctuation becomes a space; drop articles and extra whitespace). The answer is correct if it exactly matches an alias, or if an alias is contained in the prediction and the prediction is at most 5 words longer than that alias.
- **Grader audit (sized for one person):** in the pilot, hand-label 50 random answers per dataset. In the final run, hand-label a random 100 per dataset **plus** every answer where exact match and the containment rule disagree, since only those are ambiguous. Report grader accuracy, and rerun the headline results with exact-match-only grading as a sensitivity check.
- **Features:** after generation, run one teacher-forced forward pass of the small model over prompt plus answer with `output_hidden_states=True`. Store the 7 layers × 3 poolings in fp16, plus token log-probabilities. Layer index $\ell$ means entry $\ell$ of the Hugging Face `hidden_states` tuple (entry 0 = embeddings; the last entry is after the final norm, the same in transformers 4.x and 5.x). An empty answer falls back to the prompt-last state for both answer poolings and is flagged.
- **Large model:** stores the answer, correctness and token counts only.

## 9. Statistical protocol
- Data splits are assigned once from a fixed master seed. 5 seeds then vary mixture sampling, label draws and probe fitting.
- 1,000-sample bootstrap over test queries for every metric, reporting 95% percentile confidence intervals. The SRE uses the lower bound.
- Paired bootstrap for within-query comparisons (e.g. benefit vs correctness probe).
- Headline settings are fixed in this document. Everything else is reported in full in the appendix, with no selective reporting.

## 10. Pilot gates (go / no-go)

| Gate | Criterion | If it fails |
|---|---|---|
| G1 grader | ≥ 95% agreement with the pilot's manual labels | refine normalisation and alias handling; drop SciQ if it stays below 90% |
| G2 headroom | on source: $p_{01} \ge 0.10$ and $a_L - a_s \ge 0.10$ | use Qwen2.5-0.5B as the small model |
| G3 probe | best-layer in-distribution AUROC ≥ 0.75 | more training data, the MLP probe, or PCA plus a stronger L2 penalty |
| G4 shift | at $\alpha=1$, at least one target per family with TTR separated from 0 by its confidence interval | swap in a further-away target (e.g. a GSM8K short-answer subset) |
