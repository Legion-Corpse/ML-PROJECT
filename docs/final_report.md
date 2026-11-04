# Hidden-State Cascade Stability Under Query Distribution Shift: Frontier Deformation, Threshold Transfer Regret, and Drift-Triggered Recalibration in Open-Weight Language Model Cascades

**Final Report**

Sankalp Arya (240905578) · Aditya Chetan Thakar (240905588) · Abhyuday Gupta (240905576) · Shaurya Jain (240905598)

---

## Abstract

A two-model cascade lets a small language model answer every query and escalates a query to a larger model when a probe, reading the small model's hidden states, scores it above a threshold. The threshold is fitted on one query distribution and then deployed on traffic that drifts. We measure what this costs. Both models answered 57,794 closed-book questions once; shift was then constructed offline as mixtures of a source and a target distribution with exactly known severity, for a domain shift (TriviaQA to NQ-Open and HotpotQA) and a popularity shift (popular to obscure PopQA entities). Under full domain shift the cascade's accuracy–cost curve drops by about 0.25 accuracy across all escalation rates, and at moderate shift its deployed utility already falls while the probe's AUROC stays flat. An exact accounting identity attributes 70–85% of the deployed loss to the large model's shrinking advantage, which no router can recover, and identifies the misplaced source threshold as the largest recoverable term, one that grows to a quarter to a third of the loss when escalation is priced higher. A probe trained on the joint outcome of both models routes well; a probe trained to detect the small model's errors, although a better error detector, routes no better than random, because most of the small model's errors are questions the large model also fails. Re-tuning the threshold on 25–250 target labels recovers 90% of the recoverable loss; label-free fixes do not. In live streams, score-triggered recalibration matches a fixed schedule with a third of the labels on domain shift but misses most popularity shifts, which leave the scores almost unchanged. The findings replicate on Llama-3.2-1B → Llama-3.1-8B and on a mixed-family cascade.

---

## 1. Introduction

Large language models differ by orders of magnitude in cost, and most queries do not need the largest one. A **cascade** exploits this: a small model answers every query, and a decision rule sends a query to a larger model only when the small model's answer is likely to be wrong. When the decision rule reads the small model's internal activations, as a lightweight linear **probe** on its hidden states, the routing decision costs almost nothing beyond the small model's own forward pass.

The decision rule ends in a threshold, and the threshold is a single number fitted on whatever traffic was available during development. Deployment traffic does not stay put: new question styles appear, topics move towards less familiar entities, and the probe's scores move with them. The same threshold can then land on a very different point of the accuracy–cost trade-off, escalating too much or too little.

Existing work evaluates the two halves of this system separately. Uncertainty signals under dataset shift, including hidden-state probes, are judged by their own ranking and calibration metrics [1], [2]; the closest decision-level precedent calibrates one model's abstention threshold on one question-answering domain and tests it on others [3]; and LLM routers and cascades are evaluated by cost–quality curves on fixed benchmarks [4], [5], not as a function of a controlled, graded shift. No study, to our knowledge, measures how a hidden-state cascade's accuracy–cost behaviour degrades as a shift grows, accounts for where the deployed loss comes from, and compares what it costs to recover it.

This project addresses that gap with a controlled measurement study around three research questions:

- **RQ1 (frontier stability).** How does the cascade's accuracy–cost routing curve change as query shift increases, beyond AUROC or accuracy at a single operating point?
- **RQ2 (failure attribution).** How much of the deployed loss comes from the models' capability, the room left for any router, the probe's routing efficiency, and the transport error of the source threshold?
- **RQ3 (recovery efficiency).** How many labels do recalibration strategies need to recover the loss of a frozen threshold, statically and in a live stream?

The contributions are:

1. A measurement design that turns two benchmarks into a dose–response curve, by mixing source and target queries at an exactly controlled severity, and an exact four-term accounting identity for the deployed loss.
2. Evidence, on three model pairs, that the probe's training target matters more than its representation: a probe trained on the joint outcome of both models routes well, while a better error detector does not route at all.
3. A comparison of seven recalibration strategies, from label-free to conformal, at fixed label budgets, and of scheduled, score-triggered and outcome-aware recalibration on prequential streams.

---

## 2. Background and related work

**Hidden-state probes.** A language model's internal activations encode whether its own answer is likely to be correct, often more reliably than its output probabilities [15], [16], [17]. Linear probes on these activations are cheap and accurate in distribution, but their robustness under shift depends on the layer and token position they read [1].

**Uncertainty under shift.** Predictive uncertainty degrades under dataset shift [2], and selective question answering, where a model abstains on questions it is unsure about, transfers poorly across domains [3]. These studies measure the uncertainty signal; they do not follow it into a deployed decision with a cost.

**Cascades and routing.** FrugalGPT [5] and RouteLLM [4] route queries between models to trade cost against quality and report cost–quality curves on fixed benchmarks. Learning-to-defer theory shows that the optimal deferral rule depends on the paired outcome of both models and that confidence-based deferral can fail [18], [19].

**Recalibration and monitoring.** Covariate-shift weighting [24], isotonic recalibration [25] and conformal risk control [23] adjust a decision rule to new data with different amounts of labelling; two-sample tests and CUSUM statistics detect drift without labels [26], [27].

---

## 3. Method

### 3.1 Cascade, cost and utility

For a query $x$ the small model $f_s$ answers, a probe gives an escalation score $v(x)$, and the cascade escalates iff $v(x) > t$. With $s(x), l(x) \in \{0,1\}$ the correctness of the small and large model, the cascade's correctness is $l(x)$ if escalated and $s(x)$ otherwise. Accuracy $A(t)$ and escalation rate $r(t)$ define the utility

$$U_\lambda(t) = A(t) - \lambda\, r(t),$$

where $\lambda$ is the price of one escalation in accuracy units (headline $\lambda = 0.2$, swept over $\{0.05, 0.1, 0.2, 0.3, 0.5\}$). Escalating a query changes utility by $l - s - \lambda$, so escalation pays only when $P(s{=}0, l{=}1) - P(s{=}1, l{=}0) > \lambda$ for that query.

### 3.2 Models, prompt and grading

The main pair is **Qwen2.5-0.5B-Instruct → Qwen2.5-7B-Instruct** [12]. A 1.5B small model was planned, but a pilot gate on headroom (the large model had to fix at least 10% of source questions and beat the small model by 10 points) failed for it on PopQA, and the pre-specified fallback to the 0.5B model passed. **Llama-3.2-1B-Instruct → Llama-3.1-8B-Instruct** [13], [14] and the mixed-family **Qwen2.5-0.5B → Llama-3.1-8B** are replications. Both models of a pair use their own chat template, the same five hand-written few-shot exemplars, greedy decoding and at most 32 new tokens.

Answers are graded offline against the gold aliases: an exact match, or the alias appearing as a whole-word span with at most five extra words, no negation or alternative marker, and no list. A stratified audit of 896 answers gave 96.1% agreement between the grader and the audit labels (Wilson 95% interval 92.6–98.0%). SciQ alone reached 82.8%, below the 90% line fixed in advance, so SciQ is reported as an exploratory target only. As a second grader, Llama-3.1-8B-Instruct judged every answer (97.6% agreement with the audit labels; 88.8% on SciQ, which therefore stays exploratory).

### 3.3 Hidden-state features and probes

After generation, one teacher-forced pass of the small model over prompt and answer stores its hidden states at seven of its 24 layers $\{4, 7, 11, 14, 17, 21, 24\}$ with three poolings: the last prompt token (a state available before any answer is generated), the last answer token, and the mean over answer tokens. The same pass stores the mean and minimum token log-probability of the answer.

Two L2-regularised logistic probes are trained per layer and pooling on standardised features:

- a **correctness probe** for $P(s = 1 \mid \mathbf{z})$, with escalation score $v = 1 - \hat P(s=1)$;
- a **benefit probe** over the four joint outcomes $(s, l)$, with escalation score $v = \hat p_{01} - \hat p_{10} \approx \mathbb{E}[l - s \mid \mathbf{z}]$, the expected gain from escalating.

The L2 strength is chosen by probe-validation log-loss and the reported configuration by probe-validation AUROC for each probe's own positive class. The baselines are the mean and minimum answer log-probability, semantic entropy over five sampled answers [20], a one-hidden-layer MLP probe, random routing, the two trivial policies (never or always escalate) and the oracle router.

### 3.4 Shift construction

For a source $P_S$ and target $P_T$ the test distribution at severity $\alpha$ is the mixture $P_\alpha = (1-\alpha)P_S + \alpha P_T$, $\alpha \in \{0, 0.1, \dots, 1\}$, drawn as nested prefixes of fixed permutations so that neighbouring severities share queries. **Family A** (domain shift) has TriviaQA [6] as source and NQ-Open [7], [8] and HotpotQA [10] as targets (SciQ [9] exploratory), with mixtures of 3,000 queries. **Family B** (popularity shift) has the 40% most popular PopQA [11] entities as source and three less popular bands T1 > T2 > T3 as targets, with mixtures of 1,200 queries, each run as drawn and with the source mix of question types imposed (relation-stratified). Five mixture seeds are used. A domain classifier on the probe features measures how separable each mixture is from the source. Questions are de-duplicated within and across datasets; an audit of the retained questions finds only 2 near-duplicates (token overlap ≥ 0.9) between TriviaQA and the 15,000 Family A target questions, and no PopQA subject entity shared between the source band and any target band.

### 3.5 Metrics

- **Routing curve** $A(r)$: accuracy when escalating the top-$r$ fraction by score, the threshold-free description of a router and a two-model generalisation of the risk–coverage curve of selective classification [21].
- **Normalised routing quality** NRQ: area between the routing curve and random routing, divided by the area between the oracle and random routing (0 = random, 1 = oracle).
- **Frontier deformation area** FDA: area between the source and the shifted routing curve.
- **Threshold transfer regret** $\text{TTR}(\alpha) = \hat U^{\max}(\alpha) - U(t_S; P_\alpha)$: utility lost by keeping the source threshold instead of the best threshold on the same queries; its held-out counterpart AG re-tunes on half of the queries and evaluates on the other half.
- **Loss decomposition.** With $U^{\text{triv}}$ the better trivial policy, $H$ the headroom between the oracle and $U^{\text{triv}}$, and $\eta$ the share of that headroom the probe captures, the deployed loss $L(\alpha) = U(t_S; P_0) - U(t_S; P_\alpha)$ splits exactly into

$$L = \underbrace{\Delta U^{\text{triv}}}_{\text{capability}} + \underbrace{\Delta H \cdot \bar\eta}_{\text{headroom}} + \underbrace{\bar H \cdot \Delta\eta}_{\text{routing efficiency}} + \underbrace{\Delta \text{TTR}}_{\text{transport}},$$

  with the headroom/efficiency split averaged over both orders (Shapley [22]).
- **Safe routing envelope**: the severities and prices at which the 95% lower bound of $U(t_S) - U^{\text{triv}}$ is above zero.

### 3.6 Recalibration

For RQ3 an adaptation sample (1,000 queries in Family A, 500 in Family B) is drawn from the source calibration split and the target label pool in the mixture proportions. Seven arms use it: **R0** keeps the source threshold; **R1** preserves the source escalation rate on unlabelled traffic; **R2** re-tunes on the calibration split with density-ratio weights [24]; **R3** re-tunes on $k$ labelled queries, alone or pooled with the calibration split; **R4** fits an isotonic map from score to benefit [25]; **R5** refits the probe; and **R6** applies conformal risk control [23] to the missed-fix rate. Recovery is the fraction of the transport loss an arm wins back.

In deployment, recalibration must also decide *when* to pay for labels. Prequential streams of 7,000 (Family A) or 3,000 (Family B) queries with abrupt, gradual and recurring shifts compare a fixed schedule (labels every 500 or 1,000 queries) with drift-triggered recalibration, using a KS test and CUSUM on the score stream [26], [27], and with an outcome-aware monitor that runs CUSUM statistics on a sparse labelled sample. All detectors are calibrated to at most one false alarm per 10,000 queries on source-only streams.

### 3.7 Protocol

Every probe, layer, pooling, L2 strength and threshold is chosen on source probe-training, probe-validation or calibration data by rules fixed in advance; no test or target outcome informs any choice. Static metrics carry 95% percentile intervals from 1,000 stratified bootstrap resamples [28]. All analysis runs offline on the stored generations (3.1 GPU-hours for the main pair), and every table and figure regenerates from the committed outputs.

---

## 4. Results

### 4.1 Capability and headroom

| Pool | $a_s$ | $a_L$ | Gap | Escalation fixes $p_{01}$ | Escalation breaks $p_{10}$ |
|---|---:|---:|---:|---:|---:|
| TriviaQA (source A) | 0.153 | 0.541 | 0.388 | 0.406 | 0.018 |
| NQ-Open | 0.053 | 0.193 | 0.140 | 0.155 | 0.015 |
| HotpotQA | 0.083 | 0.170 | 0.087 | 0.112 | 0.026 |
| PopQA source (source B) | 0.096 | 0.240 | 0.145 | 0.159 | 0.014 |
| PopQA T1 / T2 / T3 | 0.051 / 0.069 / 0.156 | 0.094 / 0.084 / 0.158 | 0.043 / 0.015 / 0.002 | 0.055 / 0.041 / 0.057 | 0.012 / 0.026 / 0.055 |

The large model's advantage collapses on both kinds of shift: on harder question types (NQ-Open, HotpotQA) because both models do worse, and on obscure entities because facts about rarely viewed entities are rare in any model's training text. T3's higher small-model accuracy comes from its mix of question types (many "what sport" and "what country" questions that a small model guesses correctly), which the relation-stratified control removes.

### 4.2 A good error detector is not a good router

| Router (source mixtures) | AUROC: small model wrong | AUROC: escalation helps | NRQ, TriviaQA | NRQ, PopQA |
|---|---:|---:|---:|---:|
| Benefit probe | 0.58 | **0.68** | **0.34** | **0.47** |
| Correctness probe | **0.85** | 0.48 | −0.03 | −0.21 |
| Mean log-probability | 0.79 | 0.50 | 0.02 | −0.12 |
| Semantic entropy | 0.77 | 0.52 | 0.04 | 0.00 |
| MLP benefit probe | 0.59 | 0.66 | 0.31 | 0.44 |

The hidden-state correctness probe is the best detector of the small model's errors, better than output log-probabilities and semantic entropy, yet it routes no better than random. Most of the small model's errors are questions the large model also fails (44% of TriviaQA and 75% of PopQA questions, against 41% and 16% that escalation fixes), so an error detector concentrates escalations where they gain nothing. The benefit probe learns the joint outcome and is the only kind of router with clearly positive routing quality; on PopQA the benefit probes are also the only routers whose tuned threshold beats both trivial policies. A non-linear MLP version does not improve on the linear one.

### 4.3 RQ1: the routing curve under shift

![Routing curves at the source (dashed) and at full shift (solid), with oracle and random references.](figures/res_fig3_routing_curves.png)

At full domain shift the benefit probe's routing curve lies below the source curve at every escalation rate, by 0.25 accuracy on average (FDA 0.254 [0.238, 0.271] on NQ-Open, 0.253 on HotpotQA), and by 0.11–0.13 on the first two popularity bands. Most of the drop is a vertical shift of the whole curve, as both models get worse; the rest is a flattening of the probe's ordering, with NRQ falling from 0.36 to 0.18 (NQ-Open) and 0.11 (HotpotQA), and from 0.48 to 0.18–0.29 on the popularity bands. The probe's "escalation helps" AUROC falls only from 0.68 to 0.55–0.60, so ranking metrics understate what deployment loses.

### 4.4 RQ2: where the loss comes from

![Decomposition of the deployed loss at full shift (benefit probe, mean of five seeds).](figures/res_fig6_decomposition.png)

*Benefit probe, $\lambda = 0.2$; Family A seed 0 with the results document's bootstrap intervals, Family B relation-stratified, mean of five seeds.*

| Target ($\alpha = 1$) | Loss $L$ | Capability | Headroom | Routing efficiency | Transport |
|---|---:|---:|---:|---:|---:|
| NQ-Open | 0.329 | 0.281 | 0.001 | 0.011 | 0.036 |
| HotpotQA | 0.349 | 0.247 | 0.002 | 0.011 | 0.088 |
| PopQA T1 / T2 / T3 (relation-stratified) | 0.112 / 0.119 / 0.090 | 0.049 / 0.052 / 0.013 | 0.013 / 0.014 / 0.014 | 0.020 / 0.020 / 0.020 | 0.030 / 0.033 / 0.043 |

On domain shift 70–85% of the loss is capability: at $\lambda = 0.2$ "always escalate" is worth 0.341 on TriviaQA but −0.007 on NQ-Open, and no router can make the models know more. The largest term a router can recover is **transport**: the source threshold escalates about 90% of queries, which was right on TriviaQA, and keeps doing so on targets where escalation no longer pays (precision of escalation falls from 0.43 to 0.17 and 0.12). The split depends on the price of escalation. At $\lambda \le 0.1$ the source threshold escalates 97–99% of queries and the loss is almost entirely capability; at $\lambda = 0.3$–0.5, where escalation is selective, transport grows to 23–37% of the domain-shift loss and capability falls to 52–65%. The more a cascade economises at the source, the more of its loss under shift sits in the threshold. Under popularity shift, once the relation mix is controlled, the loss spreads across all four terms. The size of the domain-shift transport term depends on the grader: the LLM judge credits the large model's coarser answers, so the large model loses less of its advantage and transport falls to 0.009 (NQ-Open) and 0.042 (HotpotQA). The audit labels lie between the two graders, and the qualitative pattern (capability largest, transport the largest recoverable term) holds under both. Threshold transfer regret is real rather than small-sample optimism (the held-out AG matches it, e.g. 0.095 vs 0.095 on HotpotQA), and it grows while ranking metrics stay flat: up to $\alpha = 0.4$ the "helps" AUROC changes by at most 0.025 while TTR rises from 0.004 to 0.011–0.016. The benefit probe's calibration error predicts its excess TTR closely (Spearman ρ = 0.88); the correctness probe's does not (ρ = 0.04). The frozen cascade stays significantly above both trivial policies up to $\alpha = 0.6$–0.7 on domain shift and only up to 0.2–0.3 on popularity shift.

### 4.5 RQ3: recovering the loss

![Recovery of the transport loss by recalibration arm at moderate (top) and full (bottom) shift.](figures/res_fig8_recovery.png)

- **Threshold re-tuning on target labels is the efficient repair.** At full shift it recovers 67–88% of the transport loss with 10 labels and reaches 90% at 25–250 labels; on HotpotQA 100 labels take the cascade from −0.009 (worse than doing nothing) to 0.081, within 0.004 of the best threshold. Across five seeds, recovery at 100 labels lies between 0.80 and 0.99.
- **Pooling with source data** stabilises re-tuning at moderate shift but caps recovery at full shift (40–90%), because it optimises for a half-shifted distribution. The isotonic map (R4) coincides with pooled re-tuning.
- **Label-free arms do not work.** Holding the source escalation rate fixed is no better than freezing, and usually worse, at every severity from 0.5 up; importance weighting recovers at most 14% at full shift.
- **Refitting the probe** pays off only at moderate shift with about 500 labels (recovery 0.86–1.07 at $\alpha = 0.6$), and never reaches 90% at full shift.
- **Conformal risk control** keeps the missed-fix rate within its target, as guaranteed, but protects the source's high escalation recall; it recovers utility only where the shift makes fixable errors rare (89–100% on the popularity bands with 250–500 labels, none on domain shift).

### 4.6 RQ3 in deployment

![Cumulative regret on streams for the frozen threshold, scheduled and drift-triggered recalibration.](figures/res_fig9_stream_regret.png)

| Stream | Frozen | Scheduled, 100 labels per 1,000 queries | Score-triggered | Hybrid (scores + 1 label in 20) |
|---|---:|---:|---:|---:|
| Domain, abrupt to $\alpha = 1$ | 272 | 45 (600 labels) | **41** (190) | 40 (578) |
| Domain, gradual | 159 | 40 (600) | 51 (285) | **38** (668) |
| Popularity, abrupt to $\alpha = 1$ | 82 | **10** (200) | 54 (73) | 43 (251) |
| Popularity, gradual | 69 | **17** (200) | 57 (55) | 44 (237) |

On domain shift, score-triggered recalibration matches a fixed schedule with a third of the labels: its detectors fire within about 120 queries of an abrupt change. On popularity shift they detect only 40–65% of the shifts, because the probe's scores barely move (KS 0.06–0.07, against 0.21 on domain shift) while the large model's success on the escalated queries collapses. Monitoring a sparse labelled sample of outcomes as well raises detection to 92–95%, but the outcome signal is noisy and slow, so a small fixed label schedule remains the safest choice there.

### 4.7 Replication across model pairs

| | Qwen 0.5B → 7B | Llama 1B → 8B | Qwen 0.5B → Llama 8B |
|---|---:|---:|---:|
| Source NRQ, benefit / correctness probe (TriviaQA) | 0.34 / −0.03 | 0.37 / 0.30 | 0.33 / 0.15 |
| Capability share of the domain-shift loss | 70–85% | 80–87% | 82–100% |
| Transport term, NQ-Open / HotpotQA | 0.036 / 0.088 | 0.041 / 0.084 | 0.015 / 0.087 |
| Targets reaching 90% recovery with 25–250 labels | 5 of 5 | 3 of 5 | 4 of 5 |

The benefit probe is the best router in every pair, capability dominates domain-shift loss, transport is the largest recoverable term, and threshold re-tuning on a few labels is the efficient repair. Where the pairs differ, the joint-outcome mechanism explains it: the stronger Llama-1B fails fewer questions together with its large model (28% of TriviaQA, against 44%), so its correctness probe routes reasonably there, and the gap between the two probe targets grows with the share of questions both models fail. In the mixed-family cascade, a probe reading Qwen's hidden states predicts when Llama-8B will fix Qwen's errors almost as well as it does for Qwen-7B (validation AUROC 0.65–0.69 against 0.67–0.73).

---

## 5. Discussion

**Why the benefit target matters.** Escalation changes utility by $l - s - \lambda$; the benefit probe estimates $\mathbb{E}[l - s]$ directly, while the correctness probe estimates $1 - \mathbb{E}[s]$ and ignores the large model. Whenever many errors are shared by both models, as for a weak small model or obscure questions, the two diverge, and only the benefit probe tracks the quantity the decision depends on. Its rule, "escalate if the expected benefit exceeds $\lambda$", also makes its failure mode diagnosable: its calibration error predicts its transport loss.

**Why the threshold, not the probe, needs maintaining.** After shift the probe still orders queries better than random; what breaks is the economics the threshold was fitted to. On the source, escalating almost everything paid; on the targets it does not. Locating the new break-even point is a one-dimensional search that a few dozen labels solve, whereas refitting a probe on a few hundred labels changes its ordering little and, at full shift, recovers less. The threshold's share of the loss also grows with the price of escalation, so the more selective the cascade, the more this maintenance is worth.

**Why monitoring scores is not enough.** A label-free detector can only see changes in the scores. Domain shift moves them; popularity shift changes the large model's success rate on the escalated queries without moving them. Outcome monitoring sees this but needs many labelled queries to separate a shift of a few hundredths in the mean gain from noise.

**Limitations.** All results come from closed-book short-answer question answering and three model pairs from two families. The rule-based grader under-credits correct paraphrases (false-negative rate 5.4% overall, higher for SciQ), while an LLM judge over-credits coarser answers; the audit labels lie between them. Exact-match grading changes TTR by at most 0.003, but judge grading halves the domain-shift transport loss, so its size is known only to within that range. The decomposition is an accounting of the loss, not a causal identification. The drift detectors raised 1.1–2 false alarms per 10,000 queries on test traffic, slightly above their calibrated budget.

---

## 6. Conclusion

A hidden-state cascade calibrated on one query distribution loses most of its value under shift, and most of that loss is the large model's own advantage disappearing, which no router can repair. Of what a router can repair, the largest part is the threshold, not the probe, and that part grows as escalation becomes more selective. Three practical rules follow. Evaluate a cascade by its routing curve and deployed utility, not by its probe's AUROC, which barely moves while utility collapses. Train the probe on the joint outcome of both models: the expected benefit of escalating, not the small model's correctness. And treat the threshold as the component to maintain: monitor the score stream and a small sample of outcomes, keep a small scheduled label budget for shifts the scores do not reveal, and re-tune the threshold on a few dozen to a few hundred target labels when either signal fires.

**Future work.** A larger audit or a stricter judge to narrow the grading range and return SciQ to the confirmatory set; other tasks and long-form answers, where correctness and escalation costs vary more; faster outcome monitoring that uses the probe's predicted benefit as a control variate; and larger small models, where the router-controlled terms should make up more of the loss.

---

## Appendix: status of the hypotheses

| Hypothesis | Verdict |
|---|---|
| H1: popularity shift → capability and headroom; domain shift → routing efficiency and transport | Not supported (reversed in part) |
| H2: AUROC under-predicts loss; TTR grows where the AUROC change is not significant | Supported |
| H3: middle-layer, answer-mean probes lose less; post-generation states transport better than the prompt state | Partly supported |
| H4: the benefit probe has lower TTR than the correctness probe | Supported |
| H5: label-free arms recover much of TTR; re-tuning reaches 90% at $k \le 100$; probe refitting needs far more labels | Partly supported |
| H6: drift-triggered recalibration matches scheduled recalibration with fewer labels | Supported on domain shift only |

---

## References

[1] J. Stacey, H. Orgad, K. Inui, B. Heinzerling, and N. S. Moosavi, "Hidden failures in robustness: Why supervised uncertainty quantification needs better evaluation," arXiv:2604.11662v1, 2026.

[2] Y. Ovadia et al., "Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift," in *Proc. NeurIPS*, 2019.

[3] A. Kamath, R. Jia, and P. Liang, "Selective question answering under domain shift," in *Proc. ACL*, 2020.

[4] I. Ong, A. Almahairi, V. Wu, W.-L. Chiang, T. Wu, J. E. Gonzalez, M. W. Kadous, and I. Stoica, "RouteLLM: Learning to route LLMs from preference data," in *Proc. ICLR*, 2025.

[5] L. Chen, M. Zaharia, and J. Zou, "FrugalGPT: How to use large language models while reducing cost and improving performance," *Trans. Mach. Learn. Res.*, 2024.

[6] M. Joshi, E. Choi, D. S. Weld, and L. Zettlemoyer, "TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension," in *Proc. ACL*, 2017.

[7] K. Lee, M.-W. Chang, and K. Toutanova, "Latent retrieval for weakly supervised open domain question answering," in *Proc. ACL*, 2019.

[8] T. Kwiatkowski et al., "Natural Questions: A benchmark for question answering research," *Trans. Assoc. Comput. Linguist.*, vol. 7, pp. 452–466, 2019.

[9] J. Welbl, N. F. Liu, and M. Gardner, "Crowdsourcing multiple choice science questions," in *Proc. Workshop on Noisy User-generated Text (W-NUT)*, 2017.

[10] Z. Yang et al., "HotpotQA: A dataset for diverse, explainable multi-hop question answering," in *Proc. EMNLP*, 2018.

[11] A. Mallen, A. Asai, V. Zhong, R. Das, D. Khashabi, and H. Hajishirzi, "When not to trust language models: Investigating effectiveness of parametric and non-parametric memories," in *Proc. ACL*, 2023.

[12] Qwen Team, "Qwen2.5 technical report," arXiv:2412.15115, 2024.

[13] A. Grattafiori et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024.

[14] Meta, "Llama 3.2 model card (Llama-3.2-1B-Instruct)," Hugging Face model repository meta-llama/Llama-3.2-1B-Instruct, 2024.

[15] S. Kadavath et al., "Language models (mostly) know what they know," arXiv:2207.05221, 2022.

[16] A. Azaria and T. Mitchell, "The internal state of an LLM knows when it is lying," in *Findings of EMNLP*, 2023.

[17] H. Orgad, M. Toker, Z. Gekhman, R. Reichart, I. Szpektor, H. Kotek, and Y. Belinkov, "LLMs know more than they show: On the intrinsic representation of LLM hallucinations," in *Proc. ICLR*, 2025.

[18] W. Jitkrittum, N. Gupta, A. K. Menon, H. Narasimhan, A. S. Rawat, and S. Kumar, "When does confidence-based cascade deferral suffice?" in *Proc. NeurIPS*, 2023.

[19] H. Mozannar and D. Sontag, "Consistent estimators for learning to defer to an expert," in *Proc. ICML*, 2020.

[20] S. Farquhar, J. Kossen, L. Kuhn, and Y. Gal, "Detecting hallucinations in large language models using semantic entropy," *Nature*, vol. 630, pp. 625–630, 2024.

[21] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in *Proc. NeurIPS*, 2017.

[22] L. S. Shapley, "A value for n-person games," in *Contributions to the Theory of Games II*, Annals of Mathematics Studies 28, Princeton Univ. Press, 1953, pp. 307–317.

[23] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, "Conformal risk control," in *Proc. ICLR*, 2024.

[24] R. J. Tibshirani, R. F. Barber, E. Candès, and A. Ramdas, "Conformal prediction under covariate shift," in *Proc. NeurIPS*, 2019.

[25] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017.

[26] S. Rabanser, S. Günnemann, and Z. C. Lipton, "Failing loudly: An empirical study of methods for detecting dataset shift," in *Proc. NeurIPS*, 2019.

[27] E. S. Page, "Continuous inspection schemes," *Biometrika*, vol. 41, no. 1/2, pp. 100–115, 1954.

[28] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York: Chapman & Hall, 1993.
