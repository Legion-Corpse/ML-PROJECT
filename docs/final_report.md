# Hidden-State Cascade Stability Under Query Distribution Shift: Frontier Deformation, Threshold Transfer Regret, and Drift-Triggered Recalibration in Open-Weight Language Model Cascades

Sankalp Arya (240905578) · Aditya Chetan Thakar (240905588) · Abhyuday Gupta (240905576) · Shaurya Jain (240905598)

**Abstract—**A two-model cascade lets a small language model answer every query and escalates to a larger model when a probe on the small model’s hidden states scores the query above a threshold. The threshold is fitted on one query distribution and deployed on traffic that drifts; we measure the cost. Both models answered 57,794 closed-book questions once. Shift was constructed offline as source–target mixtures of exactly known severity, for a domain shift (TriviaQA to NQ-Open and HotpotQA) and a popularity shift (popular to obscure PopQA entities). Under full domain shift the cascade’s accuracy–cost curve drops by about 0.26 accuracy at every escalation rate. At moderate shift its deployed utility already falls while the probe’s AUROC stays flat. An exact accounting identity attributes 72–87% of the domain-shift loss to the large model’s shrinking advantage, which no router can recover. The largest recoverable term is the misplaced source threshold, and its share grows to a quarter to a third of the loss when escalation is priced higher. A probe trained on the joint outcome of both models routes well. A probe trained to detect the small model’s errors is the better error detector but routes no better than random. Re-tuning the threshold on 25–250 target labels recovers 90% of the recoverable loss; label-free fixes do not. On live streams, score-triggered recalibration matches a fixed schedule with a third of the labels under domain shift but misses most popularity shifts. The findings replicate on Llama-3.2-1B$`\to`$Llama-3.1-8B and on a mixed-family cascade.

**Index Terms—**Distribution shift, drift detection, hidden-state probes, language model cascades, model routing, threshold recalibration.

## I. Introduction

Large language models differ by orders of magnitude in cost, and many queries do not need the largest one \[1\], \[2\]. A *cascade* exploits this. A small model answers every query, and a decision rule sends a query to a larger model only when the small model’s answer is likely to be wrong. If the decision rule is a lightweight linear *probe* on the small model’s hidden states, routing costs almost nothing beyond the small model’s own forward pass.

The decision rule ends in a threshold, and the threshold is a single number fitted on whatever traffic was available during development. Deployment traffic does not stay put: new question styles appear, topics move towards less familiar entities, and the probe’s scores move with them. The same threshold can then land on a very different point of the accuracy–cost trade-off, escalating too much or too little.

Existing work evaluates the two halves of this system separately. Uncertainty signals under dataset shift, including hidden-state probes, are judged by their own ranking and calibration metrics \[3\], \[4\]. The closest decision-level precedent calibrates one model’s abstention threshold on one question-answering domain and tests it on others \[5\]. LLM routers and cascades are evaluated by cost–quality curves on fixed benchmarks \[1\], \[2\], not along a controlled, graded shift. None of these lines of work measures how a hidden-state cascade’s accuracy–cost behaviour degrades as a shift grows, where the deployed loss comes from, or what it costs to recover it. This study addresses that gap with three research questions:

- **RQ1 (frontier stability).** How does the cascade’s accuracy–cost routing curve change as query shift increases, beyond AUROC or accuracy at a single operating point?

- **RQ2 (failure attribution).** How much of the deployed loss comes from the models’ capability, the room left for any router, the probe’s routing efficiency, and the transport error of the source threshold?

- **RQ3 (recovery efficiency).** How many labels do recalibration strategies need to recover the loss of a frozen threshold, statically and on a live stream?

The contributions are:

1.  a measurement design that turns two benchmarks into a dose–response curve by mixing source and target queries at an exactly controlled severity, and an exact accounting identity that splits the deployed loss into capability, headroom, routing efficiency and threshold transport;

2.  evidence that the probe’s training target matters more than its representation: a probe trained on the joint outcome of both models reaches an NRQ of 0.34–0.47, while the better error detector (AUROC 0.85) routes no better than random, and the benefit probe routes best on all three model pairs;

3.  a comparison of seven recalibration strategies at fixed label budgets, in which threshold re-tuning on 25–250 target labels recovers 90% of the recoverable loss and label-free strategies do not;

4.  a prequential stream evaluation of scheduled, score-triggered and outcome-aware recalibration, in which score-triggered recalibration matches a fixed schedule with a third of the labels under domain shift but misses most popularity shifts.

Section II reviews related work, Section III describes the method, Section IV reports the results, and Sections V and VI discuss them and conclude. Six hypotheses fixed before the analysis are assessed in the Appendix.

## II. Related Work

### A. Hidden-State Probes

A language model’s internal activations encode whether its own answer is likely to be correct, often more reliably than its output probabilities \[6\], \[7\], \[8\]. Linear probes on these activations are cheap and accurate in distribution, but their robustness under shift depends on the layer and token position they read \[3\].

### B. Uncertainty Under Shift

Predictive uncertainty degrades under dataset shift \[4\], and selective question answering, where a model abstains on questions it is unsure about, transfers poorly across domains \[5\]. These studies measure the uncertainty signal; they do not follow it into a deployed decision with a cost.

### C. Cascades and Routing

FrugalGPT \[2\] and RouteLLM \[1\] route queries between models to trade cost against quality and report cost–quality curves on fixed benchmarks. Learning-to-defer theory shows that the optimal deferral rule depends on the paired outcome of both models and that confidence-based deferral can fail \[9\], \[10\].

### D. Recalibration and Monitoring

Covariate-shift weighting \[11\], isotonic recalibration \[12\] and conformal risk control \[13\] adjust a decision rule to new data with different amounts of labelling. Two-sample tests and cumulative-sum (CUSUM) statistics detect drift without labels \[14\], \[15\].

## III. Method

### A. Cascade, Cost, and Utility

For a query $`x`$ the small model $`f_s`$ answers, a probe assigns an escalation score $`v(x)`$, and the cascade escalates iff $`v(x)>t`$ (Fig. 1). With $`s(x),l(x)\in\{0,1\}`$ the correctness of the small and the large model, the cascade’s correctness is $`l(x)`$ if the query is escalated and $`s(x)`$ otherwise. The accuracy $`A(t)`$ and the escalation rate $`r(t)`$ define the utility
``` math
U_\lambda(t) = A(t) - \lambda\, r(t), \tag{1}
```
where $`\lambda`$ is the price of one escalation in accuracy units (headline $`\lambda=0.2`$, swept over $`\{0.05,0.1,0.2,0.3,0.5\}`$). Escalating a query changes the utility by $`l-s-\lambda`$, so a query is worth escalating exactly when $`P(s{=}0,l{=}1\mid x)-P(s{=}1,l{=}0\mid x)>\lambda`$.

![Fig. 1](figures/fig1_cascade_asrun.png)

*Fig. 1. The cascade as run. The small model answers; a probe on its hidden states scores the answer, and the query is re-answered by the large model when the score exceeds the threshold $`t`$.*

### B. Models, Prompt, and Grading

The main pair is Qwen2.5-0.5B-Instruct$`\to`$Qwen2.5-7B-Instruct \[16\]. A 1.5B small model was planned. It failed a pilot gate on headroom on PopQA (the large model had to fix at least 10% of source questions and beat the small model by 10 points), and the pre-specified fallback to the 0.5B model passed. Llama-3.2-1B-Instruct$`\to`$Llama-3.1-8B-Instruct \[17\], \[18\] and the mixed-family Qwen2.5-0.5B$`\to`$Llama-3.1-8B are replications. Both models of a pair use their own chat template, the same five hand-written few-shot exemplars, greedy decoding and at most 32 new tokens.

Answers are graded offline against the gold aliases: an exact match, or the alias appearing as a whole-word span with at most five extra words, no negation or alternative marker, and no list. A stratified audit of 896 answers gave 96.1% agreement between the grader and the audit labels (Wilson 95% interval 92.6–98.0%). SciQ alone reached 82.8%, below the 90% line fixed in advance, so SciQ is reported as an exploratory target only. As a second grader, Llama-3.1-8B-Instruct judged every answer (97.6% agreement with the audit labels; 88.8% on SciQ, which therefore stays exploratory).

### C. Hidden-State Features and Probes

After generation, one teacher-forced pass of the small model over prompt and answer stores its hidden states at seven of its 24 layers, $`\{4,7,11,14,17,21,24\}`$. Each layer is read with three poolings: the last prompt token (a state available before any answer is generated), the last answer token, and the mean over answer tokens. The same pass stores the mean and minimum token log-probability of the answer. Two L2-regularised logistic probes are trained per layer and pooling on standardised features $`\mathbf{z}`$:

- a *correctness probe* for $`P(s=1\mid\mathbf{z})`$, with escalation score $`v=1-\hat P(s=1)`$;

- a *benefit probe* over the four joint outcomes $`(s,l)`$, with escalation score $`v=\hat p_{01}-\hat p_{10}\approx\mathbb{E}[l-s\mid\mathbf{z}]`$, the expected gain from escalating.

The L2 strength is chosen by probe-validation log-loss and the reported configuration by probe-validation AUROC for each probe’s own positive class. The baselines are the mean and minimum answer log-probability, semantic entropy over five sampled answers \[19\], and a one-hidden-layer MLP probe. Random routing, the two trivial policies (never or always escalate) and the oracle router are the references.

### D. Shift Construction

For a source $`P_S`$ and a target $`P_T`$ the test distribution at severity $`\alpha`$ is the mixture $`P_\alpha=(1-\alpha)P_S+\alpha P_T`$, $`\alpha\in\{0,0.1,\dots,1\}`$, drawn as nested prefixes of fixed permutations so that neighbouring severities share queries. *Family A* (domain shift) has TriviaQA \[20\] as source and NQ-Open \[21\], \[22\] and HotpotQA \[23\] as targets (SciQ \[24\] exploratory), with mixtures of 3,000 queries. *Family B* (popularity shift) has the 40% most popular PopQA \[25\] entities as source and three less popular bands T1 $`>`$ T2 $`>`$ T3 as targets, with mixtures of 1,200 queries. Each Family B mixture is run as drawn and with the source mix of question types imposed (relation-stratified). Five mixture seeds are used. A domain classifier on the probe features measures how separable each mixture is from the source. Questions are de-duplicated within and across datasets. An audit of the retained questions finds only 2 near-duplicates (token overlap $`\ge0.9`$) between TriviaQA and the 15,000 Family A target questions, and no PopQA subject entity shared between the source band and any target band.

### E. Metrics

- *Routing curve* $`A(r)`$: the accuracy when escalating the top-$`r`$ fraction by score, the threshold-free description of a router and a two-model generalisation of the risk–coverage curve of selective classification \[26\].

- *Normalised routing quality* (NRQ): the area between the routing curve and random routing, divided by the area between the oracle and random routing (0 = random, 1 = oracle).

- *Frontier deformation area* (FDA): the area between the source and the shifted routing curve.

- *Threshold transfer regret*, $`\mathrm{TTR}(\alpha)=\hat U^{\max}(\alpha)-U(t_S;P_\alpha)`$: the utility lost by keeping the source threshold $`t_S`$ instead of the best threshold on the same queries. Its held-out counterpart AG re-tunes the threshold on half of the queries and evaluates it on the other half.

- *Safe routing envelope* (SRE): the severities and prices at which the 95% lower bound of $`U(t_S)-U^{\mathrm{triv}}`$ is above zero.

*Loss decomposition.* Let $`U^{\mathrm{triv}}`$ be the utility of the better trivial policy, $`H`$ the headroom between the oracle router and $`U^{\mathrm{triv}}`$, and $`\eta=(\hat U^{\max}-U^{\mathrm{triv}})/H`$ the share of that headroom the probe captures. The deployed loss $`L(\alpha)=U(t_S;P_0)-U(t_S;P_\alpha)`$ splits exactly into
``` math
L=\underbrace{\Delta U^{\mathrm{triv}}}_{\text{capability}}+\underbrace{\Delta H\,\bar\eta}_{\text{headroom}}
+\underbrace{\bar H\,\Delta\eta}_{\text{efficiency}}+\underbrace{\Delta\mathrm{TTR}}_{\text{transport}},
\tag{2}
```
where $`\Delta`$ denotes the source value minus the shifted value (the shifted minus the source value for TTR) and bars denote the mean of the two. The headroom and efficiency terms are thus the Shapley split \[27\] of the change in $`\eta H`$.

### F. Recalibration

For RQ3 an adaptation sample (1,000 queries in Family A, 500 in Family B) is drawn from the source calibration split and the target label pool in the mixture proportions. Seven arms use it: R0 keeps the source threshold; R1 preserves the source escalation rate on unlabelled traffic; R2 re-tunes on the calibration split with density-ratio weights \[11\]; R3 re-tunes on $`k`$ labelled queries, alone or pooled with the calibration split; R4 fits an isotonic map from score to benefit \[12\]; R5 refits the probe; and R6 applies conformal risk control \[13\] to the missed-fix rate. Recovery is the fraction of the transport loss an arm wins back.

In deployment, recalibration must also decide *when* to pay for labels. Prequential streams of 7,000 (Family A) or 3,000 (Family B) queries with abrupt, gradual and recurring shifts compare three policies. A fixed schedule requests labels every 500 or 1,000 queries. Drift-triggered recalibration requests them when a Kolmogorov–Smirnov (KS) test or CUSUM on the score stream raises an alarm \[14\], \[15\]. A third policy adds an outcome-aware monitor that runs CUSUM statistics on a sparse labelled sample. All detectors are calibrated to at most one false alarm per 10,000 queries on source-only streams.

### G. Protocol

Every probe, layer, pooling, L2 strength and threshold is chosen on source probe-training, probe-validation or calibration data by rules fixed in advance. No test or target outcome informs any choice. Unless stated otherwise, reported values are means over the five mixture seeds at $`\lambda=0.2`$; Table I uses the full test pools. Uncertainty is assessed with 1,000 stratified bootstrap resamples \[28\], which also define the SRE, and with the spread over seeds. All analysis runs offline on the stored generations (3.1 GPU-hours for the main pair), and every table and figure regenerates from the committed outputs.

## IV. Results

### A. Capability and Headroom

**TABLE I.** Test-Pool Outcomes of the Main Pair

| Pool | $`a_s`$ | $`a_L`$ | Gap | $`p_{01}`$ | $`p_{10}`$ |
|---|---:|---:|---:|---:|---:|
| TriviaQA (source A) | 0.153 | 0.541 | 0.388 | 0.406 | 0.018 |
| NQ-Open | 0.053 | 0.193 | 0.140 | 0.155 | 0.015 |
| HotpotQA | 0.083 | 0.170 | 0.087 | 0.112 | 0.026 |
| PopQA source (source B) | 0.096 | 0.240 | 0.145 | 0.159 | 0.014 |
| PopQA T1 | 0.051 | 0.094 | 0.043 | 0.055 | 0.012 |
| PopQA T2 | 0.069 | 0.084 | 0.015 | 0.041 | 0.026 |
| PopQA T3 | 0.156 | 0.158 | 0.002 | 0.057 | 0.055 |

*$`a_s`$, $`a_L`$: accuracy of the small and the large model; $`p_{01}`$: share of questions that escalation fixes (small wrong, large right); $`p_{10}`$: share it breaks.*

The large model’s advantage collapses under both kinds of shift (Table I). On harder question types (NQ-Open, HotpotQA) both models do worse. On obscure entities both models fail more often, consistent with the finding that language models memorise facts about rarely viewed entities poorly \[25\]. The higher small-model accuracy on T3 comes from its mix of question types, with many “what sport” and “what country” questions that a small model guesses correctly. The relation-stratified control removes this effect and lowers the small model’s T3 accuracy to 0.083.

### B. A Good Error Detector Is Not a Good Router

**TABLE II.** Routers on the Source Mixtures ($`\alpha=0`$)

| Router | AUROC, small wrong (TriviaQA) | AUROC, escalation helps (TriviaQA) | NRQ, TriviaQA | NRQ, PopQA |
|---|---:|---:|---:|---:|
| Benefit probe | 0.58 | **0.68** | **0.34** | **0.47** |
| Correctness probe | **0.85** | 0.48 | $`-0.03`$ | $`-0.21`$ |
| Mean log-probability | 0.79 | 0.50 | 0.02 | $`-0.12`$ |
| Semantic entropy | 0.77 | 0.52 | 0.04 | 0.00 |
| MLP benefit probe | 0.59 | 0.66 | 0.31 | 0.44 |

The hidden-state correctness probe is the best detector of the small model’s errors, better than output log-probabilities and semantic entropy, yet it routes no better than random (Table II). Most of the small model’s errors are questions the large model also fails: both models fail 44% of TriviaQA and 75% of PopQA questions, while escalation fixes 41% and 16%. An error detector therefore concentrates escalations where they gain nothing. The benefit probe learns the joint outcome. Benefit probes are the only routers with an NRQ above 0.05 (0.31–0.47, against at most 0.04 for the others), and on PopQA the only routers whose tuned threshold beats both trivial policies. A non-linear MLP version does not improve on the linear one (Table II).

### C. RQ1: The Routing Curve Under Shift

![Fig. 2](figures/res_fig3_routing_curves.png)

*Fig. 2. Routing curves of the benefit and correctness probes on the source mixture ($`\alpha=0`$, dashed) and on the pure target ($`\alpha=1`$, solid), with the oracle and random routing at $`\alpha=1`$ (mixture seed 0).*

At full domain shift the benefit probe’s routing curve lies below the source curve at every escalation rate (Fig. 2). The average gap is 0.26 accuracy (FDA 0.257 on NQ-Open and 0.258 on HotpotQA; range over seeds 0.249–0.269), and 0.12 on the first two popularity bands. Most of the drop is a vertical shift of the whole curve, because both models get worse (the capability term in Table III). The rest is a flattening of the probe’s ordering: NRQ falls from 0.34 to 0.19 (NQ-Open) and 0.12 (HotpotQA), and from 0.47 to 0.22–0.29 on the popularity bands. The probe’s “escalation helps” AUROC falls from 0.68 to 0.56–0.61 under domain shift and from 0.75 to 0.56–0.61 under popularity shift.

### D. RQ2: Where the Loss Comes From

![Fig. 3](figures/res_fig6_decomposition.png)

*Fig. 3. Decomposition (2) of the deployed loss at full shift for the benefit probe ($`\lambda=0.2`$, mean of five seeds; rel.-strat.: relation-stratified; SciQ is exploratory).*

**TABLE III.** Decomposition of the Deployed Loss at Full Shift

| Target ($`\alpha=1`$) | $`L`$ | Capability | Headroom | Efficiency | Transport |
|---|---:|---:|---:|---:|---:|
| NQ-Open | 0.335 | 0.289 | 0.001 | 0.007 | 0.037 |
| HotpotQA | 0.357 | 0.256 | 0.002 | 0.009 | 0.089 |
| PopQA T1\* | 0.112 | 0.049 | 0.013 | 0.020 | 0.030 |
| PopQA T2\* | 0.119 | 0.052 | 0.014 | 0.020 | 0.033 |
| PopQA T3\* | 0.090 | 0.013 | 0.014 | 0.020 | 0.043 |

*Benefit probe, $`\lambda=0.2`$, mean of five seeds. \*Relation-stratified.*

**TABLE IV.** Domain-Shift Decomposition Across Escalation Prices

| λ | r_S | L, NQ-Open | Cap., NQ-Open | Trans., NQ-Open | L, HotpotQA | Cap., HotpotQA | Trans., HotpotQA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.99 | 0.350 | 99% | 0% | 0.371 | 100% | 0% |
| 0.1 | 0.97 | 0.349 | 100% | 2% | 0.370 | 96% | 6% |
| 0.2 | 0.90 | 0.335 | 87% | 11% | 0.357 | 72% | 25% |
| 0.3 | 0.74 | 0.292 | 65% | 23% | 0.303 | 52% | 37% |
| 0.5 | 0.29 | 0.165 | 63% | 24% | 0.135 | 52% | 31% |

*Benefit probe, $`\alpha=1`$, mean of five seeds. $`r_S`$: share of source traffic the frozen threshold escalates; Cap., Trans.: capability and transport shares of $`L`$.*

On domain shift 72–87% of the loss is capability (Fig. 3, Table III). At $`\lambda=0.2`$ “always escalate” is worth 0.341 on TriviaQA but $`-0.007`$ on NQ-Open, and no router can make the models know more. The largest term a router can recover is *transport*. The source threshold escalates about 90% of queries, which was right on TriviaQA. It keeps doing so on targets where escalation no longer pays, and the precision of escalation falls from 0.43 to 0.17 and 0.12. The split depends on the price of escalation (Table IV). At $`\lambda\le0.1`$ the source threshold escalates 97–99% of queries, and the loss is almost entirely capability. At $`\lambda=0.3`$–0.5, where escalation is selective, transport grows to 23–37% of the domain-shift loss and capability falls to 52–65%. The more a cascade economises at the source, the more of its loss under shift sits in the threshold. Under popularity shift, once the relation mix is controlled, the loss spreads across all four terms, with capability at 14–44% of it (Table III).

The size of the domain-shift transport term depends on the grader. The LLM judge credits the large model’s coarser answers, so the large model loses less of its advantage. Transport then falls from 0.037 to 0.009 on NQ-Open and from 0.089 to 0.042 on HotpotQA. The audit labels lie between the two graders, and the qualitative pattern (capability largest, transport the largest recoverable term) holds under both. Threshold transfer regret is real rather than small-sample optimism: the held-out AG matches it (0.092 against 0.093 on HotpotQA). It also grows while ranking metrics stay flat: up to $`\alpha=0.4`$ the “helps” AUROC changes by at most 0.025 while TTR rises from 0.004 to 0.011–0.017. The benefit probe’s calibration error predicts its excess TTR closely (Spearman $`\rho=0.88`$ over 50 target–severity points); the correctness probe’s does not ($`\rho=0.04`$). The 95% bootstrap lower bound of the frozen cascade’s margin over both trivial policies stays above zero up to $`\alpha=0.6`$–0.7 on domain shift and only up to 0.2–0.3 on popularity shift.

### E. RQ3: Recovering the Loss

![Fig. 4](figures/res_fig8_recovery.png)

*Fig. 4. Recovery of the transport loss by recalibration arm at moderate ($`\alpha=0.6`$, top) and full ($`\alpha=1`$, bottom) shift, benefit probe. R0–R4: five seeds $`\times`$ 20 label draws; R5: seed 0, five draws. The grey line marks 90% recovery.*

Fig. 4 compares the recalibration arms.

- *Threshold re-tuning on target labels is the efficient repair.* At full shift it recovers 67–88% of the transport loss with 10 labels and reaches 90% at 25–250 labels. On HotpotQA, 100 labels take the cascade from $`-0.009`$ (worse than doing nothing) to 0.081, within 0.004 of the best threshold. Across the five seeds, recovery at 100 labels lies between 0.80 and 0.99.

- *Pooling with source data* stabilises re-tuning at moderate shift but caps recovery at full shift (40–90%), because it optimises for a half-shifted distribution. The isotonic map (R4) coincides with pooled re-tuning.

- *Label-free arms do not work.* Holding the source escalation rate fixed is no better than freezing, and usually worse, at every severity from 0.5 upwards. Importance weighting recovers at most 14% at full shift.

- *Refitting the probe* pays off only at moderate shift with about 500 labels (recovery 0.86–1.07 at $`\alpha=0.6`$) and never reaches 90% at full shift.

- *Conformal risk control* keeps the average missed-fix rate at its target (exceeded by at most 0.004 in three settings). Because it protects the source’s high escalation recall, it recovers utility only where the shift makes fixable errors rare: 89–100% on the popularity bands with 250–500 labels, and none on domain shift.

### F. RQ3 in Deployment

![Fig. 5](figures/res_fig9_stream_regret.png)

*Fig. 5. Cumulative regret on streams for the frozen threshold, scheduled recalibration and drift-triggered recalibration (mean of 20 stream orders, threshold re-tuning on the requested labels).*

**TABLE V.** Stream Regret and Labels Requested

| Stream | Frozen | Scheduled | Score-triggered | Hybrid |
|---|---:|---:|---:|---:|
| Domain, abrupt | 272 | 45 (600) | **41** (190) | 40 (578) |
| Domain, gradual | 159 | 40 (600) | 51 (285) | **38** (668) |
| Popularity, abrupt | 82 | **10** (200) | 54 (73) | 43 (251) |
| Popularity, gradual | 69 | **17** (200) | 57 (55) | 44 (237) |

*Cumulative regret (labels requested per stream), mean over 20 orders and the confirmatory targets. Abrupt streams switch to $`\alpha=1`$. Scheduled: 100 labels every 1,000 queries; hybrid: score detectors plus one labelled query in 20.*

On domain shift, score-triggered recalibration matches a fixed schedule with a third of the labels (Fig. 5, Table V). Its detectors fire within about 120 queries of an abrupt change. On popularity shift they detect only 40–65% of the shifts. The probe’s scores barely move (KS statistic 0.06–0.07, against 0.21 on domain shift), while the large model’s success on the escalated queries collapses. Monitoring a sparse labelled sample of outcomes as well raises detection to 92–95%. The outcome signal is noisy and slow, however (the outcome monitor alone needs a median of 700–3,200 queries to fire), so a small fixed label schedule gives the lowest regret there (Table V).

### G. Replication Across Model Pairs

**TABLE VI.** Replication on Three Model Pairs

|  | Qwen 0.5B → 7B | Llama 1B → 8B | Qwen 0.5B → Llama 8B |
|---|---:|---:|---:|
| Source NRQ<sup>a</sup> | 0.34 / $`-0.03`$ | 0.38 / 0.30 | 0.33 / 0.15 |
| Capability share<sup>b</sup> | 72–87% | 80–87% | 82–100% |
| Transport<sup>c</sup> | 0.037 / 0.089 | 0.040 / 0.082 | 0.015 / 0.087 |
| 90% recovery<sup>d</sup> | 5 of 5 | 3 of 5 | 4 of 5 |

*$`\lambda=0.2`$, mean of five seeds. <sup>a</sup>Benefit / correctness probe, TriviaQA. <sup>b</sup>Of the domain-shift loss. <sup>c</sup>NQ-Open / HotpotQA. <sup>d</sup>Targets on which threshold re-tuning recovers 90% of the transport loss with 25–250 target labels at $`\alpha=1`$.*

The benefit probe is the best router in every pair, capability dominates the domain-shift loss, transport is the largest recoverable term, and threshold re-tuning on a few labels is the efficient repair (Table VI). Where the pairs differ, the difference is consistent with the joint-outcome mechanism. The stronger Llama-1B fails fewer questions together with its large model (28% of TriviaQA, against 44%), so its correctness probe routes reasonably there (NRQ 0.30). Across the three pairs, the gap between the two probe targets grows with the share of TriviaQA questions both models fail (28%, 29% and 44%). In the mixed-family cascade, a probe reading Qwen’s hidden states predicts when Llama-8B will fix Qwen’s errors almost as well as it does for Qwen-7B (validation AUROC 0.65–0.69 against 0.67–0.73).

## V. Discussion

### A. Why the Benefit Target Matters

Escalation changes the utility by $`l-s-\lambda`$. The benefit probe estimates $`\mathbb{E}[l-s]`$ directly, while the correctness probe estimates $`1-\mathbb{E}[s]`$ and ignores the large model. When both models share many errors, as with a weak small model or obscure questions, the two scores diverge. Only the benefit probe then tracks the quantity the decision depends on. Its rule, “escalate if the expected benefit exceeds $`\lambda`$”, also makes its failure mode diagnosable: its calibration error predicts its transport loss ($`\rho=0.88`$, Section IV-D).

### B. Why the Threshold, Not the Probe, Needs Maintaining

After shift the probe still orders queries better than random (NRQ 0.12–0.29). What breaks is the economics the threshold was fitted to. On the source, escalating almost everything paid; on the targets it does not. Locating the new break-even point is a one-dimensional search that 25–250 target labels solve, whereas refitting the probe never reaches 90% recovery at full shift (Section IV-E). The threshold’s share of the loss also grows with the price of escalation (Table IV), so the more selective the cascade, the more this maintenance is worth.

### C. Why Monitoring Scores Is Not Enough

A label-free detector can only see changes in the scores. Domain shift moves them; popularity shift changes the large model’s success rate on the escalated queries without moving them. Outcome monitoring sees this change, but it needs many labelled queries to separate a shift of a few hundredths in the mean gain from noise (Section IV-F).

### D. Limitations

All results come from closed-book short-answer question answering and three model pairs from two families. The rule-based grader under-credits correct paraphrases (false-negative rate 5.4% overall, higher for SciQ), while an LLM judge over-credits coarser answers. The audit labels lie between them. Exact-match grading changes TTR by at most 0.003, but judge grading cuts the domain-shift transport loss by half or more, so its size is known only to within that range. The decomposition is an accounting of the loss, not a causal identification. The drift detectors raised 1.1–2 false alarms per 10,000 queries on test traffic, above their calibrated budget of one.

## VI. Conclusion

A hidden-state cascade calibrated on one query distribution loses most of its utility under shift: at full domain shift it falls from 0.348 to at most 0.014. Under domain shift, 72–87% of that loss is the large model’s own advantage disappearing, which no router can repair. Of what a router can repair, the largest part is the threshold, not the probe, and that part grows as escalation becomes more selective. Three practical rules follow. Evaluate a cascade by its routing curve and deployed utility, not by its probe’s AUROC, which can stay flat while the utility falls. Train the probe on the joint outcome of both models: the expected benefit of escalating, not the small model’s correctness. Finally, treat the threshold as the component to maintain. Monitor the score stream and a small sample of outcomes, keep a small scheduled label budget for shifts the scores do not reveal, and re-tune the threshold on 25–250 target labels when either signal fires.

Four directions remain open. A larger audit or a stricter judge would narrow the grading range and could return SciQ to the confirmatory set. Other tasks and long-form answers would test settings where correctness and escalation costs vary more. Outcome monitoring could be made faster by using the probe’s predicted benefit as a control variate. Larger small models are expected to shift more of the loss into the router-controlled terms (Table IV).

## Appendix: Status of the Hypotheses

Table VII lists the six hypotheses fixed before the analysis and their status.

**TABLE VII.** Status of the Pre-Specified Hypotheses

| Hypothesis | Status |
|---|---|
| H1: popularity shift $`\to`$ capability and headroom; domain shift $`\to`$ routing efficiency and transport | Not supported (reversed in part) |
| H2: AUROC under-predicts the loss; TTR grows where the AUROC change is not significant | Supported |
| H3: middle-layer, answer-mean probes lose less; post-generation states transport better than the prompt state | Partly supported |
| H4: the benefit probe has lower TTR than the correctness probe | Supported |
| H5: label-free arms recover much of TTR; re-tuning reaches 90% at $`k\le100`$; probe refitting needs far more labels | Partly supported |
| H6: drift-triggered recalibration matches scheduled recalibration with fewer labels | Supported on domain shift only |

## References

[1] I. Ong *et al.*, “RouteLLM: Learning to route LLMs from preference data,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025.

[2] L. Chen, M. Zaharia, and J. Zou, “FrugalGPT: How to use large language models while reducing cost and improving performance,” *Trans. Mach. Learn. Res.*, 2024.

[3] J. Stacey, H. Orgad, K. Inui, B. Heinzerling, and N. S. Moosavi, “Hidden failures in robustness: Why supervised uncertainty quantification needs better evaluation,” arXiv:2604.11662v1, 2026.

[4] Y. Ovadia *et al.*, “Can you trust your model’s uncertainty? Evaluating predictive uncertainty under dataset shift,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019.

[5] A. Kamath, R. Jia, and P. Liang, “Selective question answering under domain shift,” in *Proc. 58th Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2020, pp. 5684–5696.

[6] S. Kadavath *et al.*, “Language models (mostly) know what they know,” arXiv:2207.05221, 2022.

[7] A. Azaria and T. Mitchell, “The internal state of an LLM knows when it’s lying,” in *Findings Assoc. Comput. Linguistics: EMNLP*, 2023, pp. 967–976.

[8] H. Orgad *et al.*, “LLMs know more than they show: On the intrinsic representation of LLM hallucinations,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025.

[9] W. Jitkrittum, N. Gupta, A. K. Menon, H. Narasimhan, A. S. Rawat, and S. Kumar, “When does confidence-based cascade deferral suffice?” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2023.

[10] H. Mozannar and D. Sontag, “Consistent estimators for learning to defer to an expert,” in *Proc. 37th Int. Conf. Mach. Learn. (ICML)*, 2020, pp. 7076–7087.

[11] R. J. Tibshirani, R. F. Barber, E. J. Candès, and A. Ramdas, “Conformal prediction under covariate shift,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019.

[12] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 1321–1330.

[13] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, “Conformal risk control,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.

[14] S. Rabanser, S. Günnemann, and Z. C. Lipton, “Failing loudly: An empirical study of methods for detecting dataset shift,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019.

[15] E. S. Page, “Continuous inspection schemes,” *Biometrika*, vol. 41, no. 1/2, pp. 100–115, 1954.

[16] A. Yang *et al.*, “Qwen2.5 technical report,” arXiv:2412.15115, 2024.

[17] A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian *et al.*, “The Llama 3 herd of models,” arXiv:2407.21783, 2024.

[18] , “Llama 3.2 model card,” Hugging Face, 2024. \[Online\]. Available: <https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct>

[19] S. Farquhar, J. Kossen, L. Kuhn, and Y. Gal, “Detecting hallucinations in large language models using semantic entropy,” *Nature*, vol. 630, pp. 625–630, 2024.

[20] M. Joshi, E. Choi, D. S. Weld, and L. Zettlemoyer, “TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension,” in *Proc. 55th Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2017, pp. 1601–1611.

[21] K. Lee, M.-W. Chang, and K. Toutanova, “Latent retrieval for weakly supervised open domain question answering,” in *Proc. 57th Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2019, pp. 6086–6096.

[22] T. Kwiatkowski *et al.*, “Natural Questions: A benchmark for question answering research,” *Trans. Assoc. Comput. Linguistics*, vol. 7, pp. 452–466, 2019.

[23] Z. Yang *et al.*, “HotpotQA: A dataset for diverse, explainable multi-hop question answering,” in *Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP)*, 2018, pp. 2369–2380.

[24] J. Welbl, N. F. Liu, and M. Gardner, “Crowdsourcing multiple choice science questions,” in *Proc. 3rd Workshop Noisy User-Generated Text (W-NUT)*, 2017, pp. 94–106.

[25] A. Mallen, A. Asai, V. Zhong, R. Das, D. Khashabi, and H. Hajishirzi, “When not to trust language models: Investigating effectiveness of parametric and non-parametric memories,” in *Proc. 61st Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2023, pp. 9802–9822.

[26] Y. Geifman and R. El-Yaniv, “Selective classification for deep neural networks,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017.

[27] L. S. Shapley, “A value for n-person games,” in *Contributions to the Theory of Games II*, ser. Annals of Mathematics Studies, H. W. Kuhn and A. W. Tucker, Eds. Princeton, NJ, USA: Princeton Univ. Press, 1953, no. 28, pp. 307–317.

[28] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall, 1993.
