# Hidden-State Cascade Stability Under Query Distribution Shift: Frontier Deformation, Threshold Transfer Regret, and Drift-Triggered Recalibration in Open-Weight Language Model Cascades

**Methodology**

[Name] · [Registration No.]

---

## Objective

A two-model cascade lets a small language model answer every query and escalates a query to a larger model only when a lightweight probe, reading the small model's hidden states, assigns it a score above a threshold. That threshold is a single scalar fitted on a sample of one query distribution, yet the probe's scores are a function of the queries, so when the deployment distribution moves the scores move with it and the same threshold can land on a different point of the accuracy–cost trade-off. Studies of uncertainty under dataset shift, including hidden-state probes, judge the uncertainty signal by its own ranking and calibration metrics [1], [2]; the closest decision-level precedent calibrates a single model's abstention threshold on one question-answering domain and tests it on others [3]; and LLM routers are reported at fixed operating points on fixed benchmarks [4], [5]. No study has yet measured how the full accuracy–cost frontier of a hidden-state cascade deforms as shift grows, which part of the deployed loss comes from the models, the probe's ranking or the threshold, or how many target labels are needed to recover it.

The project closes this gap with a controlled measurement study. Both models are run once on nearly 60,000 closed-book questions, and every quantity needed for routing (answers, correctness, hidden states, token log-probabilities) is stored. Shift is then constructed offline as a mixture of a source and a target distribution with a severity $\alpha$ that is set exactly, which converts a benchmark-to-benchmark comparison into a dose–response curve. On each mixture the complete frontier is computed, the deployed loss is split by an exact identity into capability, ranking and threshold-transport terms, and recalibration strategies are compared at fixed label budgets. The three research questions are:

- **RQ1 (frontier stability under shift).** How does the full accuracy–cost frontier of the cascade change as query shift increases, beyond AUROC or accuracy at a single operating point?
- **RQ2 (failure attribution).** Is the degradation driven by changes in small or large model capability, by loss of probe ranking quality, by score miscalibration, or by transport error in the source-calibrated threshold?
- **RQ3 (recovery efficiency).** When a frozen threshold becomes unreliable, how many target labels do scheduled or drift-triggered recalibration need to recover a useful routing region, compared with leaving the threshold frozen?

Across all three questions two probe design factors are varied as controlled conditions: the representation (layer depth and token pooling, including a pre-generation prompt state) and the training target (small-model correctness versus the benefit of escalation).

---

## A. Overall System Architecture

The system has an online part, the cascade that answers a query, and an offline part, the evaluation loop that stresses the cascade with shift and repairs it. Because generation is deterministic, the online part is executed once per question on GPU and its outputs are stored; every experiment afterwards is a CPU simulation over the stored arrays.

**Input → Processing → Output.**

| Stage | Input | Processing | Output |
|---|---|---|---|
| 1. Question pool | Five public QA datasets | Loading, de-duplication, filtering, deterministic split assignment | Unified question table with gold answer aliases |
| 2. Small-model generation | Question $x$ | Qwen2.5-1.5B-Instruct, 5-shot chat prompt, greedy decoding | Answer $f_s(x)$, token log-probabilities, token counts |
| 3. Feature extraction | Prompt + generated answer tokens | Teacher-forced forward pass with all hidden states returned | $h_{\ell,\omega}(x)$ for 7 layers × 3 poolings |
| 4. Probe | $h_{\ell,\omega}(x)$ | Standardisation, L2-regularised logistic regression | Escalation score $v(x)$ |
| 5. Escalation rule | $v(x)$, threshold $t$ | Escalate iff $v(x) > t$ | Accept or escalate |
| 6. Large-model fallback | Question $x$ (escalated only) | Qwen2.5-7B-Instruct, same prompt and decoding | Answer $f_L(x)$ |
| 7. Final answer | Decision and answers | Select $f_L(x)$ if escalated, else $f_s(x)$ | Final answer $\hat y(x)$ |
| 8. Offline grading | Both answers, gold aliases | Normalisation and alias matching (C.1) | Correctness labels $s(x)$, $l(x)$ |
| 9. Offline evaluation | Stored $(s, l, v, h)$ per question | Mixture shift, frontier, metrics, decomposition, recalibration, streaming | FDA, NRQ, TTR, SRE, recovery curves |

In the measurement study the large model is run on every question, not only on escalated ones, so that the outcome of escalation is known for any threshold. The cascade itself is then simulated exactly from the stored correctness labels.

```
ONLINE CASCADE (per query x)
-----------------------------------------------------------------------
 question x --> small model f_s (greedy) --> answer f_s(x)
                     |
                     |  teacher-forced pass over prompt + answer
                     v
               hidden states h_{l,w}(x)   (7 layers x 3 poolings)
                     |
                     v
               probe --> escalation score v(x)
                     |
                     v
               v(x) > t ? --- no  --> ACCEPT:   final answer = f_s(x)
                     |
                     +------- yes --> ESCALATE: large model f_L
                                                final answer = f_L(x)

OFFLINE EVALUATION LOOP (stored outputs, CPU only)
-----------------------------------------------------------------------
 stored (s, l, v, h) --> mixture shift P_alpha, alpha = 0, 0.1, ..., 1
   --> frontier A_alpha(r), utility U_lambda(t)
   --> metrics: FDA, NRQ, APGR, TTR, budget drift, SRE      (RQ1)
   --> exact decomposition of deployed loss                 (RQ2)
   --> recalibration arms R0-R5, drift detector --> new t   (RQ3)
```

All computation runs on the Kaggle free tier (2 × NVIDIA T4, 16 GB each). Models are loaded in `float16` because the T4 has no bf16 support; the 7B model is split across both GPUs with `device_map="auto"`. Generation is written in resumable shards of 2,000 questions, and outputs are saved once as versioned datasets and never regenerated.

---

## B. Dataset Description

### B.1 Sources and data type

The task is closed-book short-answer question answering: the model sees only the question, answers in a few words, and is graded automatically against gold answer aliases. All data are English natural-language questions (text) with short string answers.

| Dataset | Hugging Face ID (config) | Splits loaded | Question type | Gold field(s) | Role |
|---|---|---|---|---|---|
| TriviaQA [6] | `mandarjoshi/trivia_qa` (`rc.nocontext`) | train, validation | Trivia, written by enthusiasts | `answer.value` + `answer.aliases` | Family A source |
| NQ-Open [7] | `google-research-datasets/nq_open` (`nq_open`) | train, validation | Real search-engine queries | `answer` (list) | Family A near target |
| SciQ [8] | `allenai/sciq` | train, validation, test | Crowdsourced science exam questions, asked open-form (options withheld) | `correct_answer` | Family A domain target |
| HotpotQA [9] | `hotpotqa/hotpot_qa` (`distractor`) | validation, questions only | Multi-hop Wikipedia questions | `answer` | Family A far target |
| PopQA [10] | `akariasai/PopQA` | test | Templated entity questions over 16 relation types | `possible_answers` | Family B (source and targets) |

Family A varies the domain and phrasing of questions while keeping the answer format fixed. Family B varies difficulty alone: PopQA records the monthly Wikipedia page views of each question's subject entity (`s_pop`), and less popular entities are harder for parametric memory [10].

### B.2 Number of samples

| Family | Dataset | Split | Size | Use |
|---|---|---|---|---|
| A | TriviaQA train | probe-train | 16,000 | probe fitting |
| A | TriviaQA train (disjoint) | probe-validation | 4,000 | probe hyperparameters, layer/pooling selection |
| A | TriviaQA train (disjoint) | source calibration | 5,000 | choosing the source threshold $t_S$ |
| A | TriviaQA validation | source test | 5,000 | source side of every mixture |
| A | NQ-Open (train ∪ validation) | label pool + test | 1,000 + 4,000 | near target |
| A | SciQ (all splits) | label pool + test | 1,000 + 4,000 | domain target |
| A | HotpotQA validation (non yes/no) | label pool + test | 1,000 + 4,000 | far target |
| B | PopQA top 40% by popularity | probe-train / probe-validation / calibration / test | 3,000 / 500 / 1,000 / ≈1,207 | source |
| B | PopQA remaining 60%, three equal popularity bands T1 > T2 > T3 | label pool + test, per band | 500 + ≈2,353 | targets |

All sizes are counts of unique questions after preprocessing; PopQA counts are approximate because they are fractions of 14,267 questions less any duplicates removed. In total about 59,000 questions pass through both models. A fixed pilot subset of 500 questions per dataset is drawn from these rows.

### B.3 Features

**Raw fields used.** For every question: an identifier, the question text, the list of gold answer aliases, and the original split. For PopQA additionally the subject popularity `s_pop` (used to form bands) and the relation `prop` (used for the relation-stratified control). No passages, supporting facts or answer options are given to either model.

**Derived features (stored per question).**

| Feature | Symbol | Shape / type | Source |
|---|---|---|---|
| Small-model hidden states | $h_{\ell,\omega}(x)$ | 7 layers × 3 poolings × 1,536, fp16 (≈64.5 KB per question) | Teacher-forced pass of Qwen2.5-1.5B (28 layers, width 1,536) |
| Layers | $\ell$ | $\{4, 8, 12, 16, 20, 24, 28\}$ | Index into the returned hidden-state tuple (0 = embeddings) |
| Poolings | $\omega$ | last prompt token; last answer token; mean over answer tokens | Same forward pass |
| Answer log-probabilities | $\bar{\ell}_s$, $\ell^{\min}_s$ | mean and minimum token log-probability, float | Small model |
| Token counts | $n_{\text{prompt}}$, $n_s$, $n_L$ | integers | Both models |
| Small-model correctness | $s(x)$ | $\{0,1\}$ | Grader |
| Large-model correctness | $l(x)$ | $\{0,1\}$ | Grader |
| Joint outcome | $z(x) = (s,l)$ | one of $(1,1), (1,0), (0,1), (0,0)$ | Derived |

The joint outcome is the training target of the benefit probe: $(0,1)$ means escalation fixes an error and $(1,0)$ means escalation introduces one. For the optional replication pair the small model is Llama-3.2-1B-Instruct (16 layers, width 2,048), with layers $\{2, 4, \dots, 16\}$.

### B.4 Preprocessing

1. **Load** each dataset from the Hugging Face hub and map it to one schema (identifier, dataset, original split, question, answer aliases, popularity, relation). Alias lists are de-duplicated and rows without any gold answer are dropped.
2. **Exclude closed-book yes/no questions** from HotpotQA (gold answer "yes" or "no"). Without the supporting passages such questions are close to a coin flip and would inject label noise unrelated to knowledge. Likewise, SciQ questions that only make sense with their multiple-choice options visible (containing "of the following", "of these", "following is/are" or "above") are removed, since they are unanswerable when asked open-form.
3. **Normalise question text** with the grader's normaliser (Unicode accent folding, lower-casing, punctuation and article removal, whitespace collapsing).
4. **De-duplicate** questions within each dataset by normalised text, keeping the first occurrence in identifier order.
5. **Remove exemplar collisions.** The prompt uses five hand-written generic question–answer pairs that are not drawn from any dataset (Section C.1). Any dataset question whose normalised text equals an exemplar question is removed, so no evaluation question appears in its own prompt.
6. **Form PopQA bands.** Sort PopQA by `s_pop` (descending, ties by identifier). The top 40% is the source; the remaining 60% is cut into three equal-size bands T1 > T2 > T3.
7. **Assign splits deterministically.** Each pool is shuffled once with a generator seeded by a fixed master seed (20261005) and the pool name, and consecutive blocks are assigned to the splits of Section B.2. Unassigned questions are discarded before generation.
8. **Generate and extract features** for every assigned question with both models (Section C.1–C.2).
9. **Grade offline** after generation (Section C.1), so that the grader can be audited and revised without re-running either model.
10. **Standardise features** per layer and pooling with the mean and standard deviation of the probe-training split only.

---

## C. Proposed Model / Algorithm

### C.1 Small and large models, prompt and grader

The main pair is **Qwen2.5-1.5B-Instruct** ($f_s$) and **Qwen2.5-7B-Instruct** ($f_L$) [11]. A same-family pair shares a tokenizer and pre-training corpus, so differences in correctness reflect scale rather than vocabulary; both fit on two T4 GPUs and neither is gated. **Llama-3.2-1B-Instruct → Llama-3.1-8B-Instruct** [12] is an optional replication of the headline results. If the pilot shows too little headroom (gate G2, Section D.5), Qwen2.5-0.5B-Instruct replaces the small model.

**Prompt.** Each model's own chat template is used, with the system message *"Answer the question with a short answer only — a few words, no explanation."*, followed by five hand-written few-shot exemplars as alternating user and assistant turns, then the test question as the final user turn. The exemplars are: Which planet is known as the Red Planet? (Mars); Who wrote the novel Pride and Prejudice? (Jane Austen); In which year did the Berlin Wall fall? (1989); What is the chemical symbol for gold? (Au); Which river flows through Cairo? (The Nile). They are identical for every dataset, so the prompt favours no distribution.

**Decoding.** Greedy decoding, `max_new_tokens = 32`, `repetition_penalty = 1.0` set explicitly to override any model default, stopping at end-of-sequence; the answer is truncated at the first newline. Greedy decoding makes each answer a deterministic function of the question, which is what allows generation to be run once.

**Grader.** The prediction is reduced to its first line, a leading answer prefix such as "Answer:" and wrapping quotes are removed, and prediction and aliases are normalised as in Section B.4 step 3. The answer is correct if it exactly matches an alias, or if an alias occurs in it as a whole-word span and the prediction is at most five words longer than that alias. The second rule accepts answers such as "the river Nile" for "Nile" while limiting credit for long lists of guesses. Grading produces $s(x)$ and $l(x)$ and flags answers on which the two rules disagree for manual audit.

### C.2 Hidden-state feature extractor

After generation, one teacher-forced forward pass of $f_s$ is run over the prompt followed by the generated answer tokens (up to the first newline), with all hidden states returned. Three poolings are taken at each of the seven layers:

- **last prompt token**: the state at the final prompt token (the end of the assistant header), before any answer token. It is a pre-generation signal that a router could compute before the small model answers;
- **last answer token**: the state at the final answer token;
- **answer mean**: the mean of the states over all answer tokens.

The same pass yields the log-probability of each answer token, from which the mean and minimum are stored.

*Why hidden states.* Internal activations encode whether a model's own answer is likely to be correct, often more reliably than its output probabilities [13], [14], [15], and they are free once the small model has answered. Because probe robustness under shift depends on layer and pooling [1], both are varied rather than fixed.

### C.3 Probes

Let $\mathbf{z} \in \mathbb{R}^{d}$ be the standardised feature for one $(\ell,\omega)$, with $d = 1{,}536$.

**Correctness probe.** A binary L2-regularised logistic regression estimates $P\left(s=1 \;\middle|\; \mathbf{z}\right)$:
$$\hat g(\mathbf{z}) = \sigma(\mathbf{w}^\top \mathbf{z} + b), \qquad \min_{\mathbf{w},b}\ \sum_{i} \text{CE}\big(s_i, \hat g(\mathbf{z}_i)\big) + \frac{1}{2C}\lVert \mathbf{w}\rVert_2^2,$$
and the escalation score is $v(x) = 1 - \hat g(\mathbf{z})$, the estimated probability that the small model is wrong.

**Benefit probe.** A four-class multinomial logistic regression over the joint outcome $c \in \{(1,1),(1,0),(0,1),(0,0)\}$, with the same penalty, gives $\hat p_c(\mathbf{z}) = \exp(\mathbf{w}_c^\top \mathbf{z} + b_c) / \sum_{c'} \exp(\mathbf{w}_{c'}^\top \mathbf{z} + b_{c'})$. The escalation score is
$$v(x) = \hat p_{01}(\mathbf{z}) - \hat p_{10}(\mathbf{z}) \approx \mathbb{E}\left[\, l - s \;\middle|\; \mathbf{z} \,\right],$$
the expected change in correctness if the query is escalated.

*Why a benefit target.* A low correctness score says the small model is likely wrong, not that the large model is likely right; when both fail, escalation costs money and gains nothing. Cascade deferral theory shows that the optimal rule depends on the paired outcome of both models [16], [17]. The benefit probe needs no extra GPU time because both models answer every question in this study. It also has a property that matters under shift: escalating $x$ changes utility (C.4) by $l(x) - s(x) - \lambda$, so the Bayes-optimal rule is
$$\text{escalate } x \iff \mathbb{E}\left[\, l - s \;\middle|\; \mathbf{z} \,\right] > \lambda,$$
a threshold fixed by the cost alone. If the benefit probe stays calibrated on the target distribution, the threshold $\lambda$ remains correct there without re-tuning.

*Why logistic regression.* It is cheap enough for the full grid of 7 layers × 3 poolings × 2 targets × 5 seeds, convex and therefore reproducible, outputs probabilities directly, and is the standard probe in prior work [1], [14]. A one-hidden-layer MLP is a secondary probe (extended scope).

*Baselines without hidden states.* The mean and minimum token log-probability of the small model's answer, used as escalation scores ($v = -\bar\ell_s$ or $v = -\ell^{\min}_s$). They are the output-confidence signals that hidden-state probes claim to improve on. Semantic entropy from five samples per query [18] is a stretch baseline.

### C.4 Cascade policy, cost and utility

For a query $x \sim P$ the cascade with threshold $t$ escalates iff $v(x) > t$, and its correctness is
$$a_t(x) = \begin{cases} l(x) & v(x) > t \\ s(x) & \text{otherwise.} \end{cases}$$
Accuracy and escalation rate are $A(t;P) = \mathbb{E}_P[a_t(x)]$ and $r(t;P) = P(v(x) > t)$. Let $a_s, a_L$ be the stand-alone accuracies on $P$, and $p_{01} = P(s{=}0,l{=}1)$, $p_{10} = P(s{=}1,l{=}0)$.

The cost axis is the escalation rate. A cascade always runs the small model, so with per-query costs $c_s, c_L$ the normalised cost $c_s/c_L + r$ is affine in $r$; FLOP-normalised curves (token counts × parameter counts) are reported as a secondary view.

**Utility mode (primary).** The threshold maximises
$$U_\lambda(t;P) = A(t;P) - \lambda\, r(t;P),$$
where $\lambda$ is the price of one escalation in accuracy units: escalation pays only if it fixes an error with probability above $\lambda$. Headline $\lambda = 0.2$; sweep $\lambda \in \{0.05, 0.1, 0.2, 0.3, 0.5\}$, both fixed in advance.

**Budget mode (secondary).** Escalate a fixed fraction $B \in \{0.2, 0.4\}$ of traffic.

*Why a utility formulation.* Accuracy alone is maximised by always escalating. A linear utility gives every distribution a well-defined optimal threshold, measures threshold regret in the same units, and has closed-form trivial and oracle references (C.6).

### C.5 Threshold calibration

The source threshold is fitted once on the source calibration split. In utility mode,
$$t_S = \arg\max_t U_\lambda(t; \mathcal{D}_{\text{cal}}),$$
searched over all achievable cuts (midpoints between consecutive distinct scores, plus $\pm\infty$ for the never- and always-escalate policies), with ties resolved towards the lower escalation rate. In budget mode $t_S^B$ is the $(1-B)$-quantile of $v$ on $\mathcal{D}_{\text{cal}}$. Using a split disjoint from probe training prevents the threshold from inheriting the probe's in-sample overconfidence.

### C.6 Frontier and reference curves

The **frontier** $A_P(r)$ is the accuracy obtained by escalating the top-$r$ fraction of queries ranked by $v$, evaluated on a 101-point grid $r \in \{0, 0.01, \dots, 1\}$ and integrated with the trapezoid rule. Every threshold lands on a point of this curve, so the frontier, a two-model generalisation of the risk–coverage curve of selective classification [19], depends only on model capability and the probe's ranking, while the threshold decides only which point is used. This separates RQ1 (the curve) from threshold transport (the point). The reference curves on the same distribution are:
$$A^{\text{rand}}(r) = a_s + r\,(a_L - a_s), \qquad A^{\text{orc}}(r) = a_s + \min(r, p_{01}) - \max\big(0,\, r - (1 - p_{10})\big),$$
$$U^{\text{triv}}_\lambda = \max(a_s,\; a_L - \lambda), \qquad U^{\text{orc}}_\lambda = a_s + (1-\lambda)\,p_{01}.$$
The oracle escalates the queries that escalation fixes first and those it breaks last. Because utility is linear in $r$, no random mixture of the trivial policies beats the better endpoint, so beating $U^{\text{triv}}$ means beating random routing at matched cost. Random routing is the floor a router must clear, the oracle the ceiling, and the trivial policies are a practitioner's fallback.

### C.7 Shift construction and measured severity

For a source $P_S$ and target $P_T$ the test distribution at severity $\alpha$ is the mixture
$$P_\alpha = (1-\alpha)\,P_S + \alpha\,P_T, \qquad \alpha \in \{0, 0.1, \dots, 1\}.$$
Each mixture is a fixed set of 3,000 queries in Family A and 1,200 in Family B, drawn without replacement from the source-test and target-test pools: for each seed one permutation of each pool is drawn and severity $\alpha$ takes the first $(1-\alpha)n$ source and first $\alpha n$ target queries, so neighbouring severities share queries and their differences have lower variance. Family A has three sweeps (NQ-Open, SciQ, HotpotQA); Family B has one sweep per band (T1, T2, T3) and is also reported on the unmixed bands as natural severity steps. A relation-stratified variant of Family B resamples each band to the source relation mix, controlling the correlation between popularity and relation type (extended scope).

*Why mixtures.* Two fixed benchmarks give one point with an unknown amount of shift; a mixture gives a controlled, monotone severity, and $\alpha = 0$ reproduces the in-distribution setting exactly.

**Measured severity.** Because $\alpha = 1$ means different amounts of shift for different targets, a common axis is needed. A logistic domain classifier is trained on PCA-reduced hidden states (50 components, headline layer and pooling) to separate source-test queries from $P_\alpha$, and its held-out AUROC under 5-fold cross-validation, $S(\alpha) \in [0.5, 1]$, is used as the severity on cross-family plots.

### C.8 Failure decomposition (RQ2)

Fix $\lambda$ and write $U(\cdot)$ for $U_\lambda(\cdot)$. Define the best achievable utility with a re-tuned threshold $U^{\text{*}}(\alpha) = \max_t U(t;P_\alpha)$, the **threshold transfer regret** $\text{TTR}(\alpha) = U^{\text{*}}(\alpha) - U(t_S;P_\alpha)$, the headroom $H(\alpha) = U^{\text{orc}}(\alpha) - U^{\text{triv}}(\alpha)$, and the routing efficiency
$$\eta(\alpha) = \frac{U^{\text{*}}(\alpha) - U^{\text{triv}}(\alpha)}{H(\alpha)}.$$
$\eta$ lies in $[0,1]$ in population because $t = \pm\infty$ recovers both trivial policies; with the cross-fitted $U^{\text{*}}$ of Section D.2 it can fall slightly below zero from estimation noise and is reported as computed. The deployed loss $L(\alpha) = U(t_S;P_0) - U(t_S;P_\alpha)$ then decomposes exactly as
$$L(\alpha) = \Delta_{\text{marg}}(\alpha) + \Delta_{\text{comp}}(\alpha) + \Delta_{\text{rank}}(\alpha) + \Delta_{\text{trans}}(\alpha),$$
with
$$\Delta_{\text{marg}} = U^{\text{triv}}(0) - U^{\text{triv}}(\alpha), \qquad \Delta_{\text{comp}} = \big(H(0)-H(\alpha)\big)\,\eta(0),$$
$$\Delta_{\text{rank}} = H(\alpha)\,\big(\eta(0)-\eta(\alpha)\big), \qquad \Delta_{\text{trans}} = \text{TTR}(\alpha) - \text{TTR}(0),$$
the marginal-capability, complementarity, probe-ranking and threshold-transport terms respectively.
The identity follows from $U(t_S;P_\alpha) = U^{\text{triv}}(\alpha) + \eta(\alpha)H(\alpha) - \text{TTR}(\alpha)$ at both severities. *Marginal capability* is the change in what the better single model achieves, which no router can repair. *Complementarity* is the change in the room any router has, because the two models come to fail on more or fewer of the same questions. *Ranking* is the loss from the probe ordering escalation candidates worse. *Transport* is the loss from the source threshold landing on the wrong point of an otherwise unchanged frontier; it is the only term that threshold recalibration can recover, while refitting the probe can also recover ranking, so RQ2 bounds what RQ3 can achieve.

The split between complementarity and ranking depends on the order in which $H$ and $\eta$ are changed. The headline uses the Shapley average [20] of the two orders:
$$\Delta^{\text{Sh}}_{\text{comp}} = \tfrac12\,(H_0 - H_\alpha)(\eta_0 + \eta_\alpha), \qquad \Delta^{\text{Sh}}_{\text{rank}} = \tfrac12\,(H_0 + H_\alpha)(\eta_0 - \eta_\alpha),$$
which sum to $\eta_0 H_0 - \eta_\alpha H_\alpha$ exactly; both orders are reported in the appendix. Miscalibration is not a separate accounting term: for a fixed ranking, the whole loss of a threshold rule is already contained in TTR. It is treated as the mechanism behind TTR, and the probe's calibration error and the score shift are tested as predictors of TTR.

### C.9 Recalibration arms (RQ3)

A **label** is one target query on which both models have been run and graded; it therefore costs one large-model call. For each severity, an adaptation sample of 1,000 queries (Family A) or 500 queries (Family B) is drawn with the mixture proportions $(1-\alpha, \alpha)$ from the source calibration split and the target label pool, so it is a sample of $P_\alpha$ that is disjoint from the evaluation mixture. Arms R1 and R2 see it unlabelled; arms R3–R5 receive $k$ labels from it.

| Arm | Labels | Rule |
|---|---|---|
| R0 Frozen | 0 | keep $t_S$ |
| R1 Quantile-preserve | 0 | $t$ = the $(1-r_S)$-quantile of $v$ on the unlabelled adaptation sample, where $r_S = r(t_S;\mathcal{D}_{\text{cal}})$ |
| R2 Importance-weighted | 0 | re-tune $t$ on the source calibration set weighted by $w(x) = \hat p(x)/(1-\hat p(x))$ |
| R3 Threshold re-tune | $k$ | $t = \arg\max_t U$ on the $k$ labels (pure-target) or on the $k$ labels pooled with $\mathcal{D}_{\text{cal}}$ |
| R4 Benefit recalibration | $k$ | isotonic map $m: v \mapsto \mathbb{E}\left[\, l-s \;\middle|\; v \,\right]$; escalate iff $m(v) > \lambda$ |
| R5 Probe refit | $k$ | retrain the probe on probe-train plus the $k$ labels, then re-tune $t$ as in R3 (pooled) |
| R6 Conformal risk control | $k$ | stretch goal [21] |

In R2, $\hat p(x)$ is the output of a logistic domain classifier on PCA-reduced features separating the source calibration set from the unlabelled adaptation sample, and weights are clipped at their 99th percentile; this is the covariate-shift weighting of Tibshirani et al. [22]. In R4 and R5 the $k$ target labels are up-weighted so that they carry the same total weight as the source data they are pooled with. Label budgets are $k \in \{10, 25, 50, 100, 250, 500, 1000\}$ (capped at the adaptation-sample size, so at most 500 in Family B), with 20 random label draws per $k$.

*Why these arms.* They are ordered by the information they use: nothing (R0), unlabelled traffic (R1, R2), and labels used to move the threshold (R3), recalibrate the scores (R4, few-label isotonic recalibration [23]) or retrain the probe (R5). This isolates which component needs repair.

### C.10 Streaming drift detection

Streams of 20,000 queries are sampled with replacement from the source-test and target-test pools under three drift schedules: *abrupt* ($\alpha$ jumps from 0 to $\alpha_1$ at step 5,000), *gradual* ($\alpha$ rises linearly from 0 to 1 between steps 5,000 and 15,000) and *recurring* (blocks alternating between source and target, extended scope). A no-drift stream measures false alarms. Two policies are compared:

- **Scheduled:** recalibrate with R3 or R4 every $M$ queries, using $k$ labels.
- **Drift-triggered:** two detectors run on the score stream $v_1, v_2, \dots$ [24]. A two-sample Kolmogorov–Smirnov test compares the most recent window of 500 scores with the source reference distribution $F_S$ (the source calibration scores),
$$D = \text{sup}_u \left|\hat F_{\text{win}}(u) - F_S(u)\right|,$$
and a two-sided CUSUM [25] tracks the mean of the standardised score $u_i = (v_i - \mu_S)/\sigma_S$:
$$G^{\text{+}}_i = \max(0,\, G^{\text{+}}_{i-1} + u_i - \kappa), \qquad G^{\text{−}}_i = \max(0,\, G^{\text{−}}_{i-1} - u_i - \kappa),$$
raising an alarm when $\max(G^{\text{+}}_i, G^{\text{−}}_i) > h$. On an alarm from either detector, the next $k$ queries are labelled, the threshold is recalibrated with R3 or R4, and the reference is reset to the most recent window.

The KS level, $\kappa$ and $h$ are set before any target stream is generated, on a source-only stream built from source calibration scores, so that the nominal false-alarm rate is at most one per 10,000 queries. The values of $\alpha_1$, $M$ and $k$ are fixed in the configuration before the streams are run, and a small grid of $(M, k)$ is evaluated to trace the regret–labels trade-off.

*Why KS and CUSUM.* Both are label-free and monitor the quantity the threshold depends on, the score distribution. KS detects any change in its shape; CUSUM reacts quickly to persistent mean shifts. Two-sample tests on model outputs were among the most reliable detectors in the comparison of Rabanser et al. [24].

---

## D. Training & Testing Strategy

### D.1 Data split

| Split | Family A | Family B | Used for | Never used for |
|---|---|---|---|---|
| Probe-train | 16,000 TriviaQA train | 3,000 PopQA source | fitting probe weights, feature standardisation | thresholds, evaluation |
| Probe-validation | 4,000 TriviaQA train | 500 PopQA source | L2 strength, layer/pooling selection | thresholds, evaluation |
| Source calibration | 5,000 TriviaQA train | 1,000 PopQA source | $t_S$, R2 weights, R1 reference rate, detector reference | probe fitting |
| Source test | 5,000 TriviaQA validation | ≈1,207 PopQA source | source side of mixtures | any fitting |
| Target label pool | 1,000 per target | 500 per band | adaptation samples for RQ3 | evaluation |
| Target test | 4,000 per target | ≈2,353 per band | target side of mixtures | any fitting |

The probe never sees a calibration or test question, and the threshold is never fitted on a question used to train the probe. No target question is used for any choice made before RQ3.

### D.2 Validation approach

**Probe validation.** Each probe is trained on probe-train and evaluated on the disjoint probe-validation split, which is used for all model selection (D.3).

**Seeds.** Five seeds (0–4) vary the mixture draws, the label draws and the probe fitting (subsample order and MLP initialisation). The question-to-split assignment is fixed by the master seed so that generation runs once. Every reported quantity is a mean over the five seeds with its spread.

**Cross-fitted optimum.** $U^{\text{*}}(\alpha)$ is the utility of the best threshold on the evaluation mixture itself, which is optimistic if tuned and evaluated on the same queries. It is therefore computed by 2-fold cross-fitting: the mixture is split at random into halves, the threshold tuned on one half is evaluated on the other and vice versa, the two results are combined, and this is averaged over five random half-splits. TTR is then an honest regret rather than an artefact of overfitting.

**Bootstrap.** Every metric is given a 95% percentile confidence interval from 1,000 bootstrap resamples of the test queries in the mixture [26], with $t_S$ held fixed. Within-query comparisons (for example benefit versus correctness probe on the same mixture) use the paired bootstrap. The Safe Routing Envelope uses the lower bound.

**Grader validation.** In the pilot, 50 random answers per dataset are hand-labelled. In the final run, a random 100 per dataset plus every answer on which exact match and the containment rule disagree are hand-labelled, and grader accuracy is reported. The headline results are re-run with exact-match-only grading as a sensitivity check.

### D.3 Parameter tuning

All tuning uses source data only.

1. **L2 strength.** The inverse regularisation $C$ is chosen from $\{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$ by log-loss on probe-validation, separately for each layer, pooling and target. Log-loss is used rather than AUROC because the benefit rule relies on calibrated probabilities.
2. **Layer and pooling.** All 7 × 3 configurations are trained and reported. The headline configuration for each target is the one with the highest probe-validation AUROC for its own positive class (small-model error for the correctness probe; the event $(s,l) = (0,1)$ for the benefit probe). This rule is fixed in advance and target data are never used for selection.
3. **Threshold.** $t_S$ is tuned on the source calibration split for each $\lambda$ and $B$ (Section C.5).
4. **Operating grid.** $\lambda \in \{0.05, 0.1, 0.2, 0.3, 0.5\}$ with headline 0.2, $B \in \{0.2, 0.4\}$, $\alpha \in \{0, 0.1, \dots, 1\}$ and $k \in \{10, \dots, 1000\}$ are fixed before any result is seen.
5. **Recalibration arms** have no free parameters beyond those stated in C.9, and R5 reuses the selected $C$ and configuration without re-selection.

### D.4 Procedure

The study runs in phases: foundations (data, grader, metrics tested on synthetic data with the exact output schema), a pilot of 500 questions per dataset, full generation (about 7 GPU-hours for the main pair), probe training, RQ1/RQ2 sweeps, and RQ3. Work is tiered: the core consists of the Qwen pair, both shift families, the probe factors, RQ1, RQ2, arms R0–R5 and the abrupt and gradual streams; the Llama replication, the MLP probe, the recurring stream and the relation-stratified PopQA variant are extended scope; semantic entropy, conformal risk control and a further-away target are stretch goals.

### D.5 Pilot gates

| Gate | Criterion | Fallback |
|---|---|---|
| G1 grader | ≥ 95% agreement with the pilot's manual labels | refine normalisation and alias handling; drop SciQ if below 90% |
| G2 headroom | on source, $p_{01} \ge 0.10$ and $a_L - a_s \ge 0.10$ | use Qwen2.5-0.5B-Instruct as the small model |
| G3 probe | best-layer in-distribution AUROC ≥ 0.75 | more training data, MLP probe, or PCA with a stronger penalty |
| G4 shift | at $\alpha = 1$, at least one target per family with TTR separated from 0 by its confidence interval | substitute a further-away target (e.g. a short-answer GSM8K subset) |

### D.6 Pre-registered hypotheses

- **H1.** Under difficulty shift the deformation is dominated by the capability terms; under domain shift by the ranking and transport terms.
- **H2.** The drop in probe AUROC under-predicts deployed loss; TTR grows with $\alpha$ even where the AUROC change is not significant.
- **H3.** Middle-layer, answer-mean probes have a smaller ranking term than last-layer, last-token probes, and post-generation states transport better than the pre-generation prompt state.
- **H4.** At comparable in-distribution AUROC, the benefit probe has lower TTR than the correctness probe.
- **H5.** The label-free arms recover a substantial part of TTR at $k = 0$; threshold re-tuning reaches $k_{90}$ at $k \le 100$, while probe refitting needs an order of magnitude more labels.
- **H6.** Drift-triggered recalibration matches the regret of scheduled recalibration with fewer labels.

---

## E. Evaluation Metrics

Metrics are reported at three levels: the probe as a classifier, the cascade as a system, and the recalibration policy. All are computed on each mixture $P_\alpha$ with bootstrap intervals.

### E.1 Probe-level classification metrics

**AUROC.** For a set $Q_1$ of positive and $Q_0$ of negative queries,
$$\text{AUROC} = \Pr\big(v(x) > v(x')\big) + \tfrac12 \Pr\big(v(x) = v(x')\big), \qquad x \in Q_1,\ x' \in Q_0.$$
For the correctness probe the positive class is small-model error ($s = 0$); for the benefit probe it is "escalation helps" ($s = 0, l = 1$). Both probes are also scored on the "escalation helps" class for a like-for-like comparison. AUROC is threshold-free and insensitive to class balance, which makes it the right measure of ranking quality, but it is invariant to any monotone transformation of the scores. A uniform shift of all scores leaves AUROC unchanged while moving every query across a fixed threshold, so AUROC alone cannot detect threshold transport (hypothesis H2).

**Precision, recall and F1 of the escalation decision.** At the deployed threshold, with "escalation helps" as the positive class and $n(\cdot)$ the number of queries satisfying its argument, $\text{TP} = n(v > t,\ s = 0,\ l = 1)$:
$$\text{Precision} = \frac{\text{TP}}{n(v > t)}, \qquad \text{Recall} = \frac{\text{TP}}{n(s = 0,\ l = 1)}, \qquad F_1 = \frac{2\,\text{Precision}\cdot\text{Recall}}{\text{Precision} + \text{Recall}}.$$
Precision is the fraction of paid escalations that fix an error and recall the fraction of fixable errors that are caught. The harmful-escalation rate $n(v > t,\ s = 1,\ l = 0) / n(v > t)$ is reported alongside. These are threshold-dependent and therefore show what the shifted threshold actually does, unlike AUROC; since the positive class is a minority (around $p_{01}$), plain decision accuracy would be dominated by the negatives and is not used for the probe.

**Brier score.** For the correctness probe $\text{BS} = \frac1n \sum_i (\hat g_i - s_i)^2$; for the benefit probe the multiclass form $\frac1n \sum_i \sum_c (\hat p_{c,i} - \mathbb{1}[z_i = c])^2$ [27]. It is a proper scoring rule that rewards ranking and calibration jointly.

**Expected calibration error.** With $M = 15$ equal-width bins $B_m$ of the predicted probability [23],
$$\text{ECE} = \sum_{m=1}^{M} \frac{\left|B_m\right|}{n}\,\left|\,\overline{y}(B_m) - \overline{p}(B_m)\,\right|,$$
where $\overline{y}$ is the observed frequency and $\overline{p}$ the mean prediction in the bin. For the benefit probe the same formula is applied to $v$ against the realised $l - s$ on $[-1, 1]$, which measures exactly the calibration that the rule "escalate iff $v > \lambda$" depends on. Calibration is the mechanism of threshold transport, so ECE is tracked against $\alpha$ and tested as a predictor of TTR.

### E.2 System-level metrics

**Cascade accuracy, escalation rate and utility.** $A(t;P_\alpha)$, $r(t;P_\alpha)$, normalised cost $c_s/c_L + r$ and $U_\lambda(t;P_\alpha)$ at the deployed threshold, together with $a_s$, $a_L$, $p_{01}$ and $p_{10}$. Accuracy alone is insufficient because it can always be raised by escalating more; it is meaningful only next to cost, and at a single operating point it confounds ranking with threshold placement.

**Frontier Deformation Area (RQ1).** Signed, in accuracy units, positive meaning degradation:
$$\text{FDA}(\alpha) = \int_0^1 \big[A_0(r) - A_\alpha(r)\big]\,dr,$$
also reported on $r \in [0, 0.5]$, the practically relevant budget range. It summarises the whole curve rather than one point.

**Normalised Routing Quality.** 0 for random routing, 1 for the oracle, on the same distribution:
$$\text{NRQ}(\alpha) = \frac{\int_0^1 \big(A_\alpha(r) - A^{\text{rand}}_\alpha(r)\big)\,dr}{\int_0^1 \big(A^{\text{orc}}_\alpha(r) - A^{\text{rand}}_\alpha(r)\big)\,dr}, \qquad \Delta\text{NRQ}(\alpha) = \text{NRQ}(0) - \text{NRQ}(\alpha).$$
Because both references move with $\alpha$, $\Delta\text{NRQ}$ isolates the part of FDA due to ranking.

**Average Performance Gap Recovered.** As defined for RouteLLM [4],
$$\text{APGR}(\alpha) = \int_0^1 \frac{A_\alpha(r) - a_s}{a_L - a_s}\,dr,$$
reported for comparability and marked undefined when $\left|a_L - a_s\right| < 0.03$. It is not used as a primary metric: random routing scores exactly 0.5, and its denominator shrinks exactly when shift narrows the gap between the models.

**Threshold Transfer Regret.** $\text{TTR}_\lambda(\alpha) = U^{\text{*}}_\lambda(\alpha) - U_\lambda(t_S;P_\alpha) \ge 0$ with cross-fitted $U^{\text{*}}$, and the excess $\text{TTR}(\alpha) - \text{TTR}(0)$. It is the utility lost purely by carrying the source threshold to the shifted distribution, measured in the units of the objective.

**Budget drift.** $\Delta r_B(\alpha) = r(t_S^B;P_\alpha) - B$, the amount by which a budget-calibrated cascade overspends or underspends.

**Score shift.** The KS statistic between the source and $P_\alpha$ distributions of $v$; with ECE it is tested as a predictor of TTR.

**Decomposition terms.** The four terms of Section C.8 (Shapley split headline), shown as stacked bars against $\alpha$ for each family.

**Safe Routing Envelope.**
$$\text{SRE} = \big\{(\alpha,\lambda) : \text{LCB}_{95}\big[\,U_\lambda(t;P_\alpha) - U^{\text{triv}}_\lambda(\alpha)\,\big] > 0\big\},$$
computed for the frozen threshold and for every recalibration arm, shown as an $\alpha \times \lambda$ heatmap and summarised by $\alpha_{\max}(\lambda)$, the largest severity at which the cascade still beats both trivial policies with 95% confidence. It answers the practical question of where the cascade can be trusted at all.

### E.3 Recovery and streaming metrics

**Recovery fraction.**
$$\rho = \frac{U_{\text{arm}} - U_{\text{R0}}}{U^{\text{*}}(\alpha) - U_{\text{R0}}},$$
averaged over the 20 label draws. A value of 1 means the arm recovers all of the transport loss; R5 can exceed 1 because a refit can also recover ranking loss.

**Labels-to-recovery.** $k_{90}(\alpha) = \min\{k : \overline{\rho}(k) \ge 0.9\}$, the label budget at which an arm reaches 90% recovery. Since each label is one large-model call, $k_{90}$ is directly a cost.

**Cumulative regret.** Over a stream with severity $\alpha_i$ at step $i$ and threshold $t_i$ in force,
$$\text{Reg}(T) = \sum_{i=1}^{T} \Big[\,U^{\text{*}}_\lambda(\alpha_i) - U_\lambda(t_i;P_{\alpha_i})\,\Big],$$
where utilities are evaluated on the corresponding mixture so that regret measures the policy rather than sampling noise.

**Labels used, detection delay and false alarms.** Total labels consumed over the stream; the number of queries between drift onset and the first alarm; and alarms per 10,000 queries on the no-drift stream. Policies are compared on the Pareto curve of regret against labels used, which is the trade-off a deployment actually faces.

---

## References

[1] J. Stacey, H. Orgad, K. Inui, B. Heinzerling, and N. S. Moosavi, "Hidden failures in robustness: Why supervised uncertainty quantification needs better evaluation," arXiv:2604.11662, 2026.

[2] Y. Ovadia et al., "Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift," in *Proc. NeurIPS*, 2019.

[3] A. Kamath, R. Jia, and P. Liang, "Selective question answering under domain shift," in *Proc. ACL*, 2020.

[4] I. Ong, A. Almahairi, V. Wu, W.-L. Chiang, T. Wu, J. E. Gonzalez, M. W. Kadous, and I. Stoica, "RouteLLM: Learning to route LLMs with preference data," arXiv:2406.18665, 2024.

[5] L. Chen, M. Zaharia, and J. Zou, "FrugalGPT: How to use large language models while reducing cost and improving performance," *Trans. Mach. Learn. Res.*, 2024.

[6] M. Joshi, E. Choi, D. S. Weld, and L. Zettlemoyer, "TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension," in *Proc. ACL*, 2017.

[7] K. Lee, M.-W. Chang, and K. Toutanova, "Latent retrieval for weakly supervised open domain question answering," in *Proc. ACL*, 2019 (NQ-Open; built on T. Kwiatkowski et al., "Natural Questions," *TACL*, 2019).

[8] J. Welbl, N. F. Liu, and M. Gardner, "Crowdsourcing multiple choice science questions," in *Proc. Workshop on Noisy User-generated Text (W-NUT)*, 2017.

[9] Z. Yang et al., "HotpotQA: A dataset for diverse, explainable multi-hop question answering," in *Proc. EMNLP*, 2018.

[10] A. Mallen, A. Asai, V. Zhong, R. Das, D. Khashabi, and H. Hajishirzi, "When not to trust language models: Investigating effectiveness of parametric and non-parametric memories," in *Proc. ACL*, 2023.

[11] Qwen Team, "Qwen2.5 technical report," arXiv:2412.15115, 2024.

[12] A. Grattafiori et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024.

[13] S. Kadavath et al., "Language models (mostly) know what they know," arXiv:2207.05221, 2022.

[14] A. Azaria and T. Mitchell, "The internal state of an LLM knows when it is lying," in *Findings of EMNLP*, 2023.

[15] H. Orgad, M. Toker, Z. Gekhman, R. Reichart, I. Szpektor, H. Kotek, and Y. Belinkov, "LLMs know more than they show: On the intrinsic representation of LLM hallucinations," in *Proc. ICLR*, 2025.

[16] W. Jitkrittum, N. Gupta, A. K. Menon, H. Narasimhan, A. S. Rawat, and S. Kumar, "When does confidence-based cascade deferral suffice?" in *Proc. NeurIPS*, 2023.

[17] H. Mozannar and D. Sontag, "Consistent estimators for learning to defer to an expert," in *Proc. ICML*, 2020.

[18] S. Farquhar, J. Kossen, L. Kuhn, and Y. Gal, "Detecting hallucinations in large language models using semantic entropy," *Nature*, vol. 630, 2024.

[19] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in *Proc. NeurIPS*, 2017.

[20] L. S. Shapley, "A value for n-person games," in *Contributions to the Theory of Games II*, Annals of Mathematics Studies 28, Princeton Univ. Press, 1953, pp. 307–317.

[21] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, "Conformal risk control," in *Proc. ICLR*, 2024.

[22] R. J. Tibshirani, R. F. Barber, E. Candès, and A. Ramdas, "Conformal prediction under covariate shift," in *Proc. NeurIPS*, 2019.

[23] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017.

[24] S. Rabanser, S. Günnemann, and Z. C. Lipton, "Failing loudly: An empirical study of methods for detecting dataset shift," in *Proc. NeurIPS*, 2019.

[25] E. S. Page, "Continuous inspection schemes," *Biometrika*, vol. 41, no. 1/2, pp. 100–115, 1954.

[26] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York: Chapman & Hall, 1993.

[27] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, 1950.
