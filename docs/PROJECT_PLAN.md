# Project Plan

A solo project, built on Kaggle's free GPUs. The scientific specification (definitions, metrics, hypotheses) is in [`METHODOLOGY.md`](METHODOLOGY.md); this document covers what to build, in what order, and on what compute.

---

## 1. Locked decisions

| Decision | Choice | Why |
|---|---|---|
| Task | Closed-book short-answer QA | Cheap to generate, graded automatically, standard setting for hidden-state probes. Multiple choice would reduce the probe to output confidence; long-form would need a noisy LLM judge. |
| Shift family A (domain/format) | TriviaQA → NQ-Open (near), SciQ open-form (domain), HotpotQA (far) | Same answer format, increasingly distant query distributions |
| Shift family B (difficulty) | PopQA, high-popularity → low-popularity entities | Smooth difficulty axis with an identical format |
| Shift construction | Mixtures $P_\alpha=(1-\alpha)P_S+\alpha P_T$, $\alpha\in\{0,0.1,…,1\}$ | A severity you control, which a fixed benchmark-to-benchmark comparison can't give |
| Main model pair | Qwen2.5-1.5B-Instruct → Qwen2.5-7B-Instruct | Same family, fits on 2×T4, not gated |
| Replication pair | Llama-3.2-1B-Instruct → Llama-3.1-8B-Instruct | Headline results only, done last if time allows |
| Probe | L2 logistic regression; 7 layers × 3 poolings × 2 targets (correctness / benefit) | Cheap, interpretable, and the factors map onto H3 and H4 |
| Headline settings | $\lambda=0.2$; budgets $B\in\{0.2,0.4\}$ | Fixed in advance (see METHODOLOGY §1.1) |
| Compute | Kaggle 2×T4: **run both models once, store everything, analyse offline on CPU** | All experiments after generation are NumPy simulations needing no GPU |

### Scope tiers
- **Core** (needed for a complete project): Qwen pair; both shift families; probe factors; RQ1 (FDA, NRQ, APGR); RQ2 decomposition; RQ3 arms R0–R5; streaming with abrupt and gradual drift.
- **Extended** (do these if the core finishes early): Llama replication; MLP probe; recurring-drift stream; relation-stratified PopQA.
- **Stretch** (only if well ahead): semantic-entropy baseline; R6 conformal risk control; GSM8K short-answer target.

---

## 2. Compute plan (Kaggle)

Kaggle's limits change, so check your account page. At the time of writing they were roughly 30 GPU-hours a week, sessions of up to 12 hours, 2×T4 (16 GB each) or a P100, and about 20 GB of output per notebook version.

| Job | Volume | GPU estimate |
|---|---|---|
| Pilot (both models, 500 questions per dataset) | ~2.5k questions | ~1 h |
| Small model: generation + hidden-state pass | ~60k questions | ~1–1.5 h |
| Large model: generation only, fp16 split across 2×T4 | ~60k questions | ~3–4 h |
| Replication pair (extended tier) | ~60k questions | ~5 h |
| **Total** | | **~7 h core, ~12 h with replication** |

That comfortably fits within a single week's quota.

**Kaggle working rules**
1. **Use "Save Version → Save & Run All" for long jobs.** It runs in the background, so the browser can be closed. Keep each run under about 4 hours by giving it one model and one dataset group.
2. **Shard the outputs.** Write 2,000 questions per shard and skip shards that already exist, so a failed run resumes instead of restarting.
3. **Save outputs as Kaggle Datasets** (`cascade-shift-qwen-generations`, `cascade-shift-qwen-features`) and attach them to later notebooks. Generation is never repeated.
4. **T4 has no bf16 support,** so load in `torch.float16`. Check for NaNs during the pilot. If the small model's hidden states have fp16 issues, run its feature pass in fp32 (1.5B in fp32 is about 6 GB, which fits).
5. **Large model loading:** `device_map="auto"` across both T4s. A 7B model in fp16 is about 15 GB, which is too tight for one GPU.
6. **Internet** must be on, which needs phone verification on the Kaggle account. Store the Hugging Face token as a Kaggle **Secret** (needed for gated Llama models only).
7. **Notebooks stay thin.** Each one clones this repo, runs `pip install -e .`, and calls a script in `scripts/`. All logic lives in git, not in notebooks.

**Storage:** the features take about 64 KB per question for Qwen-1.5B (7 layers × 3 poolings × 1,536 dims × fp16), so roughly 4 GB in total.

---

## 3. Repository structure (to build in Phase 0)

```
cascade_shift/
  config.py            model IDs, layer lists, seeds, paths, headline λ/B
  data/
    loaders.py         HF datasets → unified schema
    splits.py          deterministic splits, PopQA bands, mixtures P_α
  generation/
    prompts.py         chat template + fixed 5-shot exemplars
    generate.py        batched greedy generation, sharded + resumable
    features.py        teacher-forced hidden states + token log-probs
  grading.py           normalisation + alias matcher
  probes/
    train.py           logistic / MLP; correctness + benefit targets
  cascade/
    simulate.py        frontier, threshold policies, utility
    metrics.py         NRQ, FDA, APGR, TTR, SRE, decomposition
  shift/
    severity.py        domain-classifier AUROC
    recalibrate.py     R0–R5 (R6 stretch)
    stream.py          drift schedules, KS/CUSUM detectors
scripts/               CLI entry points that the Kaggle notebooks call
notebooks/             thin Kaggle notebooks + local analysis notebooks
tests/                 grader cases; metric identities on synthetic data
docs/
```

### Data contract (fixed in Phase 0, implemented in `cascade_shift/io.py`)
- **`questions.parquet`**: one row per selected question: `qid, dataset, orig_split, question, answers[list], popularity, relation, family, role, band, split, pilot`. Written once by `scripts/build_questions.py`; every later step reads it.
- **Generations:** `raw/{pair}/{role}/{dataset}/shard_XXXX.parquet`, one per model role: `qid, dataset, pred, raw_gen, n_prompt_tokens, n_answer_tokens`. Small-model shards also hold `answer_ids, mean_logprob, min_logprob, first_logprob, empty, nonfinite`. Grading happens offline in `io.merge_generations`, which joins both roles onto the questions table, so the grader can change without re-running any model.
- **Features:** `features/{pair}/{dataset}/shard_XXXX.npz` with `qids`, `feats` of shape `(N, layers, 3 poolings, d)` in fp16, and `layers`.
- **Timing:** `timing/{pair}_{role}.jsonl`, one record per shard, including GPU and library versions.

A shard's parquet file is written last (atomically), so its presence marks the shard as complete, and a rerun skips it.

Fixing the contract first lets the analysis code be written and tested on **synthetic data with the same schema** while the real generations are still running.

---

## 4. Phases

Durations assume part-time work alongside other courses. The core path is about 9 weeks; dropping the extended tier compresses it to about 6–7.

### Phase 0: Foundations (week 1, no GPU)
- [x] Repo scaffold, `pyproject.toml`, the config module
- [x] Dataset loaders for TriviaQA, NQ-Open, SciQ, HotpotQA and PopQA, mapped to the unified schema (field names checked against fixtures; checked against the live hub in the pilot)
- [x] Deterministic splits, PopQA popularity bands, mixture builder
- [x] Grader, with unit tests on tricky cases (articles, punctuation, acronyms, aliases, over-long answers)
- [x] `cascade/simulate.py` + `cascade/metrics.py` plus a synthetic-data generator, with tests checking the RQ2 decomposition adds up exactly
- [x] Generation + feature extraction, tested on a tiny random model (batch invariance, padding, log-probabilities)
- [x] Pilot notebook `notebooks/kaggle_pilot.ipynb` and `scripts/pilot_report.py`
- [ ] Kaggle setup (you): phone verification, internet on, a GitHub token secret if the repo is private

**Output:** tests pass locally, and the Kaggle notebook can import the package.

### Phase 1: Pilot (week 2, ~1 GPU-hour)
- [ ] 500 questions per dataset through both Qwen models, with features extracted
- [ ] Hand-label 50 answers per dataset
- [ ] Check the gates: **G1** grader ≥ 95%, **G2** $p_{01}\ge0.10$ and $a_L-a_s\ge0.10$, **G3** probe AUROC ≥ 0.75. G4 (shift strength) is checked roughly here and properly in Phase 4.
- [ ] Measure real throughput and correct the GPU estimates

**Decision point:** go ahead, or apply a fallback from METHODOLOGY §10 (for example, switch the small model to 0.5B).

### Phase 2: Full generation (week 3, ~5 GPU-hours)
- [ ] Qwen pair over all ~60k questions in sharded background runs
- [ ] Publish the two Kaggle Datasets; record row counts and checksums in `docs/DATA_CARD.md`
- [ ] Final grader audit: a random 100 per dataset plus every answer where the grading rules disagree

**From here on, everything runs on CPU.**

### Phase 3: Probes (week 4)
- [ ] Train probes over 7 layers × 3 poolings × 2 targets × 5 seeds on each family's source split
- [ ] Log-probability baselines
- [ ] In-distribution table: AUROC, Brier score, ECE
- [ ] **Pre-registered selection rule:** the headline probe configuration is the one with the best *source-validation* AUROC. All configurations are still reported, and target data is never used for selection.

### Phase 4: RQ1 and RQ2 (weeks 5–6)
- [ ] α-sweeps for every target in both families, plus PopQA's natural bands
- [ ] Measured severity $S(\alpha)$ for every mixture
- [ ] FDA, NRQ, APGR, AUROC/ECE, TTR and budget drift against α, with bootstrap confidence intervals
- [ ] Decomposition with stacked-bar plots for each family
- [ ] Test H1–H4

### Phase 5: RQ3 (weeks 7–8)
- [ ] Recalibration arms R0–R5 at $k\in\{10,…,1000\}$, 20 label draws each
- [ ] Recovery fraction and $k_{90}$ for each arm, plus the SRE heatmaps showing how far each arm extends the envelope
- [ ] Streaming simulation (abrupt and gradual drift, plus a no-drift control): regret against labels used, detection delay, false alarms
- [ ] Test H5 and H6

### Phase 6: Write-up (week 9, plus the extended tier if time allows)
- [ ] Apply [`literature_review_addendum.md`](literature_review_addendum.md) to the review
- [ ] Paper-style report: introduction (from the review), method, results, limitations
- [ ] Extended tier: Llama replication of the headline figures (~5 GPU-hours)

---

## 5. Planned figures and tables

1. System diagram: small model → probe → threshold → large model
2. Frontiers $A_\alpha(r)$ for α ∈ {0, 0.5, 1}, with random and oracle reference lines, one panel per target
3. **RQ2 decomposition:** stacked bars of marginal capability, complementarity, ranking and transport against α, side by side for Family A and Family B. This is the H1 figure.
4. TTR against ΔAUROC, showing that AUROC misses deployment regret (H2)
5. Heatmap of the ranking term by layer × pooling (H3)
6. Correctness vs benefit probe: TTR at matched AUROC (H4)
7. Recovery curves: utility against labels $k$ for each recalibration arm (H5)
8. SRE heatmaps over α × λ: frozen threshold vs the best arm
9. Streaming timeline: drift schedule, detector alarms and regret (H6)
10. Table: in-distribution probe metrics; Table: $k_{90}$ for each arm and target

---

## 6. Risks

| Risk | Mitigation |
|---|---|
| A Kaggle run times out or the quota runs out | Runs under 4 h, resumable shards, generation done once |
| fp16 numerical issues on T4 | NaN checks in the pilot; fp32 feature pass for the small model |
| Grader noise contaminates the RQ2 attribution | Audit concentrated on answers where the rules disagree; exact-match sensitivity rerun |
| Too little headroom (escalation rarely helps) | Gate G2, then fall back to Qwen2.5-0.5B as the small model |
| Shift too weak to move the threshold | Gate G4, then switch to a further-away target |
| Probe overfits PopQA's smaller source set | PCA before the probe, stronger L2 penalty, learning curves in the appendix |
| Few-shot exemplars leak into the evaluation splits | Exemplar questions excluded from every split by `qid` |
| Models trained on these benchmarks | Changes absolute accuracy, not the *relative* effect of shift; stated as a limitation |
| Scope creep with one person | Strict core / extended / stretch tiers; nothing extended starts before Phase 5 is finished |

---

## 7. Next steps

1. **You:** phone-verify your Kaggle account, turn on internet and GPU in a test notebook, and create a Hugging Face account (accept the Llama licence now if you want the replication pair later).
2. **Me:** build Phase 0 in this repo: the package scaffold, dataset loaders, grader with tests, the synthetic-data generator, `metrics.py` with the decomposition tests, and the pilot Kaggle notebook.
3. **You:** run the pilot notebook on Kaggle (~1 GPU-hour) and send back the gate summary it prints.
