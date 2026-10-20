# Deviations from the submitted methodology

`methodology_document.{md,docx,pdf}` is the submitted proposal and has **not** been edited since submission. This file lists where the implementation now differs from it, and why. Each item is also a fallback or provision that the proposal itself allows.

## 1. Main pair is Qwen2.5-0.5B → 7B, not 1.5B → 7B

- **Why:** the 1.5B pilot failed gate G2 on the PopQA source (p01 0.084, gap 0.065). Section D.5 specifies Qwen2.5-0.5B-Instruct as the fallback, and the 0.5B pilot passed G2 on both sources and G3 (`docs/PILOT_LOG.md`).
- **Effect on the text of the proposal:** every statement that names the small model or its dimensions refers to 1.5B: Section A (stage table, Figure 1), B.3 (hidden-state table), C.1, C.3 ($d = 1{,}536$) and D.4.
- **Actual values for the full run:** hidden width 896; 24 layers, of which the 7 stored are $\{4, 7, 11, 14, 17, 21, 24\}$; $7 \times 3 \times 896$ fp16 values = 37,632 bytes per question, about 2.2 GB for 57,794 questions; probe feature dimension $d = 896$. The large model is unchanged (Qwen2.5-7B-Instruct).
- **Compute:** measured about 2.8 GPU-hours for the full pool (0.5 h small, 2.2 h large), against the 7 GPU-hours planned.

## 2. Grader refinement (the D.5 G1 fallback: "refine normalisation and alias handling")

The pilot-1 grader audit (95.2% agreement, SciQ 88%, 12 false negatives, 0 false positives; single-pass labels, see `docs/PILOT_LOG.md`) led to these changes in `cascade_shift/grading.py`. Section C.1 of the proposal describes the previous version.

| Change | Fixes (audited examples) |
|---|---|
| Canonical form for matching: number words 0–20 to digits; one leading possessive (`his`, `her`, …) stripped when a word remains; plural folding for words of more than 3 letters not ending in `ss`, `us`, `is` and containing no digit | `7` for `seven`; `Son` for `His son`; `reactants` for `reactant` |
| Words that restate the question do not count towards the five-extra-word limit | `Muscles are attached to bones by tendons.`; `Edward I of Portugal was the son of King John I of Portugal.` |
| New list rule: a comma, semicolon, `&` or `and` list is correct only if every item exactly matches an alias | `Jamie Dornan, Dakota Johnson` |
| **Stricter than before:** `and`, `&` and `+` now count as list markers that reject a containment match | `Paris and London` for `Paris`, which the previous version accepted |

Not fixed, because no safe rule exists: paraphrases and coarser answers (`Catholic` for `Catholic Church`, `Consumers` for `heterotrophs`, `About 2-3 liters` for `~2500 ml/day`), and one gold-label error. They are recorded as expected failures in `tests/test_grading.py`.

- **Effect on the audited sample:** 6 of the 12 false negatives are fixed, giving 244/250 = 97.6% agreement and SciQ 92%. These figures are optimistic: the same rows motivated the changes, so the final audit on fresh rows is the real test.
- **Audit scope:** answers accepted only through a relaxation are flagged `relaxed` and `ambiguous`. The final grader audit (Section D.2) therefore covers every answer on which the exact and containment rules disagree **and** every relaxed answer, a superset of what the proposal states.
- **Offline:** grading is applied after generation, so the stored raw answers can be regraded at any time without touching a GPU.

## 3. Run manifest implemented

`cascade_shift/manifest.py` and `scripts/write_manifest.py` write the manifest that Section A describes: model and dataset revisions (hub commit hashes), library versions, dtype, GPU names, prompt text, seeds, row counts and the SHA-256 of the question table.

## 4. Pilot 1 used the earlier row selection

See `docs/PILOT_LOG.md`: pilot 1 drew its rows from every split, which Section D.5 does not allow. The fallback decision was triggered by that sample. Pilot 2 follows the protocol, and the choice of pair rests on pilot 2.
