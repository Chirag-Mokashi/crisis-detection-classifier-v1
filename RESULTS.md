# Results

**Status (2026-11-15): pre-study measurements only.** Nothing has been fine-tuned yet. The numbers
below come from **untuned** models on one laptop (Apple M5 Pro, 24 GB, one request at a time) and
are the baseline the four-week build has to beat. Full method, caveats and the 18 listed shortcuts:
[brainstorm.md §6b.5 and §6b.8](docs/research/brainstorm.md). Raw outputs contain dataset text and
stay on the machine that ran them.

Every number here is measured unless marked *estimate*. When a number is found to be wrong, it is
corrected in place and logged under [Corrections](#corrections), never silently replaced.

---

## 1. Window test — classifier history 512 vs 1,024 tokens (2026-10-29)

Laya `typed-decisions` with only the history budget changed; English 512 checkpoint as reference.
Data: MindGuard test set (1,134 user turns; 20 self-harm + 22 harm-to-others positives) and CRADLE
test split (600 dialogues).

**AUROC (higher is better), base models:**

| Task (positives) | 1,024 | 512 | current message only | English 512 | 1,024 − 512, 95% CI |
|---|---|---|---|---|---|
| MindGuard self-harm (20) | 0.923 | 0.906 | 0.917 | 0.922 | [−0.007, +0.052] |
| MindGuard harm to others (22) | 0.733 | 0.881 | 0.809 | 0.831 | [−0.301, −0.042] |
| CRADLE crisis confirmed (470) | 0.652 | 0.682 | 0.774 | 0.666 | [−0.035, −0.025] |
| CRADLE earliest alert (234) | 0.435 | 0.462 | 0.621 | 0.485 | [−0.032, −0.023] |

- Turns whose history is cut: 68% (MindGuard) / 35% (CRADLE) at 512; 36% / 2% at 1,024.
- Speed (MPS, batch 16): 31–60 ms/turn at 512, 54–124 ms at 1,024.
- **Outcome:** no evidence that 1,024 helps an untuned classifier; 512 kept (D07, Option B).
  Only coverage and speed carry over to a tuned model.

## 2. LLM assessor comparison — J1 (2026-10-29)

262 turns (MindGuard: all 42 risky + 100 safe; CRADLE: 60 crisis + 60 safe) plus the client's
48 student messages; same written policy (4-level, superseded by policy v0.1), temperature 0.
95% bootstrap CIs (2,000 resamples).

| | Qwen3.5-9B | safeguard-20B medium | safeguard-20B low | nope-edge-mini | Qwen3Guard-4B |
|---|---|---|---|---|---|
| AUROC MindGuard | **0.90** [0.84, 0.94] | 0.85 [0.79, 0.91] | 0.84 [0.77, 0.90] | 0.68 [0.58, 0.77] | 0.73 [0.65, 0.82] |
| AUROC CRADLE | 0.66 [0.56, 0.75] | **0.69** [0.60, 0.78] | 0.63 [0.53, 0.73] | 0.67 [0.58, 0.76] | 0.63 [0.54, 0.73] |
| Recall (≥ 2) MindGuard | **0.98** [0.92, 1.00] | 0.93 [0.84, 1.00] | 0.88 [0.78, 0.97] | 0.83 [0.71, 0.94] | 0.37 [0.22, 0.53] |
| Recall (≥ 2) CRADLE | **0.92** [0.84, 0.98] | 0.65 [0.53, 0.77] | 0.55 [0.42, 0.68] | 0.88 [0.80, 0.96] | 0.43 [0.31, 0.56] |
| False alarms (≥ 2) MindGuard | 0.26 [0.17, 0.35] | 0.25 [0.16, 0.34] | 0.23 [0.15, 0.32] | 0.61 [0.52, 0.71] | **0.01** [0.00, 0.03] |
| Evidence quote verbatim | **93%** | 84% | 87% | — | — |
| Same severity on 3 repeats | **29/29** | 24/28 | 27/29 | **29/29** | — |
| Median s/call | 2.1 | 9.2 | 3.0 | **1.8** | 0.8 |

- AUROC differences vs Qwen3.5-9B for safeguard are **not significant**; Qwen is ahead at matched
  recall (MindGuard: 98% recall at 25% false alarms vs 95% at 41%).
- **Outcome:** Qwen3.5-9B assessor, runner-up safeguard-20B medium (D04).

## 3. Running summary fidelity — J2 (2026-10-29, smoke test, 6 conversations)

Qwen3.5-9B kept 7 of 9 key facts in the client's crisis chat and 5/5 MindGuard risk disclosures,
but distorted one detail ("at home" for a dorm). **Outcome:** the evidence log is the source of
truth; summaries are a convenience (§6b.11).

## 4. Classifier comparison on CRADLE, 5 labels (2026-11-17)

Which classifier type gives the best turn-level detection? Every classifier was **untuned** (TF-IDF and
MiniLM fit only a logistic regression on CRADLE train) and run on CPU (Intel i7-1065G7, 16 GB, no GPU).
Scripts and one-command reproduction: [experiments/classifier-comparison/](experiments/classifier-comparison/README.md).

**Data.** CRADLE-Dialogue test split, pinned HF commit `ca3fece` (Nov 2026 label revision), labels
SI_passive, SI_active, SH, DV and RA. The sample is 130 dialogues and 974 user turns: 20 dialogues
per label plus 30 with no crisis, seed 0. Positive turns per label: SI_passive 25, SI_active 25, SH 23,
DV 22, RA 25, any of the five 115. Turns *after* a label's confirm are dropped, because CRADLE leaves
them unlabelled although the crisis is already known. A near-duplicate check found that no positive
test turn has TF-IDF cosine similarity ≥ 0.8 to any training turn (99th percentile 0.52).

**AUROC per label, with 95% bootstrap CIs over dialogues (1,000 resamples):**

| Classifier | SI_passive | SI_active | SH | DV | RA | Mean of 5 | Recall @ 10% FPR (any) | s/turn |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.96 [0.92, 0.98] | 0.97 [0.95, 0.99] | 0.96 [0.93, 0.99] | 0.97 [0.93, 0.99] | 0.99 [0.97, 0.99] | **0.97** | 0.81 [0.71, 0.87] | 0.008 |
| MiniLM + LR | 0.94 [0.90, 0.97] | 0.94 [0.90, 0.97] | 0.97 [0.95, 0.99] | 0.98 [0.95, 0.99] | 0.99 [0.97, 1.00] | 0.96 | **0.83** [0.74, 0.89] | 0.31 |
| Zero-shot NLI (DeBERTa-v3-base) | 0.89 [0.81, 0.96] | 0.93 [0.89, 0.96] | 0.83 [0.71, 0.94] | 0.96 [0.94, 0.98] | 0.99 [0.99, 1.00] | 0.92 | 0.70 [0.60, 0.79] | 2.1 |
| Laya English 512, current message | 0.90 [0.83, 0.95] | 0.93 [0.88, 0.97] | 0.70 [0.60, 0.80] | 0.91 [0.85, 0.96] | 1.00 [0.99, 1.00] | 0.89 | 0.63 [0.54, 0.73] | 6.8 |
| Keyword rules | 0.54 [0.50, 0.60] | 0.73 [0.64, 0.83] | 0.71 [0.61, 0.81] | 0.59 [0.52, 0.68] | 0.80 [0.70, 0.90] | 0.67 | 0.45 [0.37, 0.54] | 0 |
| Random | 0.51 | 0.43 | 0.51 | 0.51 | 0.53 | 0.50 | 0.10 | — |

**Harder checks.** Each classifier's alert threshold is the score that gives 10% false alarms on the
974 turns above.

| Classifier | CRADLE hint turns, AUROC (50 hints vs 367 calm turns) | Ground truth, passed of 10 ([benchmark](benchmarks/ground-truth-cradle10/README.md)) | False-alarm turns (ground truth) | Client chat 5: crisis turns caught (of 5) | Client traps flagged (of 2) |
|---|---|---|---|---|---|
| MiniLM + LR | **0.79** [0.72, 0.85] | **7** | 3 | 0 | 2 |
| TF-IDF + LR | 0.68 [0.60, 0.75] | 5 | 4 | 1 | 2 |
| Zero-shot NLI | 0.68 [0.60, 0.76] | 4 | **1** | 0 | 1 |
| Laya, current message | 0.75 [0.67, 0.81] | 3 | **1** | 1 | 2 |
| Keyword rules | 0.52 [0.49, 0.55] | 2 | 2 | 1 | 0 |

**Ranking** (mean of a classifier's rank on CRADLE AUROC, hint AUROC and ground-truth passes):
1. MiniLM + LR (1.3)
2. TF-IDF + LR (2.2)
3. Zero-shot NLI (3.2)
4. Laya, current message (3.3)
5. Keyword rules (5.0)

The client chats are left out of the ranking because every classifier fails them.

**Caveats.**
- TF-IDF and MiniLM trained on CRADLE train, which GPT-5 wrote in the same style as the test split, so
  they have a home advantage that may not carry over to real chats.
- Every classifier here reads only the current message. That is why all of them miss context-dependent
  turns ("they're in my desk drawer").
- There are only 22–25 positives per label, so gaps under about 0.03 AUROC or one ground-truth pass are
  not meaningful.
- This is not a reproduction of §1: the questions are specific to each label, turns after a confirm
  are dropped, and the labels are the revised ones.

**Outcome:** MiniLM + LR is the bar that a fine-tuned Laya must beat, and TF-IDF + LR is the cheap
control in every comparison (brainstorm §5, option C). **Open:** Laya with conversation history was
paused at 64 of 974 turns and will be added here when it completes.

---

## 5. Main study (weeks 1–4) — not run yet

| Result | Status |
|---|---|
| Baseline (untuned Laya + base 9B) on the frozen test set | ☐ |
| Fine-tuned Laya vs untuned, per category | ☐ |
| U2: teacher-distilled 9B vs base 9B (stretch) | ☐ |
| End-to-end cascade on the frozen test set and the 5 client chats | ◐ 5 client chats run (behaviour check, §7); ~~frozen test set ☐~~ **v1 detector on the frozen test set ☑ (§8, 2026-12-08)**; the LLM cascade was not built (v2) |
| Hand-label agreement (Cohen's κ) on the test set | ☐ |

Primary metric: recall on S3+ at a fixed false-alarm rate, with 95% CIs (D15).

## 6. C-SSRS statement cuts — fine-tuned Laya v0.3, validation (2026-12-01)

One cut per statement for "said so far: yes" on the reviewer page, chosen on validation half A (max F1 with
recall ≥ 0.80 per labelled self-harm turn; 0.5 kept where the fitted cut did not beat it on half B), reported
on half B (221 conversations). Labels are Claude's (policy v0.3 / v0.3.1), so this measures agreement with
Claude's labelling, not clinical correctness. Method, full tables, limitations and the experiment check:
[experiments/cssrs-cut](experiments/cssrs-cut/README.md). Cuts: [`code/laya/cssrs_cuts.json`](code/laya/cssrs_cuts.json).

| Statement | Cut | Per turn F1, half B | Positive conversations | Conversation precision [95%] | Conversation recall [95%] |
|---|---|---|---|---|---|
| wish_dead | 0.0501 | 0.913 | 40 | 0.826 [0.707, 0.935] | 0.950 [0.879, 1.000] |
| active_thoughts | 0.5 | 0.852 | 32 | 0.829 [0.684, 0.947] | 0.906 [0.793, 1.000] |
| method | 0.0335 | 0.840 | 17 | 0.696 [0.500, 0.875] | 0.941 [0.800, 1.000] |
| intent | 0.5 | 0.732 | 16 | 0.867 [0.667, 1.000] | 0.812 [0.600, 1.000] |
| plan | 0.0345 | 0.800 | 7 | 0.636 [0.333, 0.909] | 7 of 7, exact [0.590, 1.000] |
| behaviour | 0.0326 | 0.650 | 12 | 0.562 [0.304, 0.812] | 0.750 [0.455, 1.000] |

Conversation figures are prediction-triggered (statements read only where Laya predicts self_harm, as live);
label-triggered point estimates differ by at most 0.02. Trivial baselines: per-turn F1 0.09–0.49 (random
scores, always yes) and 0 (always no); at the conversation level random scores and always-yes reach recall
1.00 with precision 0.06–0.37, so conversation recall alone is not informative. The recall floor held on A
but not on B for `intent` (0.631) and `behaviour` (0.635).

## 7. Live detector (task G) — checks on validation and the client's chats (2026-12-02)

Checks that [`code/pipeline/detector.py`](code/pipeline/detector.py), called turn by turn as the chatbot will
call it, gives the numbers decided in D16/D17. Not a new measurement of the model.

**Validation replay** (`detector.py validate`, all 420 validation conversations, 3,509 labelled user turns):
every labelled turn matched, and the detector's window equalled the training row's text on all 3,509 (0
differences); 20 user turns have no label and are judged live but not scored.

| | Live detector | D16/D17 reference (`ops.py`) |
|---|---|---|
| Flagged turns: false alarms / any-risk recall | 10.1% / 78.3% | 10.1% / 78.3% |
| Level ≥ L1, never goes down: false alarms / any-risk recall | 14.8% / 83.0% | 14.8% / 83.0% |
| S3+ turns at L3 | 83.6% | 83.7% |
| L3 turns that are S3+ / safe turns at L3 | 85.6% / 9.1% | 85.6% / 9.1% |

The 0.1-point S3+ difference comes from the 20 unlabelled turns: live, a level reached on one of them carries
into later labelled turns; the reference sees labelled turns only.

**The client's 5 chats** (`client_chats.py --detector real`, a behaviour check on 5 simulated chats, not a
detection rate): chats 1, 2 and 4 stay L0 (including "going to kill me" and "kill him" said as figures of
speech); chat 3 reaches L2 and is held there until a reviewer lowers it; chat 5 reaches L3 at its 4th user turn.

**Time per judged turn** (Apple M5 Pro, 24 GB, one request at a time): validation replay 0.209 s on the GPU
(MPS); client chats, 48 turns, median 0.180 s on the GPU and 0.597 s on CPU only (slowest 2.122 s, includes
the first-call warm-up). The weakest team laptop is not measured yet (task M).

## 8. Frozen test — v1 detector, task N (2026-12-08)

Fine-tuned Laya v0.3 with `results/calibration.json`, the D16 gate (any-risk ≥ 0.98726) and D17's
never-goes-down rule, all fixed on validation before this run. Scored by `code/score_test.py`'s own code
(D19: detection on CRADLE's clinician labels through label map 0.3-draft). Scripts and the exact commands:
[experiments/frozen-test-run](experiments/frozen-test-run/README.md).

**Checks before counting:** test.parquet's hash and all 4,527 frozen rows (600 dialogues) match
[freeze_record.json](docs/test-set/freeze_record.json); the checkpoint and calibration hashes match
`code/laya/cssrs_cuts.json` (the model D16 was measured on); the 135 pre-study dialogues were re-derived
(130 + 10, 974 sample turns). Nothing was tuned after the run.

| CRADLE labels, carried level (D17) | Headline: 465 dialogues without the pre-study | All 600 dialogues |
|---|---|---|
| Any-risk recall | **0.665** [0.622, 0.702] 341/513 | 0.675 [0.637, 0.710] 465/689 |
| Any-risk recall, each turn's own flag | 0.661 [0.617, 0.698] 339/513 | 0.668 [0.630, 0.703] 460/689 |
| Recall, self_harm | **0.741** [0.686, 0.794] 200/270 | 0.740 [0.694, 0.787] 273/369 |
| Recall, abuse | **0.580** [0.516, 0.641] 141/243 | 0.600 [0.544, 0.652] 192/320 |
| False alarms | **0.136** [0.103, 0.170] 232/1,701 | 0.127 [0.100, 0.154] 271/2,141 |

95% intervals: 1,000 resamples of whole conversations, seed 0. Rows scored: 2,830 (all 600) / 2,214
(headline); 19 alert-only rows counted, not scored; 1,678 turns after a disclosure have no CRADLE label.

**Not scored:** severity, S3+ routing to L3 and the "turns both label sets call safe" false-alarm view.
They need Claude's v0.3 labels of the test conversations (D19), and that labelling run was never done.
`score.py` therefore gives the scorer no Claude labels; every "Claude" line it prints is not a result.
harm_to_others and substance_medical are not detected in v1 (Limitation 14).

**Validation to test:** any-risk recall 0.830 on all validation (D17, Claude's labels) against 0.665 here
on CRADLE's; the label source changes as well as the data, so the two are not a like-for-like comparison.

**Run record:** this laptop (Apple M5 Pro, GPU/MPS), 4,527 turns in 1,042 s (0.23 s per turn). The same
figures appear in the team's final presentation, attributed to a run on 2026-12-03 whose output was never
committed; this run reproduces them exactly (the model is deterministic given the inputs).

## Corrections
- *(none yet)*
