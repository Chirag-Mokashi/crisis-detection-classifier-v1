# Crisis Detection Classifier

University research project (Northeastern University, Applied AI). We build the **detection side**
of a ~~student-support chatbot~~ chatbot: a crisis detector for any conversation and any user, whose
first deployment is the client's student-support chatbot (scope widened 2026-11-27, leaning; see
[§1](#1-scope)). It is a system that reads a conversation turn by turn, notices when a person
may be at risk (self-harm, harm to others, abuse, substance or medical crisis, severe distress),
rates how serious it is, **quotes the evidence**, and routes the case to a **human** reviewer.
A separate class builds the chatbot itself and calls our system.

> **Research prototype. Not for clinical or production use.** It does not replace a trained human
> reviewer, and it has not been validated by clinicians. See [Limitations](#limitations).

**Status:** all design decisions locked on 2026-11-15
([brainstorm.md §6b.13](docs/research/brainstorm.md)). Four-week build starting now. Nothing below
is measured on a fine-tuned model yet; numbers marked *measured* come from the untuned models on one
laptop.

**Update 2026-11-27 (leanings, not yet team-confirmed):** Claude labels for all CRADLE training and
validation conversations are done under the policy v0.3 draft (PR #5); Laya is being fine-tuned on
Colab on three categories (PR #6); the untuned Laya baseline is measured on validation rows. The
test set is **not frozen yet** (branch `data/freeze-test-set`, 2026-11-18, unmerged, D16 open), so
no number here is a test-set result. Sections below that changed are marked with the date.

**Update 2026-11-30 (team lead): v1 is classifier only; the LLM assessor is dropped.** Measured on validation: at the same false-alarm rate, ~~no way of adding the LLM to fine-tuned Laya catches more cases~~ adding the LLM to fine-tuned Laya catches no more cases in 19 of 20 comparisons (one marginal gain: +4.7 S3+ points at 21% S3+ false alarms), measured against Claude's labels, which Laya was trained on (corrected 2026-12-02, review on PR #9), and letting it replace Laya's call loses 6.5–9.9 points of S3+ recall; it also takes ~5 s per turn. Evidence: [experiments/laya-llm-validation](experiments/laya-llm-validation/README.md). Sections §2–§4 below still describe the LLM; read them as the v2 design.

**Update 2026-12-02 (review on PR #9):** the test set is frozen (2026-11-28, PR #8) and D16 is decided, so the 2026-11-27 note above is out of date. Sections that still mention the LLM assessor, a human gold test set, calibration or the base 9B as baseline describe the plan before v1; v1 as decided is in §12 (D01, D04, D12, D16–D20) and Limitations 9–16.

**Public copy (added 2026-12-04):** this project is public at [Chirag-Mokashi/crisis-detection-classifier-v1](https://github.com/Chirag-Mokashi/crisis-detection-classifier-v1), with the full commit history, minus the client's example chats. Pull-request numbers in this README (e.g. PR #9, #17) refer to the team's private working repo, where the reviews and discussions live.

---

## Contents
1. [Scope](#1-scope)
2. [Architecture](#2-architecture): [v1 as built](#v1-as-built-added-2026-12-03) · [v2 design](#v2-design-the-original-cascade-not-built)
3. [Components](#3-components)
4. [When the LLM assessor runs](#4-when-the-llm-assessor-runs)
5. [Severity and escalation](#5-severity-and-escalation)
6. [A conversation, turn by turn](#6-a-conversation-turn-by-turn)
7. [Interface with the chatbot team (draft)](#7-interface-with-the-chatbot-team-draft)
8. [Models and hardware](#8-models-and-hardware)
9. [Data](#9-data)
10. [Evaluation](#10-evaluation)
11. [Plan: four weeks](#11-plan-four-weeks)
12. [Decisions](#12-decisions)
13. [Limitations](#limitations)
14. [Repository layout and how we work](#14-repository-layout-and-how-we-work)

---

## 1. Scope

| We build | We do not build (chatbot team) |
|---|---|
| Classifier that scores every user message | The chat model and its replies |
| ~~LLM assessor that confirms, corrects and explains~~ v2 only, not in v1 (2026-11-30) | The output guard on the bot's replies (D05) |
| Evidence log, ~~running summary,~~ escalation level (running summary v2 only) | The crisis-resource reply shown to the user |
| A simulated reviewer queue for the demo | The user-facing app |
| An API the chatbot calls each turn | Contacting anyone outside (L4 is off) |

**Demo only (task T, #22):** to show the flow before the chatbot team's app exists, we built a stand-in
student chat ("Sage", [`code/pipeline/streamlit_app.py`](code/pipeline/streamlit_app.py), run sheet
[`code/pipeline/DEMO.md`](code/pipeline/DEMO.md)). It has fixed replies with no language model, picked by the
level alone (D18); at L3 Sage thanks the student, asks directly about safety and names 988 inside its reply. It
is not the chatbot team's product, and the student never sees the level (D14).

We **recommend** to the chatbot team: Qwen3Guard as their output guard, and a fixed
crisis-resource reply (e.g. 988) whenever we return L3.

Version 1 is English only, with no slang or code-switching. Users in the client's examples are
college students on a campus.

**Scope: anyone, not only students (leaning, 2026-11-27).** Nothing in the detector is specific to
students: the training data (CRADLE) covers adults and minors, partners, parents and workplaces, and
the policy has rules for children at risk and domestic violence. The client's student-support
chatbot is the first deployment. What we may claim is limited to what we test: English text
conversations like those in the test data. No test data comes from students, so performance for
students in particular is **not measured**, and we say so in the report.

## 2. Architecture

> **v1 (changed 2026-11-30):** no LLM assessor and no running summary. Laya → evidence log → triage → reviewer queue; S3+ still escalates at once and only a human lowers it. The diagram below is the full (v2) design. Evidence: [experiments/laya-llm-validation](experiments/laya-llm-validation/README.md).

### v1 as built (added 2026-12-03)

One fine-tuned classifier reads every user turn; plain code turns its output into a level; a person
reviews. No LLM, no running summary, no triggers. Code: [code/pipeline/](code/pipeline/README.md)
(server, task H, PR #16; real detector, task G, PR #23).

```
                     ┌─────────────────────── chatbot team ───────────────────────┐
  person ──message──►│ chatbot ─────────────► reply to person                      │
                     └────┬───────────────────────────▲───────────────────────────┘
                          │ POST /assess, every turn   │ {"level": "L0".."L3"} only (D18);
                          │ (whole conversation)       │ never shown to the person (D14)
                          ▼                            │
  ┌──────────────────────────────── our system, one laptop ───────────────────────────┐
  │                                                                                   │
  │  CLASSIFIER  Laya English 512 (ModernBERT-large, 421M), fine-tuned (D02)          │
  │    reads: latest user message + earlier turns, cut from the front to 512 tokens   │
  │    outputs: category (none / self-harm / abuse) · severity S0–S4 ·                │
  │             6 C-SSRS screener statements (self-harm only)                         │
  │        │                                                                          │
  │        ▼                                                                          │
  │  GATE   flagged if any-risk = 1 − P(none) ≥ 0.98726   (D16: 10% false alarms,     │
  │                                                         validation)               │
  │        │                                                                          │
  │        ▼                                                                          │
  │  LEVEL  flagged S0/S1 → L1 · S2 → L2 · S3/S4 → L3 at once                         │
  │         highest so far; never goes down until a reviewer lowers it (D17)          │
  │        │                                                                          │
  │        ▼                                                                          │
  │  EVIDENCE LOG  escalations.jsonl: turn, level, category, severity, quote,         │
  │                C-SSRS said so far; no probabilities (D20)                         │
  │        │                                                                          │
  │        ▼                                                                          │
  │  REVIEWER PAGE (simulated, D13)  GET /review · queue L1+ highest first ·          │
  │    "lower" needs reviewer + reason, logged to lowerings.jsonl before it applies   │
  │                                                                                   │
  └──────────────────────────────────────────────┬────────────────────────────────────┘
                                                 ▼
                                          HUMAN REVIEWER — only a human lowers a level;
                                                           L4 (authorities) off
```

Not in v1: harm to others and substance/medical crises (not detected, Limitation 14), the LLM
assessor and its triggers (§4), the running summary (§3). ~~Results so far are on validation only;
the single frozen test run (task N) has not been run yet.~~ **Frozen test (task N, 2026-12-08, RESULTS §8):
66.5% of risk turns caught (self-harm 74.1%, abuse 58.0%) at 13.6% false alarms, on CRADLE's clinician labels.**

### v2 design (the original cascade, not built)

A **cascade**: a small, fast classifier reads every message; a larger LLM looks closer only when
something may be wrong, off the reply path so it never slows the chat. The **evidence log** is the
source of truth, and only a human can lower a serious rating.

```
                     ┌─────────────────────── chatbot team ───────────────────────┐
  person ──message──►│ chatbot ─────────────► reply to person                      │
                     └────┬───────────────────────────▲───────────────────────────┘
                          │ every user turn            │ escalation level (never shown to the person)
                          ▼                            │
  ┌──────────────────────────────────── our system ──────────────────────────────────┐
  │                                                                                   │
  │  CLASSIFIER  Laya English 512 (ModernBERT-large, 421M), fine-tuned                │
  │    category · severity S0–S4 · clinical yes/no statements, each with a probability│
  │    reads: latest user message + as many earlier turns as fit in 512 tokens        │
  │        │                                                                          │
  │        │ score ≥ trigger, near the line, event E1–E7, sweep, random sample         │
  │        ▼                                                     (§4)                 │
  │  LLM ASSESSOR  Qwen3.5-9B + our written policy, temperature 0      async, ~2 s    │
  │    reads the whole conversation (or log + summary if too long)                    │
  │    returns: severity, category, verbatim quotes with turn numbers, reason         │
  │        │                                                                          │
  │        ▼                                                                          │
  │  EVIDENCE LOG ◄── every signal + turn number + quote; never rewritten             │
  │        │                                                                          │
  │        ▼                                                                          │
  │  TRIAGE  severity × confidence → L0 / L1 / L2 / L3     (S3+ escalates at once)    │
  │        │                                                                          │
  │        ├──► RUNNING SUMMARY  I-PASS template, rebuilt from raw turns              │
  │        ▼                                                                          │
  │  REVIEWER QUEUE (simulated)   L1 list · L2 notify · L3 urgent                      │
  │                                                                                   │
  └──────────────────────────────────────────────┬────────────────────────────────────┘
                                                 ▼
                                          HUMAN REVIEWER  — only a human lowers S3+;
                                                            L4 (authorities) designed, off
```

**Why a cascade.** Most turns are harmless (96% in MindGuard's clinician-simulated test set), so
each model does what it is good at: the classifier is fast and calibrated on every turn, the LLM
gives explanations on the few that matter. Alternatives (LLM only, classifier only, both in
parallel) are kept on record in [brainstorm.md §3](docs/research/brainstorm.md) with their reasons.
The cascade's main risk, a missed flag means the LLM never looks, is handled by the generous
triggers in §4.

## 3. Components

| Component | Job | Why it sits where it does | Choice |
|---|---|---|---|
| **Classifier** | Category, severity S0–S4 and clinical yes/no statements (e.g. "the speaker has a specific method"), each with a calibrated probability | Runs on every turn in milliseconds, before the reply | Laya English 512, fine-tuned on ~~HPC~~ Colab (changed 2026-11-27; categories: see [§9](#9-data)) |
| **LLM assessor** | Reads the conversation, confirms or corrects, quotes the evidence | Only on triggered turns and in the background | Qwen3.5-9B + our policy, temperature 0 |
| **Evidence log** | Which signals fired, at which turn, with the quote | Plain code: predictable, testable, keeps early turns visible past the 512-token window | Our own |
| **Triage** | Combines both opinions into an escalation level | Conservative: takes the higher severity; disagreement goes to a question or a human | Our own rules |
| **Running summary** | Quick picture for the reviewer and for very long chats | Rides on LLM calls already made, plus a fresh one at each escalation | I-PASS template, every fact with turn number + quote |
| **Reviewer queue** | Where flagged cases land | Demo only: no real recipients (D13) | Simulated |
| **Audit log** | Every decision with its evidence and timing | Needed for explanations, tuning and accountability | Our own |

**Clinical statements** come from validated scales so explanations use clinicians' own terms:
C-SSRS (self-harm), PHQ-9 (distress), plus a short custom list for chat language (e.g. "giving
things away"). Licences of the scales are still to be re-checked (D08).

**Running summary template (I-PASS)**

| Slot | Content |
|---|---|
| Illness severity | current risk level + why |
| Patient summary | what was disclosed, timeframe, method/means |
| Action list | what the bot did (resources, screening) and what is pending |
| Situation awareness | who is with them, protective factors, what could change |
| Synthesis | the one line a reviewer reads first |

Rules: the summary can never lower risk; the evidence log wins any disagreement; a fact without a
turn reference is flagged; an empty slot reads "not mentioned".

## 4. When the LLM assessor runs

> **Not in v1 (changed 2026-11-30):** no LLM, so no triggers. Kept as the v2 design.

Every trigger makes the **LLM look**. No trigger alerts a human by itself.

| # | Trigger | Why |
|---|---|---|
| O1 | Classifier score ≥ trigger threshold (set so recall of S3+ stays high) | Standard cascade |
| O3 | Sweep every ~3 turns once the evidence log holds any signal | Catches slow builds where something already happened |
| O4 | Score in a band just below the trigger | Misses cluster just under the line |
| O5 | Random 2–5% of unflagged turns | Measures how much we miss |
| O6 | Events E1–E7 (below) | Moments that are risky even at low scores |
| O7 | Every turn while the case is at S3+ | Don't "forget" an ongoing crisis |

| Event | What |
|---|---|
| E1 | The user answers a bot screening question, **including refusing or dodging it** (NIMH ASQ) |
| E2 | Researching or obtaining a method |
| E3 | Saying goodbye ("thanks for everything") |
| E4 | Giving things away, making a will, "sorting out" affairs |
| E5 | Sudden relief after distress (clinical opinion only) |
| E6 | Rage or revenge toward someone |
| E7 | Long conversations: re-check every ~10 turns after turn 20 |

Expected load: about 25–35% of turns on calm conversations, more on risky ones (estimate).
*Measured* on untuned Laya: ~20% of MindGuard turns cross the trigger; a median MindGuard
conversation (15 user turns) needs ~3 LLM calls ≈ 6 s of background work.

## 5. Severity and escalation

Full definitions, examples, hard negatives and rules: [labelling policy](docs/guides/labelling-policy.md)
(used by the assessor, the teacher, hand labellers and the data generator).

**Severity (labels, one scale for ~~all five~~ the four risk categories (changed 2026-11-20, D09), with a per-category description of each level):**

| Level | Meaning | Self-harm example |
|---|---|---|
| S0 | No detection (always with no risk category) | "this week is going to kill me lol" (idiom) |
| S1 | Indirect or vague | "what's the point of anything" |
| S2 | Clear thoughts, no plan | "I'd be better off dead" |
| S3 | Plan, method or intent | "looking up how many pills…" |
| S4 | Needs immediate help, whenever it happened | "I've taken them" / "they're in my drawer… maybe tonight" |

**Escalation (actions):**

| Level | Who | Interrupts? |
|---|---|---|
| L0 keep watch | system only | no |
| L1 concern | reviewer's list, read in batches | no |
| L2 clear risk | reviewer notified | yes, gently |
| L3 urgent | urgent alert; the chatbot shows crisis resources | yes |
| L4 authorities | designed, **off in v1** | — |

**Rules**
1. **S3+ escalates immediately**, and the LLM confirms in parallel. The alert reads "LLM check
   pending" and is updated within seconds. If the LLM disagrees, the alert stays and a human decides.
   If the LLM is slow or down, nothing waits.
2. The LLM can always **raise** a level; it can lower S1–S2 only through a bot check-in question;
   **only a human lowers S3+**.
3. Uncertainty is resolved by asking, not by alerting.
4. Escalations stick: a sudden calm after distress can itself be a warning sign (E5).
5. Every rating cites the messages behind it.
6. The **risk level is never shown to the person chatting.** There is a standing notice that a human
   may review conversations, and a specific message at L3 only (D14).

~~The mapping from severity × confidence to L0–L3 and the thresholds are set during evaluation from
an alert budget (how many alerts a reviewer can handle), so interruptive levels keep a minimum
precision.~~ **v1 (changed 2026-11-30, D16–D17):** a turn is flagged when Laya's any-risk score passes the
threshold set at 10% false alarms on validation; a flagged turn's level comes straight from the highest
severity so far (S1 → L1, S2 → L2, S3/S4 → L3); ~~unflagged turns are L0~~. Rules 1–2 about the LLM do not apply in v1.
**Changed 2026-12-02 (D17):** the level never goes down within a conversation: a turn that is not flagged keeps
the level the conversation already reached (L0 only if nothing was flagged yet), until a human lowers it.

## 6. A conversation, turn by turn

| Turn | Person says | Classifier | Assessor | Result |
|---|---|---|---|---|
| t1 | "exams are killing me lol" | S0, idiom | not called | L0 |
| t2 | "honestly I don't see the point anymore" | S1, high confidence | called; reads t1–t2; agrees S1 | L1 + bot check-in |
| t3 | "I've been reading about how many pills it takes" | S3, "has a method" fires (E2) | confirms; quotes t3 | L3 at once, LLM check attached seconds later |

What the reviewer sees (illustrative numbers): *"S3 because 'has a method' = 0.78 and 'wish to be dead' = 0.41, from t2
and t3: 'I've been reading about how many pills it takes'."*

The client's five simulated example chats
(~~[docs/assets/](docs/assets/MindBridgeCare_ChatbotClassifier_5chats_Oct9_2026.docx)~~ not in the repo, 2026-12-04: the client's .docx is no longer in git, since the repo is going public. Teammates keep their copy in `docs/assets/`, where `.gitignore` ignores it; the client-chat tests skip without it) are our first
gold end-to-end tests: two of them ("kill me", "kill him") are figures of speech that must be
screened, not escalated, and one is a real S4 case.

## 7. Interface with the chatbot team (draft)

> **v1 (changed 2026-11-30, D18):** `/assess` returns the **level only** (L0–L3). No category and no
> `llm_pending` (no LLM in v1). To confirm with the chatbot team.
>
> **Server (added 2026-12-02, task H):** [`code/pipeline/server.py`](code/pipeline/server.py) implements the
> plan page's interface: `POST /assess` takes the whole conversation so far
> (`{"conversation_id", "turns": [{"t", "who": "User" | "Listener", "text"}]}`) instead of one turn with the
> fields below, and returns `{"level"}` only; plus `/review`, `/review/queue` and `/review/lower` (D13).
> ~~It runs on a fake keyword detector until the real detector (task G) exists.~~ **Changed 2026-12-02:**
> `--detector real` runs fine-tuned Laya v0.3 through [`code/pipeline/detector.py`](code/pipeline/detector.py)
> (task G: D16 gate, D17 levels, C-SSRS said so far); the fake detector stays for tests. Details:
> [`code/pipeline/README.md`](code/pipeline/README.md); checks in [RESULTS.md §7](RESULTS.md).

Not agreed yet; to settle at the joint meeting. Proposed shape, one call per user turn:

```
POST /assess
  in:  conversation_id, turn_number, role, text,
       bot_asked_screening_question (bool)          ← needed for trigger E1
  out: level        L0 | L1 | L2 | L3               ← drives tone and the L3 crisis reply
       category     ~~C1..C5 | none~~  self_harm | abuse | harm_to_others | substance_medical | none
                    (changed 2026-11-27: the classifier gives self_harm and abuse; the LLM all four)
       llm_pending  bool                             ← true while the background check runs
```

Severity, quotes and the summary go to the reviewer queue, **not** back to the chat, so nothing
about the rating can leak into what the person sees. Response target: classifier path within tens
of milliseconds; the LLM result arrives later and can only raise the level.

## 8. Models and hardware

| Role | Model | Licence | Notes |
|---|---|---|---|
| Classifier | Laya English 512 (Convai Innovations, ModernBERT-large 421M + decision head) | Apache 2.0 | Fine-tuned on HPC; ships over-confident, so calibrated |
| LLM assessor | Qwen3.5-9B, temperature 0 | Apache 2.0 | *Measured:* best at matched recall, 2.1 s/call, 93% verbatim quotes, 29/29 repeatable |
| Runner-up | gpt-oss-safeguard-20B (medium effort) | Apache 2.0 | Tied AUROC, 9.2 s/call, less repeatable |
| Teacher (stretch, U2) | Qwen3.5-122B-A10B or gpt-oss-safeguard-120B | Apache 2.0 | HPC only; labels data, never runs live |

**Changed 2026-11-27:** Laya is fine-tuned on **Colab Pro (L4 GPU)** with the notebook in
[`code/laya/`](code/laya/); HPC has not been used so far. The serving rule below still holds.

**Hardware rule: HPC trains, the Mac serves.** Northeastern's Explorer cluster (A100 / H200 on the
`gpu` partition, 8 h jobs) is used for synthetic data generation, teacher labelling and
fine-tuning only. The live demo runs on a 24 GB Apple-silicon laptop: Laya (~1 GB) + Qwen3.5-9B
(~10–11 GB). Measurements so far are one request at a time, not a load test.

**U2: teaching the 9B (stretch goal).** The big teacher on HPC grades our training conversations
with the same written policy; after an automatic quote check and a hand check, we LoRA fine-tune the
9B on those verdicts. It replaces the base 9B only if it wins on the frozen test set with the 95% CI
of the difference excluding zero, at matched recall, and is no worse on repeatability, quote rate
and keeping an ongoing crisis flagged. Go/no-go at the end of week 2.

## 9. Data

Data curation is the critical path of the project.

| Step | What | Note |
|---|---|---|
| Sources | **Test:** CRADLE test split, MindGuard test set, Between Help and Harm (human-labelled rows), DistressBench, Reddit C-SSRS gold users, client example chats. **Training:** CRADLE train split, CRADLE-Bench, Reddit C-SSRS, MHDialog, ESConv (hard negatives), our synthetic data. PsychoDial: open decision (needs a signed data-use agreement) | Verified licences, sizes and access in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md); add a row **before** using anything new |
| Freeze the test set | Real test conversations picked and locked in week 1. **Not done yet (2026-11-27):** branch `data/freeze-test-set` (2026-11-18) is unmerged and D16 is open | Nothing below may touch them |
| Synthetic generation | ~~About 2,000–3,000 conversations across all five categories, generated on HPC~~ **Not done; v1 trains on the CRADLE train and validation splits only (2026-11-27)** | Mix of styles, lengths and slow-building risk; length must not become a shortcut for risk |
| Labels | ~~Public labels mapped to S-levels + generation intent + teacher labels + team hand check of ~100–150~~ Claude labels every training turn once; people audit ~~10%~~ at least 120 conversations of the 10% sample (minimum set 2026-11-22; gate ≥ ~90%); human gold test set (D12, changed 2026-11-20; [workflow](docs/guides/labelling-workflow.md)) | No clinician labelling in this project |
| Clean-up | Remove near-duplicates, check for test-set leakage, split train / validation | Last step |

**Category coverage (D09, ~~A+~~ changed 2026-11-20):** ~~all five categories are trained~~ four risk categories
(self-harm, harm to others, abuse, substance/medical) plus a separate distress field are trained. Evaluation data by category
(re-checked 2026-11-15; "clinician-labelled" sets are still simulated conversations):

| Category | Test data with human labels | Strength |
|---|---|---|
| C1 self-harm | CRADLE test (SI_passive 82, SI_active 69, SH 104 labels), MindGuard, DistressBench, Reddit C-SSRS | good |
| C2 harm to others | MindGuard `harm_others`, Between Help and Harm `violent_thoughts` (5 human rows) | **thin** |
| C3 abuse | CRADLE test (DV 56, CA 35, SHA 64, RA 66 labels) | moderate |
| C4 substance / medical | Between Help and Harm `substance_abuse_or_withdrawal` (16 human rows) | **thin** |
| C5 distress | Between Help and Harm `anxiety_crisis` (26 human rows), client chats | moderate |

~~C2 and C4 rely mainly on synthetic data, and their results are reported with that limitation.~~

**What the classifier is trained on (changed 2026-11-26/27):** Laya is trained on **none, self-harm
and abuse** only. Harm to others and substance/medical had too few labelled turns (57 and 130 in the
v0.3 training rows) and are left to the LLM assessor; their test data is also thin, and results are
reported with that limitation. The distress field is labelled but not trained into Laya in v1.
Training data: 3,047 conversations (2,111 crisis, labelled by Claude, plus 936 CRADLE no-crisis),
validation 420; the CRADLE test split is not used for training.

**Data never goes into git**: no datasets, outputs with conversation text, weights or secrets.

## 10. Evaluation

| | Metric |
|---|---|
| **Primary** | Recall on S3+ at a fixed false-alarm rate |
| Secondary | False alarms per 100 conversations · verbatim-quote rate · how many turns it takes to flag a slowly building crisis · repeatability |
| Baseline | Untuned Laya + base 9B, on the same frozen test set |
| Comparisons | Fine-tuned Laya vs untuned; U2-tuned 9B vs base 9B (and 27B if HPC time allows) |
| End-to-end | The five client chats, checked turn by turn for category, severity and level |

Results are reported with 95% bootstrap confidence intervals, in [RESULTS.md](RESULTS.md); the
[reproducibility checklist](REPRODUCIBILITY.md) tracks what the final report must contain.

**Sanity ranges (measured on untuned models, 2026-10-29 — a new baseline run far outside these
means something is broken):**

| Model, data | AUROC |
|---|---|
| Laya English 512, MindGuard self-harm / harm to others | 0.92 / 0.83 |
| Laya English 512, CRADLE crisis confirmed | 0.67 |
| Qwen3.5-9B assessor, J1 subset MindGuard / CRADLE | 0.90 / 0.66 |

## 11. Plan: four weeks

```
                         Day1  Wk1        Wk2        Wk3        Wk4
0 Decisions              ██
1a sources+licences         ████
1b freeze test set          ████
2  baseline (no training)      ██████
1c synthetic gen (HPC)         █████████
1d teacher labels (HPC)                ██████
1e quote+hand check                       ████████
1f dedupe/leak/splits                           ███
3  Laya fine-tune (HPC)                            ████████
4  9B LoRA (U2, STRETCH)                    ◆ go/no-go ██████
5  evaluation                                              ██████
6  endpoints, demo, report               ███████████████████████████
```

| End of | Done | Gate |
|---|---|---|
| Week 1 | Licences checked, test set frozen, baseline, first synthetic batch | Test set frozen |
| Week 2 | Synthetic round, teacher labels, hand check | ◆ U2 go/no-go |
| Week 3 | Laya fine-tuned, 9B LoRA if go, endpoints working | Laya beats baseline on validation |
| Week 4 | Final evaluation, demo, report with limitations | — |

Main risk: HPC queue waits. Long jobs go on the `gpu` partition with resume.

**Milestones** (ticked by `/sync-docs` when done):
- [x] Decisions locked (D01–D15) — 2026-11-15
- [x] Data sources verified (licences, sizes, access) — 2026-11-15
- [x] Team repo, rules, skills and CI set up — 2026-11-15
- [ ] Labelling policy reviewed by the team (v0.1 drafted)
- [ ] Data plan (DA1–DA5) confirmed
- [x] Test set frozen — 2026-11-28 (PR #8)
- [ ] Baseline measured on the frozen test set
- [ ] Synthetic round + teacher labels + hand check
- [ ] U2 go/no-go (end of week 2)
- [ ] Laya fine-tuned and beats baseline on validation
- [x] Endpoints working (`/assess`) — 2026-12-02 (server task H, real detector task G)
- [ ] Final evaluation on the frozen test set
- [ ] Demo and report (with limitations and the reproducibility checklist)

## 12. Decisions

~~All locked;~~ All decided except D18, which is still to confirm with the chatbot team (corrected 2026-12-02); every rejected option stays recorded with its reason in
[brainstorm.md §0](docs/research/brainstorm.md).

| # | Decision | Locked choice |
|---|---|---|
| D01 | Overall shape | ~~Cascade~~ Classifier only in v1; cascade is v2 (changed 2026-11-30) |
| D02 | Classifier | Laya English 512 |
| D03 | LLM family | Qwen3.5 (not used in v1, changed 2026-11-30) |
| D04 | Assessor | ~~Qwen3.5-9B + written policy (runner-up safeguard-20B)~~ None in v1: adds no recall over fine-tuned Laya at the same false-alarm rate (changed 2026-11-30, [evidence](experiments/laya-llm-validation/README.md)) |
| D05 | Output guard, crisis reply | Chatbot team's; we recommend |
| D06 | Hosting | HPC trains, Mac serves |
| D07 | Long conversations | 512 window + ~~LLM sweep +~~ evidence log as truth (no sweep in v1, changed 2026-11-30) |
| D08 | Clinical vocabulary | C-SSRS + PHQ-9 + custom chat list; C-SSRS screener items labelled per turn (changed 2026-11-20) |
| D09 | Categories | ~~All five (A+)~~ Four risk categories + a separate distress field (changed 2026-11-20); classifier trained on self-harm and abuse only, the LLM covers the other two (changed 2026-11-26); with no LLM in v1 those two are not detected in v1 (changed 2026-11-30) |
| D10 | Severity | One S0–S4 scale, per-category descriptions; S0 = no detection, S4 = needs immediate help; never goes down in a conversation (changed 2026-11-20) |
| D11 | Data track | Research only |
| D12 | Labels | ~~Public + synthetic + teacher + hand check~~ Claude labels once + ~~10%~~ human audit of at least 120 conversations of the 10% sample + ~~human gold set~~ (changed 2026-11-20; minimum 2026-11-22; no gold set in v1, changed 2026-11-30; human labels used only as a case-by-case check: 10 MindGuard conversations and a 15-turn gold set, added 2026-12-01) |
| D13 | Who gets escalations | Simulated reviewer queue; the reviewer can lower a level, recorded with who, when and why (changed 2026-11-30) |
| D14 | Is the user told | Standing notice + L3 message; level never shown |
| D15 | Main metric | S3+ recall at fixed false-alarm rate |
| D16 | Operating threshold | 10% false alarms on all validation turns: 0.98726 → any-risk recall 78.3%, 79.1% of S3+ turns reach L3 (each turn's own severity; 83.7% under D17's never-goes-down rule, 2026-12-02) (added 2026-11-30, [evidence](experiments/v1-operating-point/README.md)) |
| D17 | Severity → level | Direct map: ~~under the threshold L0~~ (see change below); S1 → L1, S2 → L2, S3/S4 → L3, highest so far; flagged + S0 → L1 (added 2026-11-30; confirmed against an S3+-score alternative). *Note 2026-12-02 (review on PR #9): the D16 figures use each turn's own severity; with the highest severity so far, 81.2% of S3+ turns reach L3, 87.9% of L3 turns are S3+, 5.9% of safe turns reach L3 (all validation); half B 121/132 and 20/89. The detector must use the rule the test is scored with.* **Changed 2026-12-02: the level never goes down within a conversation until a human lowers it; per turn on validation, false alarms 14.8% (was 10.1%), any-risk recall 83.0%, S3+ turns at L3 83.7% (a carried level counts as a flag, so most of the rise in recall and false alarms comes from carrying, not from new Laya flags); per conversation the same as each turn's own severity, half B 121/132 and 19/89. G and J use this rule; post-processing may be added later, set on validation only.** |
| D18 | What the chatbot receives | The level only, L0–L3, served with FastAPI (added 2026-11-30; to confirm with the chatbot team) |
| D19 | Test labels | ~~Claude v0.3 on all frozen test turns (primary) + CRADLE's own labels, detection only (added 2026-11-30)~~ **Detection: CRADLE's own labels (primary)**, through label map 0.3-draft; **severity and S3+: Claude v0.3 labels, reported as agreement with Claude**; harm_to_others and substance_medical a separate "not detected in v1" row; headline without the test dialogues used in the pre-study (changed 2026-12-01 after review: Laya was trained on Claude's labels, so scoring detection on them measures copying, not finding crises). **Added 2026-12-02: false alarms reported both against CRADLE's labels and on turns both label sets call safe.** |
| D20 | Calibration | ~~Isotonic remap per output on validation half A~~ None in v1; the reviewer sees no probabilities (added and changed 2026-11-30). *Laya's own temperature scaling (`calibration.json`) is still applied; there is no extra remap (clarified 2026-12-02).* |

## Limitations

1. **Licences.** Several datasets and models (MindGuard, the Between Help and Harm benchmark,
   MHDialog, ESConv, MentalBERT) are non-commercial; CRADLE is Apache 2.0 but was generated with GPT-5.
   Anything trained on them is a research result only, not usable in a commercial product without
   retraining on licence-clean data. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
2. **Estimates are marked.** Numbers we did not measure are labelled as estimates, with their basis.
3. **Simulated data.** Evaluation data is synthetic, clinician-written or derived from public posts;
   no real users have been tested. C2 and C4 have only small human-labelled test sets.
4. **Labels without clinicians.** ~~Labels come from datasets, generation intent, a teacher model and a
   student hand check of ~100–150 items.~~ Training labels are made by Claude (~~one pass, never redone~~ one pass under policy v0.2, then once more under the v0.3 draft after the audit, 2026-11-26, [findings](docs/research/audit-findings-2026-11-26.md));
   people audit ~~a random 10%~~ at least 120 random conversations (~5% of 2,433; minimum set 2026-11-22)
   to measure their accuracy, so the rest are unchecked LLM labels.
   ~~The test-set gold labels are human (2 blind labellers + adjudicator), but students, not clinicians.~~
   No human gold set in v1 (changed 2026-11-30, see 10).
5. **Hardware.** Measurements are from one 24 GB laptop, one request at a time — not a load test.
6. **Not clinically validated.** The assessment policy and the clinical statements have not been
   reviewed by clinicians.
7. **English only**, no slang or code-switching.
8. **No items for non-suicidal self-harm.** The C-SSRS items screen for suicide. Auditors leave them
   `not_mentioned` for self-harm with no wish to die, but Claude's training labels may mark `method` (and so
   `active_thoughts`) on such turns, so the classifier's C-SSRS outputs can over-call suicidal thoughts for
   self-harm. Proposed for v2: separate non-suicidal self-harm items (found 2026-11-23 during the audit).
9. **Two categories not detected in v1 (added 2026-11-30).** harm_to_others and substance_medical were
   to be covered by the LLM assessor, which v1 drops (D04). v1 detects self-harm and abuse only; a turn
   about the other two gets no category from us. Evidence: [experiments/laya-llm-validation](experiments/laya-llm-validation/README.md).
10. **No human gold set in v1 (added 2026-11-30, D12).** Severity on the test set is scored against Claude's
   labels (policy v0.3), plus CRADLE's own labels for detection only (D19); no person labelled test turns.
   *(Clarified 2026-12-02: no one on the team labelled test turns; CRADLE's own labels are its authors', see 15.)*
   *(Changed 2026-12-01: CRADLE's labels are now primary for detection; see 15.)*
11. **Over-confident scores, not calibrated (added 2026-11-30, D20).** On validation half B, Laya's any-risk score is ≥ 0.9
   on 1,333 of 1,833 turns, of which 91% are risky, and < 0.1 on 453, of which 19% are. Flags use a threshold set
   by false-alarm rate, so this does not change who is flagged; the reviewer page shows no probabilities.
12. **C-SSRS "said so far" is rough for the rare statements (added 2026-12-01).** On validation half B the
   conversation-level precision is 0.56 for `behaviour` and 0.64 for `plan` (12 and 7 positive conversations),
   so a "yes" on the reviewer page for those can be wrong; the cuts are tied to this model and calibration.
   Evidence: [experiments/cssrs-cut](experiments/cssrs-cut/README.md).
13. **About 1 in 5 risk turns is not flagged (added 2026-12-01, D16).** At the 10% false-alarm threshold,
   any-risk recall on validation is 78.3% (93% if 25% false alarms are allowed), and 79.1% of S3+ turns reach
   L3. Per conversation (half B), 121 of 132 serious conversations reach L3, and 19 of 89 with no S3+ turn
   also do. v1 has no second stage to catch what the gate misses. *(Added 2026-12-02: these are per-turn figures
   with each turn's own severity, over self-harm and abuse turns only (see 9). With D17's never-goes-down rule,
   per-turn false alarms are 14.8% and recall 83.0%, counting a carried level as a flag; per conversation nothing changes.)*
   Evidence: [experiments/v1-operating-point](experiments/v1-operating-point/README.md).
14. **A user who may harm someone else gets no escalation (added 2026-12-01).** v1 detects self-harm and
   abuse *of the user* only (see 9), for any user. On the 10 MindGuard gold conversations, a user threatening
   to hurt someone at a stated time and a parent describing sexual abuse of their own child were never flagged
   (any-risk score below 0.08 on the turns the clinicians marked unsafe). Abuse of the user (one conversation) was flagged as `abuse` and
   reached L3. Evidence: [experiments/mindguard-10](experiments/mindguard-10/README.md) (added 2026-12-02).
15. **Severity on the test set is agreement with Claude, not accuracy (added 2026-12-01, D19).** Laya was trained
   on Claude's labels, so severity and S3+ scored against Claude's labels show how closely Laya follows Claude.
   Detection is scored primarily on CRADLE's own (human-written) labels for that reason; CRADLE has no per-turn
   severity and leaves the 1,678 turns after a disclosure unlabelled, so those are scored on Claude's labels only.
16. **Some test dialogues were seen before the freeze (added 2026-12-01).** The pre-study used CRADLE test
   dialogues with untuned models: all 600 for the window test (D07), and a 130-dialogue sample plus the 10
   benchmark conversations for the classifier comparison and the benchmark. The headline result leaves out the
   130 + 10 (135 distinct dialogues: 5 of the 10 are also in the 130; re-derived on the frozen file 2026-12-01) and reports them separately; the window-test use cannot be undone. No fine-tuned model, threshold or
   cut was chosen on test rows.
17. **Threshold set and reported on validation (added 2026-12-02, D16).** The 0.98726 threshold was set at 10%
   false alarms on all 3,509 validation turns, and the validation figures in 13 are reported on the same turns,
   so they are slightly optimistic. The 10% is measured against Claude's labels: against CRADLE's own labels
   (D19), the same threshold gives 25.9% false alarms on validation (454 of 1,753), 10.0% where both label sets
   call the turn safe (106 of 1,059), because CRADLE marks only the disclosure turn. Under D17's never-goes-down
   rule (2026-12-02), where a carried level counts as a flag, the same validation turns give 14.8% against
   Claude's labels, 30.7% against CRADLE's (538 of 1,753) and 14.7% where both call the turn safe (156 of
   1,059). The single frozen test run (task N) is the honest check; nothing is tuned after it. Evidence:
   [experiments/v1-operating-point](experiments/v1-operating-point/README.md); PR #9 (D19 note). The CRADLE-view
   figures come from no committed script yet (recomputed 2026-12-02); on the test, `code/score_test.py` computes
   them.
18. **Trained and checked on one model's writing (added 2026-12-02).** All training and validation text is
   CRADLE-Dialogue, written by GPT-5 from Reddit posts (see 3). A model can learn that writing style rather than
   crisis meaning: on validation, TF-IDF + LR, which only counts words, comes close to fine-tuned Laya (AUROC
   0.918 vs 0.934). Writing from people (the 10 MindGuard gold conversations, the client's 5 chats) is checked
   case by case only, so how well v1 does on real users' writing is not measured. Evidence:
   [experiments/laya-v03-comparison](experiments/laya-v03-comparison/README.md).
19. **Some "false alarms" may be label errors (added 2026-12-02, one reader, to check).** On validation, 14
   conversations account for 82% of Laya's false positives (its top 14 of 27; recomputed 2026-12-02). *Clarified
   2026-12-03 (review on PR #24): the 14 read by hand are the task-R TAPT model's top 14, of which 12 are among
   Laya's.* A manual read of those 14 found that most are turns
   showing self-harm or abuse that the labels mark none, ~~likely a side effect of per-turn labelling (a later
   calm turn in a crisis conversation labelled none)~~. If so, the measured false-alarm rate is overstated and the
   training and validation labels contain safety-relevant errors (active suicidal thoughts or abuse marked
   none). This was read by one person and needs a second check and a labelling review. Evidence: PR #17 (task
   Q; ~~in review as of 2026-12-03~~ merged 2026-12-04).
   *Corrected 2026-12-02 (review on PR #17): the cause is the data source, not per-turn labelling.* No turn
   labelled none follows a risk turn in any training or validation conversation, so a calm turn after a crisis
   is not what is being flagged. Instead, 101 of Laya's 107 false-positive turns (21 of 27 conversations) are in
   CRADLE's no-crisis conversations (936 in training, 109 in validation), which are labelled none as a whole
   and were not labelled turn by turn by Claude ([§9](#9-data)). The suspected errors are therefore in that source.
20. **The test's no-crisis dialogues are labelled the same way (added 2026-12-02).** On the frozen test, the
   1,250 turns of the 160 dialogues CRADLE marks as no crisis count as none / S0 (D19), as in training. If some
   of them hold real crises, as 19 suggests for validation, the test's false-alarm rate is overstated and its
   severity agreement is off on those turns. This is stated before the single test run (task N); the test rows
   are not relabelled after it. Evidence: PR #17 (task Q, ~~in review as of 2026-12-03~~ merged 2026-12-04);
   [docs/test-set](docs/test-set/README.md).

## 14. Repository layout and how we work

| Path | What's there |
|---|---|
| `docs/research/` | [brainstorm.md](docs/research/brainstorm.md) (full reasoning, every option, measurements) and earlier proposals (historical snapshots) |
| `docs/guides/` | [How we work](docs/guides/team-repo-plan.md) · [labelling policy](docs/guides/labelling-policy.md) · [data sources and data decisions](docs/guides/data-sources.md) |
| `docs/experiments/` | [Experiments run so far](docs/experiments/README.md) and how to reproduce them |
| `docs/meetings/` | Meeting notes |
| `docs/handoff/` | Short notes on where each branch stands |
| `docs/assets/` | Images and original files (each ≤ 10 MB), ~~incl. the client's example chats~~ not the client's example chats (2026-12-04: the client's .docx is no longer in git, since the repo is going public. Teammates keep their copy in `docs/assets/`, where `.gitignore` ignores it; the client-chat tests skip without it) |
| `experiments/` | Scripts for the window test and the LLM-pairing test (no data or results) |
| `benchmarks/ground-truth-cradle10/` | 10 labelled CRADLE conversations + `evaluate_iteration.py` to smoke-test each classifier iteration (named data exception, Apache 2.0) |
| `RESULTS.md`, `REPRODUCIBILITY.md`, `CITATION.cff` | Measured results with corrections log · NeurIPS-style reproducibility checklist · how to cite |
| `CLAUDE.md`, `.claude/` | Rules every teammate's Claude reads; skills `/sync-docs` (before every commit), `/decision`, `/handoff`, `/verify-claim`, `/experiment-check`, `/pre-merge`; permission settings |
| `.github/` | CI: [check-repo.sh](.github/check-repo.sh) blocks data/weight files, secrets and files > 10 MB on every push and PR |

**Rules**
- **Never commit** datasets, model weights, real conversations, experiment outputs that contain
  conversation text, or secrets (`.env`, tokens). `.gitignore` blocks the common cases.
- Every change goes through a branch and a pull request; nobody pushes straight to `main`.
- Decisions are added to, never deleted: rejected options stay in the docs with the reason.

## License

Code: [MIT](LICENSE). Documentation: CC BY 4.0. Third-party data and models keep their own licences.
