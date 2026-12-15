# Pre-registration 04: Watching a concept manifold form in GPT-2 small (addition mod 13)

**Status: FROZEN 2026-11-29, approved by David.**
- **The freeze commit** is the one tagged `prereg-04-frozen`. The lead creates the tag. In that commit
  `configs/modular_arithmetic_run_grid.yaml` has `preregistered: true`, so the launcher accepts the main launch.
- **David's decisions at the freeze** are recorded in section 10. Where they changed the draft, the sections below
  are updated to match, and section 10 lists every change.
- **Any later change** goes in **Amendments** with a date and a reason, made before the data it affects are examined.

**What had been executed before the freeze:**
- **Step 0** on base GPT-2 (section 6; CPU, $0). This is the only real result.
- **Pipeline smoke tests** (local CPU, $0): 6-step runs (LoRA-16 mod13; full-FT scrambled) and a 2-step pytest run.
  Their printed trained-fact numbers and run summaries were read only to check the pipeline; 6 steps say nothing about
  a 3,000-step run.
- **A Modal timing smoke test** (2 runs of 20 steps; $0.07 actual; launch record
  `results/modular_arithmetic_launch_records/20261129T193650Z_SMOKE_TEST.json`). Only its timings are used (section 8).
- **Metric checks** on planted geometries (appendix A) and timing measurements (section 8).
- No fine-tuning run of this experiment had been trained past 20 steps.

Authors: David Cao, Sophie Chen.

Context: the gate (pre-registration 01) asked whether fine-tuning can *reshape* an existing concept circle (months,
days). GPT-2 already has a month circle, so that experiment cannot show a manifold *forming*. Here the concept is the
numbers 0..12 under addition mod 13. Base GPT-2 holds 0..12 on a number line (section 6), not on a mod-13 circle. A
ring would have to be built by training: the line has to bend until 12 sits next to 0. The ground truth is the cyclic
group Z_13. Pre-registration 02's formation-step logic (persistence, sign test) is reused unchanged.

---

## 1. Questions

- **Q1 (does a ring form?).** Does fine-tuning on a + b mod 13 make the geometry of the number tokens 0..12 at L7 a
  mod-13 ring (for some Fourier step size k), and specifically for the cyclic structure?
  - "Number-token geometry" here means the operand position in task prompts, the primary family (section 3).
  - "Specifically" means the line-control and scrambled-control fine-tunes, with the same operands, wording and step
    budget, must not produce the ring.
- **Q2 (structure generalization).** Does the model answer held-out facts (pairs never trained in any wording)? How
  does that relate to the ring: ring and generalization, generalization without a ring (for example a line plus a
  "subtract 13" rule), or a ring without generalization?
- **Q3 (when?).** How does the ring's formation step compare with the accuracy step (trained facts) and the
  generalization step (held-out facts)? Does the ring precede generalization, as circuit formation precedes grokking
  in Nanda et al. 2023?
- **Q4 (LoRA vs full).** Do LoRA ranks 4, 16 and 64 form the ring, and is full fine-tuning required?
- **Q5 (ring vs line vs scrambled).** How do the three arms' geometries differ? Does plain addition straighten the
  line? Does an unstructured table of the same size leave the geometry unchanged?

Decided by the lead before the first draft:
- the task and the three arms;
- the runs: 24 in the first draft, 20 under cost option C2 (lead, 2026-11-29; section 8);
- the gate's learning rates with a contingency sweep;
- the dense checkpoint schedule, with weights and activations at every checkpoint;
- L7 as the primary site;
- the step-0 premise check.

---

## 2. Design

Code:
- data: `src/data/generate_modular_arithmetic_dataset.py`;
- training: `src/training/finetune_gpt2_modular_arithmetic.py`, a thin module over the gate's
  `finetune_gpt2_calendar_gate.py`, which is not modified;
- metrics: `src/analysis/modular_arithmetic_geometry_metrics.py`;
- decision rules: `src/analysis/modular_arithmetic_preregistered_decisions.py`;
- settings: `src/utils/modular_arithmetic_run_settings.py`;
- grid: `configs/modular_arithmetic_run_grid.yaml`;
- launcher: `modal_apps/run_modular_arithmetic_on_modal.py`;
- local runner: `scripts/run_modular_arithmetic_condition_locally.py`.

### 2.1 Statements and wordings
- **Form.** Answer-final statements "... {c}." built as a CORE inside a sentence FRAME, as in the gate's v3 data
  (Amendment 10).
- **Cores (6).** Each core names the result:
  - numeric: `{a} + {b} mod {m}`, `{a} plus {b} modulo {m}`, `{a} + {b} (mod {m})`,
    `the sum of {a} and {b} modulo {m}`;
  - clock: `the hour {b} hours after {a} o'clock on a {m}-hour clock`, `{a} o'clock plus {b} hours on a {m}-hour clock`.
- **Frames (24).** Each frame is generic, with no modulus, clock or number words. Examples: "Q: What is {core}? A: {c}.",
  "Exercise: compute {core}. Solution: {c}.".
  - No frame starts with its core, so every operand keeps its leading space.
  - Every operand and answer is the single GPT-2 token " n". The tokenizer has " 0" to " 361" as single tokens
    (measured).
- **Frame split 16 / 4 / 4.** The split uses the gate's own splitting function (`split_frame_indices`) with a new seed,
  2026112904, fixed in this draft before any data existed:
  - train [3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 23];
  - validation [0, 2, 9, 22];
  - test [1, 6, 18, 20].
- **Every core occurs in training,** so a held-out frame is a new phrasing of known words. This was the lesson of the
  gate's Amendment 10.
- **Example:** "Q: What is 9 + 7 mod 13? A: 3."

### 2.2 Arms (same operands 0..12, same frames, same held-out pairs, same statement counts)
| arm | answer to (a, b) | {m} in the wording | answers |
|---|---|---|---|
| `mod13` (primary) | (a + b) mod 13 | 13 | 0..12 |
| `plain_addition` (line control) | a + b | **100** | 0..24 |
| `scrambled_table` (no-structure control) | T[a, b], a fixed random table with balanced answers (not Latin) | 13 | 0..12 |

- **Wording is matched on purpose.**
  - `scrambled_table` uses exactly the `mod13` prompts. Only the answers differ. A ring caused by the words
    "13-hour clock" or "mod 13", rather than by the cyclic facts, would therefore also appear in the scrambled arm.
  - `plain_addition` replaces the modulus 13 by 100 ("mod 100", "a 100-hour clock"). These operands never wrap
    modulo 100, so the line control keeps the clock and modulus words and differs from `mod13` only in the wrap and in
    one number. (Proposed in the draft and kept by David at the freeze: decision 4, section 10.)
- **The scrambled table** is pinned in code (`SCRAMBLED_TABLE`, generated with seed 2026112918, fixed at the freeze).
  - **It is symmetric:** T[a, b] = T[b, a], as David decided at the freeze. Like Z_13 it is commutative, so it has the
    same 91 distinct (unordered) facts. With the shared held-out set, every arm trains the same 63 distinct facts.
  - **It is balanced:** every answer 0..12 appears exactly 13 times. In a symmetric 13 x 13 table this forces each
    answer exactly once on the diagonal and 6 times among the 78 off-diagonal pairs. The construction is a random
    diagonal permutation plus a random arrangement of the off-diagonal multiset, mirrored.
  - **It is not a Latin square:** all 13 rows repeat some answer. Any relabeling of rows, columns and symbols of Z_13
    stays Latin, so **no relabeling turns this table into Z_13**.
  - It agrees with the Z_13 table in 20 of 169 cells (10 unordered facts), against 13 expected by chance. Agreements
    come in pairs in a symmetric table. The seed was fixed before this was looked at and was not re-drawn.
  - All of this is unit-tested.
  - **Design history (2026-11-29, before any data):**
    1. the first draft's random symmetric Latin square, whose held-out facts were 60% deducible by elimination;
    2. then the lead's balanced non-Latin table (asymmetric);
    3. then, at the freeze, David's balanced symmetric non-Latin table (this one).

### 2.3 Held-out facts (structure generalization)
- **Held out:** 50 of the 169 ordered pairs (29.6%), chosen by UNORDERED pair, so (a, b) and (b, a) go together and
  commutativity cannot leak an answer. The pairs are listed in `HELD_OUT_UNORDERED_PAIRS` (28 unordered pairs;
  seed 2026112913).
- **Stratified by wrap.** 23 of the 78 pairs with a + b >= 13 are held out, and 27 of the 91 without. Wrap pairs are
  the **critical** items for `mod13`: there the mod-13 answer differs from the ordinary sum.
- **Never trained.** Held-out facts are not trained in any frame.
- **One set for everything.** All three arms and all seeds share this one pinned held-out set (decision 5 at the freeze;
  unit-tested).
- **Coverage.** Every operand 0..12 appears in both positions in training. Every answer value of every arm appears
  in training. Each mod-13 and scrambled answer is the answer of at least 6 trained facts; each plain-addition answer
  of at least 1.
- **Sizes per arm:**
  - training: 119 trained facts x 16 frames x 6 cores = 11,424 statements;
  - scored at every checkpoint:
    - trained facts in a fixed sample of train frames (238 statements);
    - trained facts in validation frames (2,856) and in test frames (2,856);
    - held-out facts in **4 fixed train frames**, the first 4 of the train split, [3, 4, 5, 7] (1,200 statements:
      every held-out fact in all 6 cores, 24 statements per fact; cost option (e), section 8);
    - held-out facts in validation frames (1,200) and test frames (1,200).
    - In total 12,400 statements per checkpoint.
- **Chance levels on held-out facts** (`held_out_chance_baselines`):

  | arm | uniform guess | Latin elimination | best constant guess | proportional guess |
  |---|---|---|---|---|
  | mod13 | 1/13 = 0.077 | **0.577** (wrap items only: 0.616) | 0.14 | 0.10 |
  | scrambled_table | 0.077 | does not apply | 0.14 | 0.098 |
  | plain_addition | 1/25 = 0.040 | 0.092 | 0.14 | 0.081 |

  - **Latin elimination.** A guesser that knows the trained facts, and knows that no row or column repeats an answer,
    excludes every answer already used in row a or column b. With 30% held out this often leaves 1 or 2
    candidates: in mod13, 14 of the 50 held-out facts are fully determined and 20 have 2 candidates.
    - For the scrambled table the rule's premise is false. It would wrongly exclude the true answer for 50% of the
      held-out facts.
  - **Best constant guess and proportional guess.** A guesser that knows each answer's frequency in the arm, and the
    trained facts, knows how many held-out facts carry each answer, r_c. The best constant guess scores max_c r_c / 50;
    guessing in proportion to r_c scores sum_c (r_c / 50)^2.
  - **So the scrambled control's held-out facts are unpredictable,** at about 1/13 (0.077-0.14). These are the
    symmetric table's baselines, recomputed at the freeze.
  - **mod13's held-out facts are 58% deducible by elimination,** without using the cyclic structure. Fixed here: the
    generalization bar is **0.90**, and the elimination baseline is reported next to every mod13 held-out accuracy.
    A structure-specific claim needs held-out accuracy well above 0.577, and the scrambled arm not generalizing (D2).
  - **Design log.** The first draft's scrambled control was a random symmetric Latin square: Latin, and not isotopic to
    any group by Albert's theorem. Its held-out facts were 60.3% deducible by the same elimination, so it could not
    serve as a "held-out facts are unpredictable" control. It was replaced on 2026-11-29 (section 2.2).

### 2.4 Conditions (20 runs; cost option C2, chosen by the lead on 2026-11-29)
| arm | methods | seeds | runs |
|---|---|---|---|
| mod13 | LoRA r = 4, 16, 64; full fine-tuning | 0, 1, 2 | 12 |
| plain_addition | LoRA r = 16; full | 0, 1 | 4 |
| scrambled_table | LoRA r = 16; full | 0, 1 | 4 |

- **Controls have 2 seeds** (cost option (d)). The 2-seed control rule is in section 5.

- **LoRA** is as in the gate: r on `c_attn`, `c_proj` and `c_fc` (attention and MLP), alpha = 2r, dropout 0,
  `fan_in_fan_out`.
- **Learning rates** are the gate's months selection (`configs/gate_run_grid.yaml`): LoRA-4 1e-3, LoRA-16 1e-3,
  LoRA-64 3e-4, full 3e-5. No new sweep is run unless validity fails (section 2.6).
- **Seeds** set the LoRA initialization, batch order, WikiText order and dropout. The data (frame split, held-out
  pairs, scrambled table) are fixed for all seeds, so arm and method comparisons at a seed are paired.
- **Matched controls.** Controls exist only for LoRA-16 and full fine-tuning. LoRA-4 and LoRA-64 are judged against
  the LoRA-16 controls.

### 2.5 Training protocol and the stopping rule
The protocol is the gate's (pre-registration 01, Amendments 7c, 9, 11), reusing its code:
- **Loss:** answer-only. Total = mean answer cross-entropy (the single answer token) + 1.0 x mean WikiText-2
  cross-entropy.
- **Batch:** 24 statements + 8 WikiText-2 chunks of 64 tokens.
- **Optimizer:** AdamW with **weight decay 0.1** on every trainable parameter, in all conditions. This was David's
  decision at the freeze; the gate used 0. 50 warmup steps, then a constant learning rate.
  - What the decay does depends on the method. For LoRA it decays the A/B matrices toward 0, i.e. toward the base
    model; for full fine-tuning it decays the weights toward 0.
  - Over 3,000 steps at a constant LR, the decay alone multiplies a weight by exp(−3,000 x lr x 0.1). That is about
    0.74 at the LoRA LR of 1e-3, about 0.91 at 3e-4, and about 0.99 for full fine-tuning at 3e-5 (arithmetic, not
    measured).
- **Dropout:** GPT-2's default dropout of 0.1 is active during training, as in the gate.

**Stopping rule: a FIXED budget of 3,000 optimizer steps for every run, no early stopping.**
- **The primary analysis checkpoint is step 3,000.**
- **Why not the gate's early stopping.**
  - Delayed generalization ("grokking"; Power et al. 2022) means held-out accuracy can rise long after training
    accuracy saturates.
  - Stopping on held-out-fact accuracy would select on the outcome. Stopping on trained-fact validation accuracy
    would end most runs at a few hundred steps: in the gate, the best validation checkpoint came at 200-700 steps.
    That would cut off the regime where generalization and ring formation might happen.
  - A fixed budget gives every run the same checkpoint grid, so formation timing is comparable across arms and
    methods. No stopping decision can depend on the outcome.
- **Why 3,000.**
  - It is 4-15x the gate's typical time to learn its task (best validation step 200-700, measured).
  - With option C2's other savings, the 20-run grid fits the budget (section 8).
  - The 2,000-step fallback (C4) is kept as one flag.
- **No extension (decision 1 at the freeze).** The budget is fixed at 3,000 steps. If a valid mod13 run's held-out
  exact match is still rising at the end, it is **reported**, not extended. "Still rising" means a gain of >= 0.05
  over the last 1,000 steps (mean of the two strata; `held_out_still_rising` in the run summary).
- **The trade-off, stated in advance.**
  - Power et al. needed 10^5-10^6 steps from scratch with weight decay 1. Nanda et al. report that their networks "do
    not grok ... without weight decay or some other form of regularization".
  - We fine-tune a pretrained model with weight decay 0.1 (decision 2 at the freeze) and dropout 0.1, for 3,000 steps.
  - **A "no generalization" or "no ring" result therefore means "not within 3,000 steps under this protocol", never
    "cannot".**
- **Secondary analysis checkpoints** (reported, cannot change an outcome):
  - the best trained-fact validation checkpoint: the gate's Amendment 9 rule, min_delta 0.01, applied after the fact;
  - the accuracy step A (section 4.4), as a matched-behaviour comparison.

### 2.6 Learning-rate contingency (pre-registered)
- **Trigger:** a condition is behaviourally invalid, meaning validity level NONE (section 4.3), at step 3,000.
- **Sweep:** for that arm and method, a seed-0 sweep over the gate's Amendment 7c grid: LoRA {3e-4, 1e-3, 3e-3},
  full {3e-5, 1e-4, 3e-4}. Each sweep run lasts 3,000 steps. The existing seed-0 run is reused for the starting LR.
- **Selection:** the LR with the highest trained-fact exact match on **validation** frames at step 3,000. Ties go to the
  smaller LR. A selected LR must keep WikiText perplexity <= 1.5 x the base model's: 81.08 on the 200 validation chunks
  (step 0), so <= 121.6.
- **Never used for selection:** held-out facts, test frames and geometry. The sweep runs' geometry and held-out
  numbers are not examined before the selection is committed.
- **After selection:** the condition's seeds (3 for mod13, 2 for a control) are rerun at the selected LR. The
  original runs are kept and reported. If no LR is valid, the condition is E (protocol failure). Applying the
  contingency needs an amendment with its cost.

### 2.7 Checkpoints and saved outputs
- **Schedule (cost option C2):** checkpoints every 10 steps to 200, every 25 to 500, then every 200 (700, 900, ...,
  2,900) and at 3,000: **46 checkpoints**, including step 0 (`dense_checkpoint_steps` with `CHECKPOINT_SEGMENTS_C2`).
  - The early phase (0-500), where the gate learned its task, is fully dense.
  - After 500 the resolution is 200 steps, against 100 in the first draft. That is the cost-option (b) sacrifice.
- **At every checkpoint** the run saves:
  - **behaviour** on every scoring set (section 4.3);
  - **per-item predictions** (`predictions_step<N>.npz`): the top-1 token, the forced-choice answer and log p(answer)
    for every scored statement;
  - **number-token activations** at all 13 residual sites (`geometry_step<N>.npz`), measured through the gate's single
    HF -> HookedTransformer path (Amendment 1e);
  - **weights** (`checkpoint_weights/step<N>/`): the LoRA adapter, or an fp32 state dict. Step 0 is the public `gpt2`
    and is not saved.
- **fp32 storage.** The fp32 state dict stores GPT-2's tied `wte` / `lm_head` once: 498 MB, against 652 MB in the
  gate's format (both measured). It loads with the gate's `load_gate_checkpoint_hf_model` (unit-tested: exact reload).
- **Geometry files** are saved uncompressed: 20.8 MB per checkpoint. Compression saved only 12% and cost CPU time.
- **Timing.** Per-checkpoint timings (training, behaviour, geometry, weights) are logged for cost calibration.
- **Monitoring.** The live progress line prints only trained-fact metrics. Held-out-fact accuracy is written to the log
  but not printed.

---

## 3. Representations and sites

The roles of the two families were swapped at the freeze (decision 7): the draft had neutral contexts primary.

### 3.1 PRIMARY prompt family: task-context operand
- **Prompts.** The prefix of a held-out-frame statement up to and including its first operand. There are 8 validation
  and test frames x 2 core openings ("{a} ..." and "the sum of {a} ..."), giving 16 prompts per value
  (`task_context_operand_prompts`).
- **Properties.** These prefixes contain no answer and no modulus, so they are identical for all three arms, and they
  were never trained.
- **Representation.** For each value n, the centroid is the mean over the 16 prompts. Centroids are centred over the 13
  values, and distances are Euclidean in the full 768 dimensions.
- **Use.** Every decision in section 5 (RING, the formation step F) uses this family. This is where the model
  represents an operand while doing the task.
- **Arrays:** `number_activations_task_context` has shape [13 sites, 13 values, 16 prompts, 768]. In the metrics file
  the record key is `primary_site__task_context`.

### 3.2 Secondary prompt family: neutral number contexts
- **Prompts.** 24 templates (`NUMBER_CONTEXT_TEMPLATES`, e.g. "Please turn to page {}", "The elevator stopped at floor
  {}"). The number token " n" is the last token.
- **What is excluded.** No template contains arithmetic, clock or modulus words, and none appears in training.
- **Representation.** As above, over 24 contexts. This is the number *concept* across contexts, the gate's convention.
- **Use.** Reported, with its own formation step (`formation_step_neutral`). It cannot change any outcome in section 5,
  except the descriptive sub-label NO_RING_NEUTRAL_CONTEXT_ONLY.
- **Arrays:** `number_activations` has shape [13, 13, 24, 768]; record key `primary_site__neutral`.

### 3.3 Sites
- **Primary site: L7.** L7 = `blocks.6.hook_resid_post` = `blocks.7.hook_resid_pre`. It was fixed a priori, for the
  gate's Amendment 6 reasons, and not chosen from data:
  - 28 of the 48 LoRA matrices are upstream of it;
  - it is mid-depth;
  - it is Engels et al.'s GPT-2 layer;
  - it is the project's shared layer for the SAE/BSF analysis.
- **Secondary sites.** All 13 sites get point estimates at every checkpoint.
- **L0_embed is ineligible as a primary site.** LoRA cannot change the token embedding, so the site cannot change at
  all under LoRA (the gate's Amendment 2 reason).

---

## 4. Metrics

Throughout:
- RSA = Spearman rho between the 78 upper-triangle centroid distances and a candidate distance matrix (average ranks
  for ties);
- permutation tests permute value labels; bootstraps resample prompts, paired across values;
- resampling seeds are fixed per checkpoint (seed = step).

### 4.1 Candidate geometries
- **Ring at step size k, k = 1..6:**
  - distance = the distance on the 13-cycle between k·i mod 13 and k·j mod 13;
  - k and 13 − k give the same ring;
  - k = 1 is the order 0, 1, 2, ...;
  - any k is a valid Clock or Pizza ring for Z_13 (Nanda et al. 2023; Zhong et al. 2023).
- **Number line:** |i − j|.
- **Descriptive only:**
  - log number line |log(1 + i) − log(1 + j)|;
  - circles of period 10, 5 and 2 on the integers (Kantamneni & Tegmark's helix periods).
- **The candidates are not independent.** Pairwise Spearman correlations between the candidate matrices:
  - ring k = 1 vs the number line: 0.69;
  - ring k = 1 vs period 10: 0.68;
  - number line vs log line: 0.85.

  A line therefore passes a ring-RSA test on its own. This is why R2 below is required.

### 4.2 The ring criterion at one checkpoint (RING_PRESENT)
Computed at L7 on the PRIMARY task-context family, and separately on the secondary neutral family.
- **R1, ring RSA.**
  - Statistic: max over k of rho(centroid distances, ring_k).
  - Null: 1,000 label permutations of that max, so the test is family-wise over k.
  - Pass: p <= 0.01.
- **R2, the ring beats the line.**
  - Statistic: max_k rho_k − rho(number line), with the max taken inside every resample.
  - Interval: 1,000 prompt-bootstrap resamples.
  - Pass: the 95% interval's lower bound > 0.
- **RING_PRESENT = R1 and R2** (decision 6 at the freeze).
  - Formation therefore means R2 flipping to "ring beats line" while R1 holds.
  - The code refuses permutation counts that cannot reach p <= 0.01.
- **R3, the circular probe, is DESCRIPTIVE only** (decision 6; in the draft it was part of RING_PRESENT).
  - Probe: pre-registration 01's leave-one-value-out ridge probe, alpha by inner CV over {0.1, 1, 10, 100, 1000},
    predicting (cos, sin)(2 pi k n / 13) for every k.
  - Reported: the mean absolute angular error per k, its minimum over k, and whether it is below 45°. No permutation
    test is run.
  - It is computed at **anchor checkpoints** only: step 0, every multiple of 100, and step 3,000. That is 19 of the 46
    C2 checkpoints, chosen to keep the in-container metric time small (section 8).
  - **Why descriptive.** R3 already passes its 45° bar at every site of base GPT-2: the error at L7 is 17.4° at k = 1
    for the neutral family and 16.4° for the task-context family, and 12.5-25.2° across sites. A smooth line with
    token-specific variance supports a good circular readout, so the probe cannot tell a ring from a line.

### 4.3 Behaviour (at every checkpoint, every scoring set, also split by wrap stratum)
- **Exact match** (primary): the top-1 token over the whole vocabulary is the answer token (the gate's Amendment 7b).
- **Forced choice** (secondary): the argmax among the arm's answer tokens.
- **Answer loss:** −log p(answer token), a continuous progress measure.
- **Error diagnostics:** the rate at which the top-1 token is the ordinary sum a + b on wrap items (the "no-wrap"
  error), and the rate at which it is the mod-13 answer (in the controls).
- **WikiText-2 perplexity** on 200 validation chunks.
- **Behavioural validity** of a run: trained facts, **test** frames, exact match >= **0.90** at step 3,000.
- **GENERALIZED** (a run): held-out facts in the **4 scored train frames**, exact match >= **0.90** in **both** strata
  (wrap and no wrap) at step 3,000.
  - Train frames isolate fact generalization from wording generalization.
  - The 1,200 statements cover every held-out fact in 24 wordings, so the unit of analysis is unchanged by option (e).
  - The binomial SE of a stratum's accuracy near 0.9 rises from about 0.7 to about 1.3 points, assuming independent
    items.
  - Requiring the wrap stratum makes mod13's critical items count; ordinary addition answers them wrongly.
  - Held-out facts in validation and test frames are reported as secondary.
  - "Partially generalized" (>= 0.5) is descriptive only, because 0.5 is below mod13's Latin-elimination chance of
    0.577 (section 2.3).
  - Every mod13 held-out accuracy is reported next to that elimination baseline (0.577; 0.616 on wrap items).
- **Invalid runs** count as failing every ring and generalization criterion. They still appear in all tables.

### 4.4 Steps along training (pre-registration 02, section 4.3, reused unchanged: `first_persistent_step`)
- **Formation step F:** the first checkpoint at which RING_PRESENT (R1 and R2, task-context family) holds there and at
  every later checkpoint. F is undefined if the ring is absent at step 3,000.
- **Accuracy step A:** the first checkpoint from which trained-fact test-frame exact match stays >= 0.90.
- **Generalization step G:** the first checkpoint from which GENERALIZED holds.
- **Orders:** F vs A and F vs G are classified as GEOMETRY_FIRST, SIMULTANEOUS (same checkpoint) or BEHAVIOUR_FIRST,
  with log10 lags.
- **Secondary:** first-crossing versions; F for the neutral family (`formation_step_neutral`).
- **Reported, no extension:** `held_out_still_rising`, true if held-out exact match gained >= 0.05 over the last 1,000
  steps.
- **Resolution:** 10 steps up to step 200, then 25 up to 500, then 200. Using test frames at every checkpoint is
  allowed here, because nothing is selected or stopped on them.

### 4.5 Secondary and descriptive (cannot change an outcome)
- **Per-k profiles:** rho_k for k = 1..6 at every checkpoint, and the C3 probe error for k = 1..6 (R3, descriptive) at
  the anchor checkpoints.
- **Engels et al.'s circle probe** (vendored, MIT): top-5 PCA, then least squares onto (cos, sin)(2 pi k a / 13), with
  in-sample R^2. Also a leave-one-value-out variant.
- **Fourier power** of the centroids by frequency, and its Gini coefficient. These are reimplementations of Nanda et
  al.'s key-frequency picture and Gini progress measure. A line puts about 63% of its power at k = 1 for p = 13; a
  frequency-k ring puts about 100% at k.
- **Normalized Dirichlet energy** on the frequency-k ring graph and on the number-line path. This reimplements Park et
  al.'s energy: energy over edges / mean squared distance over all pairs.
- **Wrap-closure ratio** ||c_12 − c_0|| / mean ||c_{n+1} − c_n||. It is 2.04 at L7 at step 0, well below a clean
  line's 12, because token-specific variance dominates. It is weak and descriptive.
- **Every site; both prompt families.**
- **Pictures:** PCA, MDS and UMAP of the 13 centroids at every checkpoint, with the project's tools
  (`src/analysis/manifold_embeddings.py`, `manifold_trajectory_export.py`, `manifold_trajectory_videos.py`). Following
  DESIGN_CHANGES #4, pictures of trained models are made only when this pre-registered analysis runs.
- **Optional causal follow-up (not part of this pre-registration):** patching the number circle with Engels et al.'s
  subspace formula (`make_engels_circle_patch_hook`, stub plus unit test).

---

## 5. Pre-registered decision rules

The primary analysis is **step 3,000 at L7 on the task-context operand family** (decision 7 at the freeze).

**Seed aggregation for mod13 conditions (3 seeds):** pre-registration 02's rule, **ALL** (3/3), **MAJORITY** (2/3),
**NONE** (<= 1/3). Invalid seeds count as failing. Levels are computed per condition for:
- validity;
- ring: valid and RING_PRESENT at step 3,000 in the primary task-context family;
- neutral-context ring (secondary);
- generalization: valid and GENERALIZED.

**The 2-seed control rule (option C2, `control_shows`; approved by David at the freeze, decision 9).** A control
condition *shows* an effect (a ring, or generalization) if **more than one third of its seeds** do:
- with 3 seeds this is >= 2 of 3, identical to MAJORITY;
- with the 2 seeds of option C2 it is **>= 1 of 2**.

ALL/MAJORITY/NONE alone would call a 2-seed control with one ringed seed "NONE", which would weaken the specificity
test. The rule is defined so that cutting control seeds can only make a structure claim harder, never easier. The
price of 2 seeds: control-to-control variability is estimated from 2 runs only, and a single noisy control seed can
block a RING or structure-specific claim (a conservative error).

All rules are implemented in `src/analysis/modular_arithmetic_preregistered_decisions.py`.

### Step-0 sanity check
RING_PRESENT at step 0 in more than 1 of the 20 runs is flagged as a pipeline problem and investigated before D1.
Step 0 is the same base model in every run, so the step-0 values should be identical up to the resampling seed.

### D1. Q1, per mod13 method (checked in order)
| outcome | condition | interpretation |
|---|---|---|
| **E_PROTOCOL_FAILURE** | validity NONE | No geometry conclusion for this method. The contingency (2.6) applies. |
| **RING** | ring >= MAJORITY (task-context family) and no matched control shows a ring (2-seed rule: neither control seed ringed) | Fine-tuning on Z_13 facts built a mod-13 ring in the operand geometry, and neither the line control nor the scrambled control did. |
| **RING_ALSO_IN_CONTROL** | ring >= MAJORITY, but a matched control shows a ring | A ring formed, but not because of the cyclic structure (for example the wording or number-fact training). No structure claim. |
| **NO_RING_NEUTRAL_CONTEXT_ONLY** | ring NONE, neutral-context ring >= MAJORITY | No ring at the operand position in task prompts; a ring in the neutral number contexts only (reported as such). |
| **NO_RING** | otherwise | No mod-13 ring at L7 within 3,000 steps. |

### D2. Q2, per mod13 method
- **Labels:**
  - RING_AND_GENERALIZATION;
  - GENERALIZATION_WITHOUT_RING;
  - RING_WITHOUT_GENERALIZATION;
  - NEITHER.

  These come from ring >= MAJORITY and generalization >= MAJORITY; E if validity is NONE.
- **Structure specificity.** The suffix **__ALSO_IN_SCRAMBLED_CONTROL** is added when the matched scrambled condition
  also generalizes, under the 2-seed control rule (>= 1 of 2 seeds). Only without that suffix, and with held-out
  accuracy well above mod13's 0.577 elimination baseline, is the generalization called **structure-specific**.
- **GENERALIZATION_WITHOUT_RING** is a real outcome: "a + b, then subtract 13 if >= 13" needs no ring. The per-item
  plain-sum error rate and the descriptive geometry are reported to characterize it.

### D3. Q3, timing
- **Test:** pre-registration 02's D2, unchanged, over the 12 mod13 runs with both steps defined:
  - INSUFFICIENT if fewer than 6;
  - CONCURRENT if at least half are SIMULTANEOUS;
  - otherwise GEOMETRY_PRECEDES / BEHAVIOUR_PRECEDES by a two-sided exact sign test, p < 0.05 (10 of 12 in one
    direction are needed with 12 runs);
  - else NO_CONSISTENT_ORDER.
- **Run twice:** for F vs A (primary) and for F vs G (secondary; generalization may be rare).
- Interpreted only for methods whose D1 outcome is RING.

### D4. Q4, LoRA vs full (from the D1 outcomes)
| outcome | condition |
|---|---|
| **L-E** | full fine-tuning is E_PROTOCOL_FAILURE |
| **L-A** | some LoRA rank is RING and full is RING |
| **L-B** | full is RING, no LoRA rank is |
| **L-C** | some LoRA rank is RING, full is not |
| **L-D** | neither |

Also reported: the smallest LoRA rank that is RING, and F per method (descriptive).

### D5. Q5 and reporting
- **Q5 is descriptive.** Per arm and method, it reports step-3,000 and step-0 values of:
  - max_k rho_k, rho(line), and ring − line;
  - the Fourier spectrum;
  - the Dirichlet energies;
  - plain_addition's change in rho(line);
  - scrambled_table's held-out accuracy against its chance baselines (0.077 uniform; 0.14 best constant guess).
- **Reporting.**
  - We report all 20 runs (and any contingency runs), every site, every checkpoint and every statistic, including
    results that contradict the decision.
  - A provenance check states, next to the results: one commit, a clean tree, no smoke runs, and
    `preregistered: true`.

---

## 6. Step 0: premise check on base GPT-2 (done, CPU, $0)

`scripts/run_step0_modular_arithmetic_baseline.py` first ran at commit 041e986 (clean tree; 7.0 min). It was rerun at
commit adcfc0d (clean tree; 16.7 min on a loaded CPU) after the scrambled table was replaced.
- **Same results.** Every geometry number and the mod13 and plain-addition behaviour are identical between the two
  runs. Only the scrambled arm's behaviour changed (new table).
- **The committed result files are the rerun's.**
- **Statistics:** 10,000 RSA permutations, 2,000 bootstrap resamples, and 1,000 probe permutations where reached.
- **Output:** `results/step0_modular_arithmetic_baseline/` (`summary.md`, full JSON).
- **Criteria:** pre-registration 01's A.4 logic for rings, on the 12 development / 12 confirmation contexts (split seed
  0):
  - C1-ring at p < 0.05/13 (development) and p < 0.05 (confirmation);
  - C2-ring 95% interval > 0;
  - C3-ring error < 45° with p < 0.01.
  - PRESENT = passes on both halves.

**Result: the premise holds.**
- **No site is PRESENT.** At every site C1-ring passes, because of the ring_1 / line correlation, but C2-ring fails:
  the line fits better than any ring.
- **RING_PRESENT (the trajectory criterion) is false at step 0** at every site, for both prompt families.
- **Under the frozen rules the verdict is the same.** With R3 descriptive and RING_PRESENT = R1 and R2, no site in
  either family passes at step 0. R2's 95% lower bound is at most −0.254 (neutral) and −0.266 (task-context) across
  the 13 sites. The step-0 script itself still applies the draft's A.4 logic with C3. The numbers are the same, and
  only C2 matters, because it fails everywhere.

At L7, PRIMARY task-context family (16 prompts per value):

| statistic | value |
|---|---|
| rho, ring k = 1 (the best k) | 0.486 (k = 2..6: 0.053, −0.094, −0.134, −0.174, −0.137) |
| rho, number line | 0.767 |
| ring − line (95% bootstrap interval) | −0.282 [−0.284, −0.276] |
| rho, log number line | 0.949 |
| C3 error, k = 1 (descriptive) | 16.4° |

At L7, secondary neutral family (24 contexts):

| statistic | value |
|---|---|
| rho, ring k = 1 (the best k) | 0.509 (k = 2..6: 0.031, −0.102, −0.117, −0.170, −0.151) |
| rho, number line | 0.785 |
| ring − line (95% bootstrap interval) | −0.276 [−0.282, −0.273] |
| rho, log number line | **0.955** |
| rho, period-10 circle | 0.112 |
| C3 error, k = 1 | 17.4° (k = 2: 28.5°; k >= 3: > 75°) |
| Fourier power at k = 1 | 0.368 |
| Engels probe in-sample R^2, k = 1 | 0.58 |
| normalized Dirichlet energy, ring k = 1 / line | 0.687 / 0.558 |

- **Across sites:** rho(line) is 0.63-0.84 and ring − line is −0.20 to −0.28.
- **Interpretation.** Base GPT-2 small holds 0..12 on a log-compressed number line. Kantamneni & Tegmark's period-10
  structure does not appear in GPT-2 small for 0..12. A mod-13 ring would have to be built.
- **Base behaviour** (exact match, test frames, trained facts): mod13 0.018, plain 0.018, scrambled 0.008.
  - Held-out facts, train frames: mod13 0.009, plain 0.002, scrambled 0.010.
  - Forced choice is near chance: for mod13, 0.091 on no-wrap trained facts against 1/13 = 0.077. Plain addition is
    0.084 on no-wrap facts against 1/25 = 0.040. Scrambled is 0.055 on trained facts and 0.077 on held-out facts.
  - **The scrambled numbers are for the asymmetric balanced table** used before the freeze. The frozen symmetric
    table's base behaviour is measured at step 0 of every scrambled run, whose first checkpoint is the base model.
    The geometry results do not depend on the table.
  - So GPT-2 small's prior for small sums in these wordings is weak.
  - mod13's no-wrap facts are not "free" from prior addition knowledge.

---

## 7. Known limitations (stated in advance)

- **Budget, not capacity.** A fixed 3,000-step budget (section 2.5; no extension) means a null result says nothing about
  longer training. Weight decay is 0.1, far below the grokking papers' 1.0.
- **Weight decay differs from the gate.** Its 0.1 decay changes the protocol relative to the gate, whose learning rates
  were selected at weight decay 0. The decay is strongest at the LoRA learning rate of 1e-3, where it alone would shrink
  an undriven weight to about 0.74 of its value over 3,000 steps.
- **One wording family and one modulus.** Prime 13 is chosen so that 0..12 are single tokens and every step size k is a
  generator.
- **Operand vs concept vs answer.** The primary family measures the first operand inside held-out task prompts; the
  neutral family measures the number concept.
  - A ring that exists only where the model computes would be missed, for example at the "=" position or for the
    answer.
  - The answer-position geometry is not pre-registered.
  - The task-context family has 16 prompts per value, against 24 neutral contexts, so its bootstrap is coarser.
- **A ring is not a mechanism.** RSA and probes show a ring-shaped geometry, not that the model *uses* it. Clock vs
  Pizza is not distinguished. The Engels patch hook is an optional follow-up.
- **R3 is descriptive.** It already passes at step 0, so formation is R2 flipping (section 4.2).
- **Latin elimination.** mod13's held-out facts are 58% deducible without cyclic structure (section 2.3). The 0.90 bar
  and the elimination baseline reported next to each accuracy keep elimination from passing as generalization.
- **The scrambled control is not structure-matched.** It is commutative like Z_13 but not Latin, so it controls for
  wording, commutativity and training on number facts, not for Latin-square structure. It agrees with Z_13 in 20 of
  169 cells (chance 13).
- **Fixed data across seeds.** One frame split, one held-out set and one scrambled table. Seed variation covers
  optimization only. A result could be specific to this held-out set or this scrambled table.
- **Cost option C2's sacrifices:**
  - 200-step resolution after step 500;
  - held-out facts in 4 of 16 train frames per checkpoint;
  - **controls with 2 seeds.** Control-to-control variability rests on 2 runs. The 2-seed rule (section 5) makes this
    conservative: one ringed control seed blocks a claim.
- **Controls only at LoRA-16 and full.** Specificity for LoRA-4 and LoRA-64 rests on the LoRA-16 controls.
- **Power.** 3 seeds per mod13 condition, and seed counts rather than population inference. The sign test needs 10 of
  12.
- **Wording.** "13-hour clock" may itself evoke a circle. The scrambled arm controls this (identical prompts), and the
  plain arm controls it partly ("100-hour clock").
- **Inherited from the gate:** single loading path, LoRA placement, alpha = 2r, the WikiText support loss.

---

## 8. Compute plan and cost (training rates measured on Modal; metric time estimated)

### Cost option and grid
- **Option C2** (the lead, 2026-11-29): 20 runs, 3,000 steps, 46 checkpoints, held-out facts scored in 4 train frames,
  controls with 2 seeds.
- **Fallback C4:** the same with 2,000 steps, selected with `cost_option: C4`.
- fp32 weights and activations are saved at every checkpoint (project rule).

### Measured rates (the timing smoke test)
- **The test:** 2 runs on Modal A100 40 GB, 20 steps and 3 checkpoints each, with the real batch, scoring sets,
  geometry and weights.
- **Record:** `results/modular_arithmetic_launch_records/20261129T193650Z_SMOKE_TEST.json`, app
  ap-0IhBm1hBvM3JdbjM2cfxET, $0.07 actual (COMPUTE_LEDGER.md).

| family | per training step | per checkpoint (behaviour + geometry) | per weight save | container overhead | C2 run, training |
|---|---|---|---|---|---|
| LoRA (LoRA-16 run) | 0.098 s | 6.8 s | 0.06 s | 36 s | 10.78 min |
| full (full-FT run) | 0.130 s | 6.6 s | 1.2 s (fp32, 498 MB) | 36 s | 13.07 min |

### In-container metrics (decision 8): an ESTIMATE, since the smoke test predates this decision
- **Method:** `scripts/measure_modular_metric_seconds.py`.
  - It times one checkpoint's metric work locally, taking the minimum over 3 interleaved repeats: 28.1 s with the C3
    probe (anchor checkpoints) and 5.4 s without.
  - It scales by the gate's own in-container metric time over the same function's local time, measured in the same
    session: 56.97 s / 147.3 s = 0.387. The laptop was heavily loaded by another session; the interleaving makes the
    load cancel in the ratio.
- **Result: about 4.4 min per C2 run** (3.5 min for C4), added to every run.
- **Cross-check:** consistent with an earlier, lightly loaded profile, which bounded it at 3.5-6.3 min.
- **Its cost:** about $3.1 typical and $4.6 worst case over the grid. Skipping the descriptive C3 probe in the container
  would save about two thirds of that (anchor checkpoints dominate). The probe could then be computed later from the
  saved activations. Not done: decision 8 places the metrics in the container.

### Per-run minutes in the grid
Training plus metrics; worst case = 1.5x typical (`estimate_modular_arithmetic_modal_cost.py --from-smoke-test`).

| option | LoRA typical / worst | full typical / worst |
|---|---|---|
| **C2** | **15.17 / 22.75 min** | **17.45 / 26.18 min** |
| C4 | 12.05 / 18.08 min | 13.73 / 20.59 min |

### The launcher's totals for `--only 'main__*'` (C2, 20 runs: 13 LoRA, 7 full)
- **typical $11.17;**
- **worst case $16.76**, the amount `--confirm-estimate-usd` must equal and the budget guard checks;
- for C4 the worst case would be $13.26.
- **Budget:** item `counterfactual` (COMPUTE_LEDGER.md: ~$20 allocated, $40 hard cap; nothing spent on it yet). The
  guard reports no violation against the $40 cap or the $100 non-reserve total.

### GPU limit and wall clock
- **The Modal account allows at most 10 GPUs at once, account-wide** (all apps and sessions; COMPUTE_LEDGER.md).
- This launcher uses `max_containers = 8`, so the 20 runs go in waves of 8, 8 and 4.
- **Printed wall-clock estimate:** 50.1 min typical, 75.1 min worst case (greedy scheduling over 8 containers).
- If another session holds GPUs at the same time, Modal queues the extra containers and the wall clock grows; the
  cost does not.
- **Timeouts:** 5 min (smoke); 45 min per run (worst case 26.2 min).

### Other
- **Storage:** about 184 GB (C2) on the volume, within its 1 TiB/month free allowance together with the other
  experiments' data; beyond it, $0.09/GiB/month (modal.com/pricing, read 2026-11-29).
- **Not included:** any contingency sweep (2.6).
- **Price:** A100 40 GB at $0.000583/s (modal.com/pricing, read 2026-11-29). The gate's dashboard bill was 1.10x its
  wall clock at list price (CPU and RAM on top), inside the 1.5x margin.

### Before the smoke test (history)
The draft's estimates came from the gate's timings (`results/modular_arithmetic_cost_estimate/estimate.md`, the options
table O0-C5). C2 was chosen from that table.

---

## 9. Launch (after the freeze)
1. **Freeze:** the lead tags the freeze commit `prereg-04-frozen` (`preregistered: true` is already set) and pushes.
2. **Tests:** at the freeze commit, `.venv/bin/python -m pytest -q` passes, reported by its exit code, not through
   `tail`.
3. **Done:** the timing smoke test (section 8).
4. **Main launch,** from a clean tracked tree, after David's "go":
   `.venv/bin/modal run modal_apps/run_modular_arithmetic_on_modal.py --only 'main__*' --confirm-estimate-usd 16.76`.
   - The launcher appends a pending row to COMPUTE_LEDGER.md and writes a launch record.
   - It starts at most 8 containers.
   - Each run trains, computes its metrics and run summary in the container, and returns timings only.
5. **Afterwards:** the dashboard cost goes into the ledger. Then the pre-registered summary (section 5) is computed
   from the runs' `run_summary.json` and `geometry_metrics_by_checkpoint.jsonl` files.
6. **Local smoke test** (a pipeline check, not data):
   `.venv/bin/python scripts/run_modular_arithmetic_condition_locally.py --arm mod13 --method lora --lora-rank 16 --learning-rate 1e-3 --seed 0 --smoke-test`.

---

## 10. Decisions at freeze (2026-11-29)

**Before the freeze, decided by the lead:**
- **Scrambled control:** non-Latin and balanced (made symmetric at the freeze; see 3 below). mod13 keeps the 0.90 bar,
  with the 0.577 elimination baseline reported.
- **Cost option C2,** with C4 as the one-flag fallback (section 8).
- **First launch:** the Modal timing smoke test. Done: $0.07 actual (section 8).
- **Budget item:** `counterfactual` ($40 cap).

**At the freeze, decided by David.** Each entry gives the decision and what it changed.
1. **Stopping:** a fixed 3,000-step budget, **no extension**. If held-out accuracy is still rising at the end
   (`held_out_still_rising`), it is reported (section 2.5). The draft's extension option is dropped.
2. **Weight decay 0.1** (AdamW, decoupled) on every trainable parameter, in all conditions. The draft proposed 0 (the
   gate's value).
   - Code: `PREREGISTRATION_04_SETTINGS["weight_decay"] = 0.1` and `build_optimizer`.
   - The learning rates stay the gate's, which were selected at weight decay 0. The contingency (2.6) covers a
     condition that becomes invalid.
3. **The scrambled table is symmetric** (section 2.2).
   - Properties: balanced answers, not a relabeling of Z_13, held out by unordered pair, the same 91 distinct facts as
     Z_13.
   - It is a new pinned table, seed 2026112918.
   - Recomputed held-out baselines: uniform 0.077, proportional guess 0.098, best constant guess 0.14. The Latin rule
     does not apply: it would exclude the true answer for 50% of held-out facts.
4. **Plain addition keeps the "mod 100 / 100-hour clock" wording** (unchanged).
5. **One shared, pinned held-out fact set** across seeds and arms (unchanged; now unit-tested explicitly).
6. **R3 is descriptive only; RING_PRESENT = R1 and R2.** Formation is R2 (ring beats line) flipping, with R1 as
   drafted.
   - The probe is computed without permutations, at anchor checkpoints only.
   - The draft had RING_PRESENT = R1 and R2 and R3.
7. **The task-context operand family is PRIMARY;** neutral contexts are secondary (sections 3, 5).
   - The draft had the reverse.
   - The sub-label became NO_RING_NEUTRAL_CONTEXT_ONLY.
8. **Metrics are computed in the Modal container** right after training, like the gate, with the results committed
   to the volume (section 8). The draft computed them locally after download.
9. **The 2-seed control rule** (section 5): a control counts as ringed or generalizing if more than one third of its
   seeds are. Unchanged from the draft; now approved.

No data from this experiment existed at the freeze, apart from step 0 and the 20-step timing smoke test, whose metric
values were not used.

---

## 11. What was reused, and what is new
- **Our code, unchanged:**
  - the gate's training pieces: WikiText chunking, collation, answer-only tokenization and loss, perplexity, the model
    builder, warmup, `early_stopping_decision` (to name the secondary checkpoint), and the single geometry path;
  - the gate's frame splitter;
  - `circular_geometry_metrics.py`: distance matrices, centroids, RSA, the C3 probe;
  - pre-registration 02's `first_persistent_step`, `classify_order`, `aggregate_over_seeds` and `classify_q2_outcome`;
  - the gate launcher's requirement pins, run selection, estimate printing and confirmation check;
  - the budget guard and provenance.
- **Engels et al. (MIT), vendored with notice:** the circle probe (`circle_probe_interventions.py`,
  `task.py:get_acts_pca`) and the subspace patch formula (`circle_finding_utils.py:patch_in_subspace_activations`),
  generalized to any k.
- **Reimplemented (the repositories have no licence):**
  - Nanda et al.'s Fourier basis, per-frequency power and Gini;
  - Park et al.'s Dirichlet energy.
- **Not reused:** Bhalla et al.'s `data.py:build_days`. It builds a day x time-of-day grid of Llama prompts, and its
  "manifold" is the label grid; nothing in it fits 0..12 mod 13, and our cyclic distance helpers already exist.
- **New:**
  - the dataset, the balanced scrambled table and the chance baselines;
  - the dense fixed-budget loop and the single-pass evaluator;
  - the number geometry extraction;
  - the tied-weight fp32 save;
  - the ring statistics (max over k, family-wise);
  - the decision rules;
  - the step-0, cost and launcher scripts.

---

## Appendix A. Design-time validation (no trained model involved)

Planted 13-point geometries in 64 dimensions, 24 noisy prompts each (noise SD 0.3; ring radius 3). Probe permutations
were run everywhere.

| planted | best k (RSA) | max rho_k | rho line | R1 / R2 / R3 | probe error | RING_PRESENT |
|---|---|---|---|---|---|---|
| ring, k = 1 | 1 | 0.99 | 0.65 | Y / Y / Y | 5° | **yes** |
| ring, k = 5 | 5 | 0.99 | −0.17 | Y / Y / Y | 5° | **yes** |
| line | 1 | 0.68 | 0.99 | Y / n / n | 68° | no |
| helix, period 10 + line | 1 | 0.74 | 0.92 | Y / n / n | 17° | no |
| structureless noise | 5 | 0.14 | −0.18 | n / n / n | 97° | no |

- **R1 alone accepts a line, and R3 alone accepts a helix.** Only the conjunction separates rings from lines.
- **Unit tests:** `tests/test_modular_arithmetic_geometry_metrics.py` covers rings at k = 1, 3, 5, the line, the helix,
  noise, family-wise false-positive control under the null, the Fourier basis, the Dirichlet energy and the patch hook.

## Appendix B. Literature: grokking, the Fourier mechanism, Clock and Pizza, helix numbers

Labels as in `docs/literature_check.md`. **VERIFIED** here means I read the passage in the paper's arXiv PDF text (extracted with `pdftotext`
in this session). **VERIFIED\*** means a web page digest. Code licences were read through the GitHub API.

### B1. Power et al. 2022, "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets"
arXiv [2201.02177](https://arxiv.org/abs/2201.02177) (v1, 6 Jan 2022). Alethea Power, Yuri Burda, Harri Edwards,
Igor Babuschkin (OpenAI), Vedant Misra (Google).
- **Venue: UNSURE.** The arXiv record names no venue and the v1 PDF carries no venue line. A search hit describes a
  PDF labelled as a submission to the 1st Mathematical Reasoning in General AI workshop at ICLR 2021; I did not open
  it. Cite as arXiv 2022 (or check the workshop listing first).
- **Grokking (VERIFIED):** generalization can improve "well past the point of overfitting", and "smaller datasets
  require increasing amounts of optimization for generalization". Figure 1, division mod 97 with 50% of pairs: train
  accuracy close to perfect at < 10^3 steps, validation reaching that level near 10^6 steps, very little
  generalization before 10^5.
- **Weight decay (VERIFIED):** of the interventions tried, adding weight decay "has a very large effect on data
  efficiency, more than halving the amount of samples needed"; decay toward the initialization also helps, less.
- **Setup (VERIFIED):** decoder-only transformer, 2 layers, width 128, 4 heads (~4 x 10^5 non-embedding
  parameters); loss and accuracy on the answer only; AdamW, lr 1e-3, weight decay 1, betas (0.9, 0.98), 10 warm-up
  updates, batch min(512, half the training set), budget 10^5 updates.
- **For pre-registration 04 (INFERRED):** our answer-only loss matches theirs, but we fine-tune a pretrained model for
  3,000 steps at weight decay 0. Their step counts and their weight-decay result say delayed generalization may need
  far more steps than we budget, or may not happen at all at weight decay 0.

### B2. Nanda et al. 2023, "Progress measures for grokking via mechanistic interpretability"
ICLR 2023 (VERIFIED: PDF header "Published as a conference paper at ICLR 2023"; an oral per the
[ICLR virtual site](https://iclr.cc/virtual/2023/oral/12572), VERIFIED\*). arXiv
[2301.05217](https://arxiv.org/abs/2301.05217). Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, Jacob Steinhardt.
- **Setup (VERIFIED):** one-layer ReLU transformer (d = 128, 4 heads, 512 MLP units, no LayerNorm, untied
  embed/unembed), P = 113, 30% of the 113 x 113 pairs for training, full-batch AdamW (lr 0.001, weight decay 1), 40,000
  epochs; the network generalizes after about 10,000 epochs.
- **Mechanism (VERIFIED):** the algorithm "uses discrete Fourier transforms and trigonometric identities to convert
  addition to rotation about a circle". The embedding maps a and b to sines and cosines at a sparse set of 5 key
  frequencies.
- **Progress measures (VERIFIED):** restricted loss (ablate every non-key frequency) and excluded loss (ablate the key
  frequencies); training splits into "memorization, circuit formation, and cleanup"; the Gini coefficient of the
  norms of the Fourier components of W_E and W_L rises sharply during cleanup.
- **Regularization (VERIFIED):** "our networks do not grok on the modular arithmetic task without weight decay or some
  other form of regularization" (their App. D.1); with enough data there is no gap between train and test loss.
- **Code:** <https://github.com/mechanistic-interpretability-grokking/progress-measures-paper> at
  `23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1`; also <https://github.com/neelnanda-io/Grokking>
  (`dfbd38f7d23e09aaa5e5c9bd0483b69ca533e580`). **Neither has a licence** (GitHub API, 2026-11-29), so they are read
  only. `src/analysis/modular_arithmetic_geometry_metrics.py` reimplements the real Fourier basis (constant, then
  normalised cos/sin per frequency, as in their `Grokking_Analysis.ipynb`), the per-frequency power and the Gini
  coefficient from the description. No code was copied.
- **For pre-registration 04 (INFERRED):** the per-k ring RSA and the Fourier power spectrum follow from their
  key-frequency picture. Our formation step corresponds to their circuit formation and our generalization step to
  grokking, but we measure number-token geometry inside a pretrained LM, not the embedding of a from-scratch model.

### B3. Zhong et al. 2023, "The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks"
NeurIPS 2023 (VERIFIED: arXiv comment "Accepted by NeurIPS 2023" and the PDF footer). arXiv
[2306.17844](https://arxiv.org/abs/2306.17844). Ziqian Zhong, Ziming Liu, Max Tegmark, Jacob Andreas.
- **VERIFIED:** p = 59. "Small changes to model hyperparameters and initializations can induce discovery of
  qualitatively different algorithms": the Clock (as in Nanda et al.) and the Pizza. In both, the embeddings
  "usually describe a circle" in the plane of the first two principal components, E_a ~ [cos(w_k a), sin(w_k a)]
  with w_k = 2 pi k / p. Model A (constant attention) tends to Pizza, Model B (standard attention) to Clock. Two
  metrics, gradient symmetricity and distance irrelevance, separate them, and there is a phase transition in attention
  rate and width.
- **For pre-registration 04 (INFERRED):** the ring criterion is deliberately agnostic between Clock and Pizza, since
  both use circular embeddings, possibly at any frequency k (hence k = 1..6). The pre-registered metrics do not decide
  which algorithm a fine-tuned GPT-2 uses.

### B4. Kantamneni & Tegmark 2025, "Language Models Use Trigonometry to Do Addition"
arXiv [2502.00873](https://arxiv.org/abs/2502.00873) (v1, 2 Feb 2025); ICLR 2025 workshop poster (literature_check section C,
VERIFIED\*). Subhash Kantamneni, Max Tegmark.
- **VERIFIED:** GPT-J, Pythia-6.9B and Llama3.1-8B on a + b for a, b in [0, 99] (80.5%, 77.2% and 98.0% accuracy).
  Numbers are "represented in these LLMs as a generalized helix": Fourier features with periods T = [2, 5, 10, 100]
  plus a linear component. Addition uses a "Clock" algorithm on the helices. The helix is causally implicated in
  addition and subtraction and "causally relevant for integer division, multiplication, and modular arithmetic".
  GPT-J tokenizes [0, 361] (with a space) as single tokens.
- **Our measurement:** the GPT-2 tokenizer also has " 0" to " 361" as single tokens (the first multi-token one is
  " 362"), which fits GPT-J sharing GPT-2's BPE vocabulary (INFERRED).
- **Code:** subhashk01/LLM-addition, no licence (reference only; see third_party/README.md).
- **For pre-registration 04:** they motivate the expectation of a period-10 helix at step 0. In GPT-2 small, step 0
  found a log-compressed number line (L7 rho 0.955) and no period-10 structure (rho 0.112), with 0..12 only. Their
  helix was fitted on larger models and over 0..99, so this is not a contradiction.

### B5. Engels et al. 2025 (literature_check section A) and Park et al. 2025 (section C3) in pre-registration 04
- **Engels (MIT):** their modular tasks are day and month arithmetic (mod 7, mod 12). We vendor two small pieces, with
  the MIT notice, into `src/analysis/modular_arithmetic_geometry_metrics.py`, generalised from k = 1 to any step size
  k with p = 13:
  - the circle probe of `intervention/circle_probe_interventions.py` (top-5 PCA as in `task.py:get_acts_pca`, then
    least squares onto (cos, sin)(2 pi k a / p), R^2 per dimension, QR of the solution);
  - the subspace patch formula of `circle_finding_utils.py:patch_in_subspace_activations`, as a hook factory.
  These are vendored rather than imported because the upstream files run a model at import and import a module with a
  hard-coded cache path.
- **Park (no licence):** Dirichlet energy over the ring graph (and over the number line) is reimplemented from the
  method description (`utils.py:get_adjacency_ring`, `compute_energy` were read, not copied).

## Amendments

### Amendment 1 (2026-11-29; compute only; approved by David as "option B"): the descriptive C3 probe is computed locally
**When.** After the freeze (`prereg-04-frozen`), before any main-run data existed. The only Modal launch of this
experiment so far is the 20-step timing smoke test (COMPUTE_LEDGER.md; launch record
`results/modular_arithmetic_launch_records/20261129T193650Z_SMOKE_TEST.json`).

**Why.** The descriptive C3 circular probe (R3) at the 19 anchor checkpoints was the most expensive part of the
in-container metric step. Each anchor checkpoint costs about 5x a plain one: 28.1 s vs 5.4 s locally,
`results/modular_arithmetic_cost_estimate/metric_seconds.json`. It enters no decision. Computing it in the GPU
container cost about 2.8 of the 4.4 estimated minutes of metric time per run.

**The change** (overrides the parts of sections 4.2, 4.5, 8 and decision 8 that concern the probe):
- **In the container**, the metric step computes everything except the C3 probe. The code is
  `IN_CONTAINER_CIRCULAR_PROBE = False` in `src/utils/modular_arithmetic_run_settings.py`, and
  `compute_modular_geometry_metrics_for_run_directory(include_circular_probe=False)`.
- **Locally, after download** ($0), `scripts/compute_modular_arithmetic_probe_locally.py` computes the probe from the
  saved per-checkpoint activations (`geometry_step<N>.npz`).
  - It uses the same 19 anchor checkpoints (step 0, every multiple of 100, step 3,000), both prompt families at L7,
    and the same settings: pre-registration 01's leave-one-value-out ridge probe for k = 1..6, no permutations,
    seed = step.
  - It writes the same fields (`CIRCULAR_PROBE_FIELDS`) into the same `geometry_metrics_by_checkpoint.jsonl` records,
    then rewrites `run_summary.json`.
  - Unit tests check that the values are identical to computing the probe inside the metric step.
- **The summary and decision code** accept runs with or without the probe. The probe stays **descriptive**.

**What does not change.**
- Nothing that enters a decision: RING_PRESENT = R1 and R2, the formation, accuracy and generalization steps, D1-D5.
- The training, the data, the checkpoints and the saved activations.
- Every other in-container metric.

**Cost** (`scripts/estimate_modular_arithmetic_modal_cost.py --from-smoke-test`; the measured smoke-test rates plus the
estimated metric time):
- in-container metric time 1.6 min per C2 run (was 4.4);
- grid minutes: LoRA 12.38 typical / 18.57 worst, full 14.66 / 22.00;
- the launcher's totals for `--only 'main__*'`: typical $9.22, **worst case $13.83** (was $16.76);
- the C4 fallback: $11.11;
- wall clock with at most 8 containers: 41.7 min typical, 62.6 min worst case;
- the local probe step: about 7 min per run on the laptop, $0.

**Launch command (amended):**
`.venv/bin/modal run modal_apps/run_modular_arithmetic_on_modal.py --only 'main__*' --confirm-estimate-usd 13.83`.
