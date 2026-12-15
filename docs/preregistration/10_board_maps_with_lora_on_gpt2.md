# Pre-registration 10: Board maps with LoRA on GPT-2 small (8×8, map-forcing walks)

**Status: FROZEN (2026-11-30, tag `prereg-10-frozen`).** David approved running the **lean design** overnight with
the lead's recommended defaults (2026-11-30); the lead froze it with the defaults recorded in **Decisions at freeze**
and `preregistered: true` in `configs/board_lora_run_grid.yaml`.
Any change after the freeze goes in **Amendments**, with a date and a reason, and must be made *before* the data it
affects are examined.

Authors: David Cao, Sophie Chen.

Design context:
- pre-registration 07 (`07_board_map_forcing.md`, frozen; campaign finished 2026-11-29): the same walks, held-out
  edges, labels, batch order and analysis, on a 2-layer transformer trained from scratch;
- pre-registration 02: the decision rules that 07 copied;
- the gate and pre-registration 04: GPT-2 small, LoRA / full fine-tuning, the loss with WikiText and the learning rates.

---

## 0. Why this experiment

Pre-registration 07 trained small transformers **from scratch** on sparse-observation ("map-forcing") walks on five
8×8 boards. Here a **pretrained** GPT-2 small is fine-tuned on **exactly the same walks**, with LoRA and with full
fine-tuning. The square labels are 64 brand-new tokens, so the squares carry no pretrained meaning, as in 07.

Two things can then be asked:
- whether a pretrained network forms a map of each board under the same pressure;
- whether pretraining changes the outcome on the boards that 07 found hardest: the seam-glued pairs
  cylinder ↔ Möbius and torus ↔ Klein bottle, which differ only in the direction of the gluing ("the flip").

## 1. Questions

Numbered as in pre-registrations 02 / 07, so their rules carry over.

- **Q1 (which manifold?).** Does the square geometry of each fine-tuned GPT-2 at the primary site (§3.2) match its
  **own** board better than the other four? This includes the seam pairs cylinder ↔ Möbius and torus ↔ Klein bottle.
- **Q2 (when?).** When does that geometry appear, relative to accuracy on seen moves (formation step vs accuracy step)?
- **Q3 (inference).** Does the model predict moves along held-out edges it never saw, in particular seam-crossing ones?
  - Primary: the final-move test.
  - Secondary: the mid-path test (both as in 07).
- **Q4' (pretrained vs from scratch, paired with pre-registration 07).** Each GPT-2 run is paired with the 07 model of
  the same topology and seed (seed 0). The pair shares:
  - the square-label permutation, held-out edges, training walks and validation / test walks;
  - the order of the training walks.

  What differs: the model (pretrained GPT-2 small vs a 2-layer model from scratch), the optimizer settings, and the
  WikiText rows. Does pretraining change held-out inference, own-topology selection and seam-pair selection?
- **Q5 (LoRA vs full fine-tuning).** Do LoRA-16 (+ the trainable new-token rows) and full fine-tuning differ on
  Q1–Q3? This is a paired comparison per topology.

---

## 2. Design

Code:
- `src/training/finetune_gpt2_board_walks.py` (training, behaviour, geometry, weights, resume);
- `src/data/board_walk_gpt2_tokens.py` (walks → GPT-2 ids);
- `src/models/gpt2_board_square_tokens.py` (new tokens, LoRA, checkpoints).

Settings: `src/utils/board_lora_run_settings.py`. Runs: `configs/board_lora_run_grid.yaml`.
Launcher: `modal_apps/run_board_lora_on_modal.py`. Tests: `tests/test_board_lora_gpt2.py`.

### 2.1 Walks, boards, held-out edges: pre-registration 07's, unchanged

For each (topology, seed), `build_board_walk_datasets` is called with the arguments of
`configs/board_map_forcing_8x8.yaml` (a test checks every value):
- 8×8 boards: flat_grid, cylinder, mobius, torus, klein_bottle;
- 200,000 training walks of 32 moves, in sparse observation with p = 0.5 (each intermediate square shown with
  probability 0.5; the start and final squares are always shown);
- 8 held-out undirected edges, half of them seam-crossing (seam_edge_fraction 0.5);
- 2,000 validation walks;
- 64 final-move test walks per held-out directed edge, and the mid-path test walks (held-out move = move 31,
  s_31 hidden, s_32 scored).

The square-label permutation, the held-out edges and every walk are therefore **identical** to the 07 model of the
same (topology, seed). So is the order in which training walks are drawn: the same `EpochShuffledBatchSampler` with
the same `derive_run_seeds(seed)["batch_order"]` and 128 walks per step. Step *t* here sees the same 128 walks as step
*t* of the 07 twin.

### 2.2 Tokens: 64 new square tokens; directions as ordinary English words

**Squares.**
- 64 new tokens `<sq00>` … `<sq63>` are added to GPT-2's tokenizer as special tokens (ids 50257–50320; vocabulary
  50,321).
- Board node token *t* of pre-registration 07 is written as `<sq{t:02d}>`. Squares are thus assigned to new tokens
  by 07's random label permutation, which is different for every seed.
- **Initialisation (seeded).** Each new embedding row is an independent draw from N(μ, Σ), where μ and Σ are the mean
  and covariance of GPT-2's 50,257 existing rows. The generator is a CPU generator seeded by
  `SeedSequence([seed, 10])`. The rows look like typical tokens (mean norm 3.99 vs 3.96 for existing rows, at seed 0)
  and carry no information about each other or about any board.
- GPT-2 ties input and output embeddings, so each new row also serves as that token's unembedding row.

**Directions.** The ordinary single GPT-2 tokens `" up"`, `" down"`, `" left"`, `" right"`. Reasons:
- Squares are what the map is about, and they are new and meaningless, as in 07. Directions in 07 were also
  arbitrary symbols, but whether pretrained knowledge of the direction words helps is part of the question "does
  pretraining help".
- With English directions, the only new parameters are the 64 square rows.
- New direction tokens remain available (`direction_mode="new_tokens"`) but are not planned.

**BOS and padding** are `<|endoftext|>`, as 07's BOS. A walk is `<|endoftext|> s_0 d_1 [s_1] d_2 … d_32 s_32`. It has
at most 66 tokens; the longest training walk of the klein_bottle seed-0 set is 62 tokens. The training code refuses
any walk longer than the 64-token batch length.

### 2.3 Models

**LoRA-16.**
- LoRA from the gate (`build_gpt2_lora_config`): rank 16, α = 32, on c_attn, attention c_proj, c_fc and MLP c_proj
  of all 12 blocks (2,359,296 parameters).
- The 64 new rows are trainable through peft's `trainable_token_indices` (64 × 768 = 49,152 parameters).
- Total trainable: 2,408,448. The 50,257 original rows stay frozen.
- A test checks that a change in the new-row delta changes the logit of that token and no other, so the tied
  output layer uses the trained rows.

**Full fine-tuning.** Every parameter trains: 124,488,960 parameters (124,439,808 + 49,152).

**Single loading path.** Geometry and every later analysis convert a checkpoint with the gate's path:
1. `load_board_checkpoint_hf_model`: base GPT-2, resized, the stored initial rows, then the adapter and token delta
   (or the full state dict);
2. `convert_hf_gpt2_to_hooked_transformer`: merge LoRA, then `HookedTransformer.from_pretrained("gpt2", hf_model=…)`.

TransformerLens takes d_vocab = 50,321 from the model. A test checks that log-probabilities match the HF model to
within 2e-3 after TransformerLens' weight processing.

### 2.4 Training

| | this study | pre-registration 07 |
|---|---|---|
| walks per step | 128, the same walks in the same order | 128 |
| support data | + 32 WikiText-2 chunks of 64 tokens per step | none |
| loss | mean CE over shown squares that follow a direction + 1.0 × mean WikiText CE (separate means, the gate's `answer_only_separate_means`) | mean CE over shown squares that follow a direction |
| steps | **3,000** (§2.6) | 20,000 |
| optimizer | AdamW, betas (0.9, 0.999), weight decay 0.1, clip 1.0 | AdamW, betas (0.9, 0.98), weight decay 0.1, clip 1.0 |
| learning rate | LoRA 1e-3, full 3e-5 (the gate's months selection, reused in 04); 50 warmup steps, then constant | 1e-3, 500 warmup, cosine to 0.1 |
| dropout | GPT-2's (0.1), as in the gate | none |

**Support fraction: 32 of 160 rows (20% of rows; about 24% of tokens, since a walk averages 50 tokens).**
- The gate used 8 WikiText rows of 32 (25% of rows), and in that design WikiText was most of the tokens. This keeps
  a similar share of rows.
- Walk tokens stay the large majority, so the step budget goes to the walks.
- Perplexity on 200 WikiText-2 validation chunks is reported at every checkpoint as the forgetting check.

**Learning rates and schedule are the gate's, not 07's.**
- 07's from-scratch rate and cosine schedule do not suit a pretrained model.
- A constant rate after warmup lets a run be extended later without changing what came before.

### 2.5 Checkpoints and what is saved

The schedule is pre-registration 07's 54-checkpoint schedule, **truncated at 3,000 steps**:
- 0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000;
- 20 checkpoints, the same steps as 07 up to 3,000. A test checks this.

At **every** checkpoint:
- **Behaviour** (§4), with 07's key names, so its analysis code reads the file unchanged.
- **Activations of the 64 square tokens at all 13 residual sites** (`blocks.0.hook_resid_pre` = token + position
  embedding, then each `blocks.i.hook_resid_post`), with rows = board squares in node order (§3).
- **The weights.**
  - LoRA: the adapter plus the new-row delta, about 10 MB.
  - Full: the fp32 state dict, about 0.5 GB.
  - Both also store the token layout and the initial rows, so every checkpoint loads on its own. Step 0 is base
    GPT-2 plus `square_token_init_rows.pt`.
- **`resume_state.pt`**: optimizer, scheduler, every RNG, the sampler position and the WikiText position. A relaunch
  resumes from the last checkpoint, and a test checks that a resumed run equals an uninterrupted one.

The Volume is committed after every checkpoint.

### 2.6 Step count, seeds, compute plan

**Lean design (approved): 5 topologies × {LoRA-16, full} × seed 0 = 10 runs** on Modal A100s, at most 8 containers at
once. Budget item **`board_lora`** (COMPUTE_LEDGER.md, hard cap **$20**).

**Cost model** (`board_lora_run_settings.run_minutes`):
- **Per training step:** from measured Modal A100 rates, pre-registration 04's timing smoke run: 0.098 s (LoRA-16)
  and 0.130 s (full) for a 32 × 64-token batch.
  - These are scaled linearly to this batch of 160 × 64 tokens (× 5.0): 0.49 s and 0.65 s per step.
  - That step was already close to compute-bound in fp32, so linear scaling is the right model rather than a
    conservative one.
- **Per checkpoint:** 10.5 s estimated for behaviour and geometry (pre-registration 04 measured 6.8 s for a smaller
  evaluation).
  - Weights: 0.06 s (LoRA) or 1.25 s (full), measured.
  - Resume state: 0.1 s (LoRA) or 2.5 s (full).
- **Per run:** 60 s of overhead.
- **Worst case:** 1.5 × typical, and each run's timeout is its worst case.
- **Price:** A100 GPU time only. Pre-registration 04's 20 runs were billed 1.18 × their typical GPU-only estimate.

| step budget | checkpoints | lean typical | lean worst case | fits $20? |
|---|---|---|---|---|
| 2,000 | 18 | $8.30 | $12.45 | yes |
| 2,500 | 19 | $10.04 | $15.06 | yes |
| **3,000** | **20** | **$11.77** | **$17.66** | **yes (chosen)** |
| 3,500 | 21 | $13.50 | $20.26 | no |
| 20,000 (07's) | 54 | $70.73 | $106.10 | no |

**Chosen: 3,000 steps.** It is the largest multiple of 500 whose lean worst case fits the $20 hard cap.

Trade-off:
- 3,000 × 128 = 384,000 walks, about 1.9 passes over the 200,000 training walks; 07 made 12.8 passes.
- It is the same number of walks in the same order as 07's step-3,000 checkpoint. That checkpoint is what the
  primary paired contrast uses (§4.4).
- Whether 3,000 steps is enough is shown directly by behavioural validity (§4.3) and by the formation and accuracy
  steps.

**Per run:**
- LoRA-16: 29.1 min typical, 43.6 min worst case, $1.02 / $1.52.
- Full: 38.2 min typical, 57.4 min worst case, $1.34 / $2.01.

**Lean launch:** $11.77 typical, **$17.66 worst case**. Wall clock about 76 min typical and at most 115 min.
- LoRA and full runs have different timeouts, so they are different Modal function variants, each with its own
  container pool.
- The cap of 8 is therefore split: 4 LoRA + 4 full containers.
- Every run is spawned at once and Modal queues the rest, so `modal run --detach` keeps the runs going if the
  laptop closes.

**Step-count rule (decided now, applied before any result is seen).** The Modal timing smoke test measures the real
seconds per step and per checkpoint. If the measured rates put the lean worst case above $20:
- the step count is lowered to 2,500, or to 2,000 if 2,500 does not fit either;
- the checkpoint schedule is truncated the same way;
- `MEASURED_TIMING` is updated in a commit before the main launch.

**Budget warning.** The usable total after the reserve is a **soft** limit. The lean worst case would go **$0.16**
past the usable total (the ledger had spent $107.50 + $17.66 against $125.00 on 2026-11-30). The guard prints a
warning but does not refuse; David should know before the launch.

**Smoke test (first).** Two timing runs: torus LoRA-16 and mobius full. Each uses the full-size data, batches and
evaluation sets, with 20 steps and checkpoints 0, 10, 20. Budget item `smoke`. Worst case **$0.35** (5 min timeout
per run); typical $0.21. The smoke outputs are timing only and are not looked at as data.

**Optional arms** (priced with the same model; none is launched without a separate "go" and a new or raised cap):

| phase (`--only`) | runs | typical | worst case |
|---|---|---|---|
| `optional_lora_ranks__*` (LoRA-4, LoRA-64; + new rows) | 10 | $10.38 | $15.57 |
| `optional_real_word_labels__*` (LoRA-16, 64 existing single-token English nouns as labels; adapters only) | 5 | $5.08 | $7.62 |
| `optional_more_seeds__*` (seeds 1, 2 × {LoRA-16, full}; twins = 07's seeds 1, 2) | 20 | $23.54 | $35.32 |

---

## 3. Representations and sites

### 3.1 Square-token representations: pre-registrations 02 / 07's definition (primary)

`square_walk_context` [13 sites, 64 squares, 768] is the mean activation over every occurrence of the square's token
as the current token in the 2,000 validation walks, at positions ≥ 1. This is pre-registration 02 §3.1 and 07 §3.1
applied to GPT-2.

### 3.2 Primary site: L7 = `blocks.6.hook_resid_post` (David, 2026-11-30)

The **embedding site** `blocks.0.hook_resid_pre` is reported in full next to it:
- it was pre-registration 07's primary site;
- here it is the (trained) new token rows plus the mean position embedding;
- it is the site used for the like-for-like contrast with 07 (§4.4).

All 13 sites are reported.

**Confound at L7.** L7 is contextual: a square's mean activation there mixes in the squares around it in the walks,
which are its board neighbours. This is pre-registration 02 §3.2's context-mixing confound. So:
- the step-0-corrected criterion (07 §4.7: SELECTED, and ΔM = M_final − M_step0 > 0 with a paired node-bootstrap
  lower bound > 0) is reported at L7 as a secondary criterion;
- the **isolated-context** representation is reported as a descriptive control.

**The isolated-context representation** (`square_isolated_context`) is new in this study. It is the square's
activation after `<|endoftext|>` alone and after each direction word (5 contexts, no other square in context),
averaged.

### 3.3 Current-location representations (secondary, as 07 §3.3)

`location_direction_positions` is the mean activation at the direction tokens, grouped by the square the walk is on
after that move. It is secondary, and it is always reported with the step-0 correction (07 §4.7). The step-0 check
below shows why this is needed: these representations are board-structured before any training.

### 3.4 Step-0 check (done, $0, CPU; `results/board_lora_step0_check/`)

The check used base GPT-2 plus the freshly initialised rows of seed 0, with the run's own data and extraction code
(`scripts/check_board_lora_step0_geometry.py`). At each of the 13 sites it ran 02's selection test (1,000 permutations
and 1,000 bootstrap resamples, α = 0.01) and the seam-pair test.

- **Square-token representations show no board structure.**
  - `square_walk_context`: **0 of 5 boards SELECTED at any of the 13 sites, and 0 seam-pair SELECTED.** Own-board ρ
    is ≤ 0.06 at the embedding through L7 (≤ 0.05 at L7) and rises to at most 0.16 at L11 (flat_grid).
  - `square_isolated_context`: 0 SELECTED anywhere; |ρ| ≤ 0.06.
  - The planned square-token analysis therefore starts from no board structure. 07's step-0 sanity rule (flag if
    more than 1 model is SELECTED at step 0) is met: 0 of 5.
- **Location representations are structured at step 0**, from walk statistics alone:
  - The arrival direction and position vary with the square, and the walk's recent squares are mixed in.
  - flat_grid is SELECTED at 10 of 13 sites (including the embedding, ρ = 0.33, and ρ = 0.88 at L12).
  - cylinder is SELECTED at L11 and L12, and seam-pair SELECTED at L9–L12. Torus is seam-pair SELECTED at L10–L12.
  - So any location claim must pass the step-0 correction, as 07 already required.

---

## 4. Metrics and tests (pre-registrations 02 / 07, unchanged unless stated)

### 4.1 Selection tests and formation step

Pre-registration 02's selection tests are used unchanged:
- **§4.1 global RSA selection:** SELECTED iff M > 0, the bootstrap lower bound L > 0 and the permutation p ≤ 0.01.
- **§4.2 seam-pair RSA**, with the same resampling settings, with resampling streams
  seeded as in 07 but from `SeedSequence([20261130, topology index, seed, step, site index])`.

**Formation step F:** the first checkpoint SELECTED at the primary site from there on.

**Accuracy step A:** the first checkpoint with seen-move validation accuracy ≥ 0.90 from there on. Seen-move
accuracy is the **exact top-1 over the whole 50,321-token vocabulary**, the analogue of 07's argmax over its whole
vocabulary. Forced choice among the 64 square tokens is reported as secondary.

Order and lag are classified as in 02 (D2).

### 4.2 Held-out inference

Final-move test and mid-path test, as in 07 §4.4 / §4.8:
- an undirected edge is INFERRED iff ≥ 0.5 of its 128 walks are correct (exact top-1);
- a class is INFERRED iff at least half its edges are;
- the walk-level binomial test is reported, chance 1/64.

Forced-choice versions are reported as secondary. The inference step (07 §4.9) is also reported.

### 4.3 Behavioural validity and forgetting

- **Validity:** final (step 3,000) seen-move validation accuracy ≥ 0.90 (02 §4.6).
- **Forgetting:** WikiText-2 validation perplexity at every checkpoint, and its ratio to step 0. This is descriptive;
  no decision depends on it.

### 4.4 Q4' paired contrast vs the pre-registration 07 twin (seed 0)

**Primary comparison: matched training data.** This study's step 3,000 vs the 07 twin's step-3,000 checkpoint. Both
have seen the same 384,000 walks in the same order.

**Secondary comparison: vs the twin's final step 20,000** (07's primary analysis step).

Differences, per (topology, method):
- INFERRED undirected edges on the final-move test (0–8), and the same on the mid-path test;
- seam-class INFERRED;
- the margin M and SELECTED at the embedding site (both models' token rows: like-for-like);
- seam-pair SELECTED at the embedding site;
- this model's L7 vs the twin's primary site (descriptive, since the architectures differ).

**Test.** With one seed there are only 5 pairs per method. A two-sided exact sign test over 5 pairs cannot reach
p < 0.05: 5 of 5 in one direction gives p = 0.0625. So with seed 0 alone, Q4' is **descriptive**:
- the 5 signed differences are reported per method, with the sign-test p and the exact McNemar test on the 40
  paired undirected edges;
- McNemar is anti-conservative, as 07 noted.

**"Pretraining increases held-out inference"** is claimed only with 5 of 5 pairs in one direction, for both methods,
and it is labelled as not significant at 0.05. With `optional_more_seeds` (15 pairs per method), 07's D4 rule
applies unchanged (≥ 12 of 15).

### 4.5 Q5 LoRA vs full

Per topology, the same quantities as §4.4, LoRA-16 minus full, at step 3,000. Descriptive (5 pairs).

### 4.6 Local-structure metrics (descriptive, at every site)

As 07 §4.11: neighbour recall, mean |cos|, participation ratio, Dirichlet energy, and the board-coordinate probe.

---

## 5. Pre-registered decision rules

The primary analysis is step 3,000 at L7. Each topology has one seed, so 02's ALL / MAJORITY / NONE aggregation
becomes "this model".

- **D1 (Q1):** 02's D1 table, applied with n = 1 seed per topology.
  - Its step-0 sanity check is already met (§3.4).
  - The 5×5 confusion matrix is reported per method.
- **D2 (Q2):** 02's D2 classes for F vs A.
  - Secondary: the inference step in place of F.
- **D3 (Q3):** **"GPT-2 infers held-out edges"** (per method) iff the non-seam class is INFERRED in ≥ 4 of the 5
  topologies.
  - **"GPT-2 infers seam-crossing edges"** iff the seam class is INFERRED in ≥ 3 of the 4 glued topologies.
  - Secondary: the mid-path test under the same rules, and seam INFERRED cross-tabulated against seam-pair SELECTED.
- **D4' (Q4'):** §4.4 (descriptive at seed 0).
- **D5' (Q5):** §4.5 (descriptive).
- **Reporting:** all 10 models, every site, checkpoint and statistic, whatever the outcome.
  - The provenance check: 10 runs, no smoke test, `preregistered: true`, one commit, a clean tree, one device type.
  - A model that fails behavioural validity is reported with the flag next to its geometry, as in 02.

---

## 6. Before the main launch

1. Freeze: Decisions at freeze below, `preregistered: true` in the grid (lead).
2. Smoke test on Modal (worst case $0.35, item `smoke`):
   `.venv/bin/modal run modal_apps/run_board_lora_on_modal.py --smoke-test --confirm-estimate-usd 0.35`.
   - Check the extrapolated minutes it prints. Apply the step-count rule of §2.6 if needed.
3. Lean launch (worst case $17.66, item `board_lora`), from a clean tree:
   `.venv/bin/modal run --detach modal_apps/run_board_lora_on_modal.py --confirm-estimate-usd 17.66`.
   - It appends a pending ledger row and writes a launch record in `results/board_lora_launch_records/`.
   - A relaunch with the same command resumes unfinished runs and skips finished ones (re-estimate first with
     `--only` for the unfinished runs).
4. **Not yet written:** `scripts/summarize_board_lora_experiment.py`, the pre-registered statistics of §4–5.
   - It is to be written and committed **before anyone opens the held-out numbers**. It reuses:
     - `rsa_selection_statistics` and `seam_pair_statistics` (`src/analysis/board_representation_geometry.py`);
     - `held_out_edge_inference` (`src/analysis/board_walk_preregistered_decisions.py`);
     - `paired_step0_margin_difference`, `step0_corrected_selected`, `mid_path_inference`, `paired_sign_test` and
       `exact_mcnemar_test` (`src/analysis/board_map_forcing_decisions.py`).
   - The behaviour files already use 07's key names.
   - During training, the console shows only seen-move accuracy, losses and perplexity.

## 7. Known limitations (stated in advance)

- **3,000 steps, not 20,000.** A negative result at step 3,000 does not show that GPT-2 cannot form the map with 07's
  full schedule. The primary contrast is at matched data, for that reason.
- **One seed.** Q1–Q3 are reported per model, and Q4' / Q5 are descriptive (§4.4).
- **Not a clean pretraining ablation.** The pairs differ in architecture, depth, width, optimizer settings, dropout
  and WikiText rows, as well as in pretraining.
- **L7 is contextual.** The confound is handled as in §3.2, and only partly.
- **In-context copying.** A walk can revisit a seen transition, and pretrained GPT-2 has induction heads. This
  can raise seen-move accuracy (and so move the accuracy step A) without a map.
  - It cannot answer a held-out move: held-out edges never occur in training walks, and in test walks the held-out
    edge is crossed only at the scored step.
- **Direction words carry meaning** (" up" is the opposite of " down"). That knowledge is part of what pretraining
  may contribute; the new-token direction mode would remove it.
- **New rows under full fine-tuning** start at typical-token scale and move at 3e-5 per step. If they barely move, the
  embedding-site geometry of full fine-tuning may stay near its step-0 value while deeper sites change. This is
  reported, not corrected.

---

## Decisions at freeze

Frozen 2026-11-30 by the lead with these recommended defaults, which David approved on 2026-11-30 ("you have
approval for this to run ... overnight"). Nothing below was changed at the freeze.

1. **Data:** exactly 07's walks, held-out edges, labels and batch order per (topology, seed) (§2.1).
2. **Labels:** 64 new tokens `<sq00>`–`<sq63>`, N(μ, Σ) initialisation, seeded, assigned by 07's per-seed
   permutation. **Directions:** the English words `" up"`, `" down"`, `" left"`, `" right"` (§2.2).
3. **Support data:** 32 WikiText-2 chunks of 64 tokens next to the 128 walks (20% of rows), with the gate's
   answer-only + WikiText loss (separate means, weight 1.0) (§2.4).
4. **Steps:** 3,000, using 07's schedule truncated (20 checkpoints), with weights, behaviour and 13-site activations at
   every checkpoint. The step-count rule of §2.6 applies if the smoke test's rates do not fit $20.
5. **Optimizer:** the gate's learning rates (LoRA-16 1e-3, full 3e-5), 50 warmup steps then constant; AdamW default
   betas, weight decay 0.1, clip 1.0. **No learning-rate contingency within this budget.** A model that fails
   validity is reported as such, and a sweep would need its own "go" and cap.
6. **Primary site L7** (`blocks.6.hook_resid_post`). The embedding site is reported as 07's primary, and all 13 sites
   are reported. The primary representation is the walk-context square representation. Secondary: the step-0-corrected
   criterion at L7, the isolated-context control, and the location representation with step-0 correction.
7. **Accuracy:** exact top-1 over the whole vocabulary (primary), forced choice among the 64 squares (secondary).
8. **Q4':** primary at matched data (step 3,000 vs the twin's step 3,000); secondary vs the twin's step 20,000.
   Descriptive at seed 0 (§4.4).
9. **Lean design only:** 10 runs on `board_lora` (worst case $17.66 of the $20 cap), after the smoke test (worst
   case $0.35 on `smoke`). At most 8 containers. The optional arms are not launched.

## Amendments

(none)
