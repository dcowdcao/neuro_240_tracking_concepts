# Pre-registration 05: When do the month and day circles form during Pythia-160m pretraining?

**Status:** written 2026-11-29, before any intermediate checkpoint was examined (see "What was already seen").
Frozen by the commit that adds this file. Later changes go in **Amendments**, dated, and must be made before
the data they affect are examined.

Authors: David Cao, Sophie Chen.

Design context: Finding 02 showed that GPT-2 small has the month and day circles before any fine-tuning, so
the gate runs (pre-registration 01) could show a circle being moved but never forming. Only GPT-2's final
pretraining checkpoint is public. `EleutherAI/pythia-160m` (12 layers, d_model 768, the same shape as GPT-2
small) publishes 154 checkpoints of one pretraining run from initialization: steps 0, 1, 2, 4, ..., 512, then
every 1,000 to 143,000. This addresses initial RQ1 ("at which checkpoints do we start to see the concept
manifold form?") for pretraining instead of LoRA.

## 1. Questions
- **Q1 (when?).** At which checkpoint do the 12 months and the 7 days of the week become circles in the
  residual stream?
- **Q2 (before behaviour?).** Does the circle form before, with, or after the model can continue a calendar
  sequence? (Initial question on tracking geometry: "whether certain concept manifolds start to form prior to changes
  in accuracy".)
- **Q3 (where first?).** Descriptive: at which sites (embedding to L12) does the circle appear first?

## 2. What was already seen (feasibility check, 2026-11-29)
To time the pipeline, steps **0** and **143000** were loaded and the cyclic RSA point estimate (no test) was
printed for every site, all 24 templates:
- step 0: months 0.02 to 0.20, days -0.44 to -0.15;
- step 143000: months 0.36 to 0.78 (highest at L8, 0.78; L7 0.77), days 0.49 to 0.73 (highest at L7).

No other checkpoint, no C2/C3 value, no behaviour and no picture had been seen. The primary site (L7) was
fixed for the reason in section 4, which predates this peek (pre-registration 01, Amendment 6).

## 3. Model, checkpoints, prompts
- **Model:** `EleutherAI/pythia-160m`, each revision `step<N>` loaded with HF `AutoModelForCausalLM` and
  converted with `HookedTransformer.from_pretrained(..., hf_model=...)`, default TransformerLens weight
  processing (as in pre-registration 01, A.2), float32, CPU. (TransformerLens's own `checkpoint_value` loader
  fails in this environment because it sends an empty auth token.)
- **Checkpoints:** all 154. They are processed in two passes only to get results sooner; both passes use the
  same code and the decision statistics are computed once all 154 exist. **Pass 1 (48):** 0, 1, 2, 4, 8, 16,
  32, 64, 128, 256, 512; 1000 to 10000 every 1000; 15000 to 140000 every 5000; 143000. **Pass 2:** the other
  106. Pass-1 results are reported as interim.
- **Concepts and prompts:**
  - months and days of the week: the 24 frozen context templates per concept of pre-registration 01
    (`src/data/calendar_prompt_templates.py`), concept word last, activation taken at that token;
  - **control, number words** "one" ... "twelve" (ordered, not cyclic): 24 templates in
    `src/data/number_word_prompt_templates.py`, written before any activation was seen.
  - All 31 words are single tokens (with a leading space) in the Pythia tokenizer; the code raises otherwise.
- **BOS:** a BOS token (`<|endoftext|>`, id 0) is prepended, as in pre-registration 01. Secondary check: the
  primary-site statistics are recomputed without BOS at steps 0, 1000, 10000 and 143000.
- **Sites:** `blocks.0.hook_resid_pre` (L0_embed) and `blocks.{0..11}.hook_resid_post` (L1..L12).
- **Templates used:** all 24 for every statistic. Pre-registration 01 split them into development and
  confirmation halves because the site was selected from the data; here the site is fixed in advance.

## 4. Geometry metrics
Exactly the code and thresholds of pre-registration 01, A.4 (`src/analysis/circular_geometry_metrics.py`):
- **C1:** Spearman RSA of centroid distances vs cyclic distance; label-permutation test (10,000 permutations;
  exact enumeration for the 7 days); passes if p < 0.05 / 13.
- **C2:** rho_cyclic - rho_linear, 95% template-bootstrap interval (2,000 resamples) above 0.
- **C3:** leave-one-value-out circular ridge probe; passes if mean angular error < 45 degrees and
  permutation p < 0.01 (1,000 permutations).
- **CIRCLE at a checkpoint** = C1 and C2 and C3 pass at that checkpoint.

**Primary site: L7** (`blocks.6.hook_resid_post`), the gate's analysis site in GPT-2 small (pre-registration
01, Amendment 6), so the two models are compared at the same depth. The full tests (permutations, bootstrap)
run at L7 for every checkpoint. At the other 12 sites the point estimates (rho_cyclic, rho_linear, C3 error)
are computed for every checkpoint, and the full tests at steps 0, 1000, 10000 and 143000.

**Number-words control (expected result, stated in advance):** C1 computed against cyclic distance may pass
(cyclic and linear distance over 12 values correlate), but C2 should fail (a line fits at least as well), so
CIRCLE should not hold. If number words are CIRCLE at the final checkpoint, the criteria do not separate a
circle from an ordered line in this model and the month/day result is reported with that caveat.

## 5. Behaviour metrics (every checkpoint)
- **Sequence continuation (primary behaviour):** "A, B, C," and "A, B, C, D," with consecutive values from
  every start value (cyclic for months and days; number words only where the answer is at most "twelve").
  Score: top-1 next token over the whole vocabulary equals the next value (exact match). Also logged: argmax
  among the concept's tokens, and the probability of the correct token.
- **Successor / predecessor probes** of pre-registration 01, A.6 (argmax among the concept's tokens).
- **Category mass:** probability on the concept's tokens at the position where the concept word goes, mean
  over the 24 templates.
- **Language-model loss:** mean next-token cross-entropy on 200 fixed 64-token chunks of WikiText-2
  validation.

## 6. Decision rules
Let the checkpoints be ordered by step.
- **Formation step F (per concept):** the first checkpoint that starts a run of **5 consecutive saved
  checkpoints** that are all CIRCLE at L7. Undefined ("never formed") if no such run exists.
- **Behaviour step A (per concept):** the first checkpoint that starts a run of 5 consecutive checkpoints with
  sequence-continuation exact match >= 0.90. Undefined if none.
- **Q2 outcome per concept:** GEOMETRY_FIRST if F < A or only F is defined; BEHAVIOUR_FIRST if F > A or only A
  is defined; SIMULTANEOUS if F = A; NEITHER if both are undefined.
- **Secondary, reported for every concept:** first single checkpoint that is CIRCLE; strict persistence (CIRCLE
  at every later checkpoint); the share of the last 20 checkpoints that are CIRCLE; half-rise steps (first
  checkpoint at which rho_cyclic, and continuation accuracy, reach half of their mean over the last 20
  checkpoints); each of C1, C2, C3 separately.
- **Q3:** descriptive only: the half-rise step of rho_cyclic at each site.

One training run gives one F and one A per concept, so Q2 is a description of this run, not a population
claim. Replication on the PolyPythia seeds (`EleutherAI/pythia-160m-seed1` ...) with the same code is planned
after pass 1 and will be added by amendment.

## 7. Pictures (descriptive, not part of any decision)
PCA, MDS and UMAP at every checkpoint (`src/analysis/manifold_embeddings.py`; DESIGN_CHANGES #4 update), for
months, days and number words: value centroids and per-prompt clouds at L7, centroids at the other sites.
Outputs: per-checkpoint coordinates with fidelity numbers, trajectory grids, and videos with the metric curves.

## 8. Compute
Laptop CPU, $0; no Modal. Measured: 125 to 180 s to download one checkpoint, a few seconds of forward passes.
Weights are deleted after each checkpoint (they stay public on Hugging Face). Activations at every checkpoint
and site are kept locally (about 30 MB per checkpoint, gitignored).

## 9. Known limitations (stated in advance)
- One model size and one training run until the seed replication is added.
- Checkpoint spacing: nothing between steps 512 and 1000, then 1,000-step resolution. An event between two
  saved checkpoints is dated to the later one.
- Templated prompts with the concept word last, not natural text (Engels et al. used tokens in Pile text).
- The run of 5 for F and A is a choice; the secondary definitions show how much the answer depends on it.
- C2 was small for months in GPT-2 at L7 (0.029), so months may be CIRCLE less stably than days.
- Sequence continuation can be done by copying a pattern in context; it is a lower bar than calendar
  arithmetic, which GPT-2 small fails (Finding 02).

## Amendments
(none)
