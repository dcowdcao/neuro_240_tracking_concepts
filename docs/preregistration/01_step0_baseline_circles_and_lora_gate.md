# Pre-registration 01: Step 0 (baseline calendar circles in GPT-2 small) and the LoRA gating experiment

**Status:** FROZEN at git tag `prereg-01-frozen`, which is v1 plus Amendment 1. Both were written before
any activations were examined or any model was fine-tuned. **Amendment 1 (bottom of this file)
overrides the sections it names.** Read it together with B.2 and B.4–B.6.
Any later change goes in the **Amendments** section with a date and a reason, and must be made *before*
the data it affects are examined.

Authors: David Cao, Sophie Chen.

---

## Part A: Step 0. Does GPT-2 small represent months and days of the week as circles?

### A.1 Question
Engels et al. (2025) report circular day-of-week and month representations in GPT-2 small (found via
SAE feature clusters) and in larger models. We need to confirm that a measurable circle exists in
GPT-2 small residual-stream activations *with our pipeline* before testing whether fine-tuning can
move it.

### A.2 Model and activations
- Model: `gpt2` (GPT-2 small, 124M) loaded with TransformerLens `HookedTransformer.from_pretrained("gpt2")`,
  float32, CPU, default TransformerLens weight processing (fold LN, center writing weights, center unembed).
- Sites: `hook_resid_pre` of block 0 (the embedding) and `hook_resid_post` of blocks 0–11.
  That gives 13 sites, called `L0_embed, L1..L12` below.
- Token position: the month or day token itself. Each name is used with a leading space
  (e.g. `" January"`). We verify that each name is a single GPT-2 token. Any name that is not a single
  token uses its **last** sub-token, and we report this.
- Prompts: a fixed set of natural templates that contain the concept word (e.g. "My birthday is in
  {month}", "The report was published in {month}", "We will meet on {day}"). We use 24 templates per
  concept, fixed in `src/data/calendar_prompt_templates.py` before any activations are seen. The
  templates are split at random (seed 0) into 12 **development** templates and 12 **confirmation**
  templates.
- Representation: per-concept-value centroid = mean activation over templates. Centroids are centered
  by subtracting their mean across the 12 months (or 7 days).

### A.3 Ground-truth geometries
- Cyclic distance: `d_cyc(i, j) = min(|i − j|, P − |i − j|)` with P = 12 (months) or 7 (days).
- Linear distance (the alternative hypothesis, a line rather than a circle): `d_lin(i, j) = |i − j|`
  with January = 0 and Monday = 0.

### A.4 Pre-registered criteria for "circle present" at a site
All criteria are computed separately for months and days.
- **C1 (cyclic similarity structure):** the Spearman correlation ρ_cyc between the upper triangles of the
  centroid Euclidean distance matrix (full 768-d) and `d_cyc`. Significance comes from a label-permutation
  test with 10,000 permutations. It passes if p < 0.05 / 13 (Bonferroni over sites) on the development
  templates.
- **C2 (circle, not line):** ρ_cyc − ρ_lin > 0, where the 95% bootstrap CI (2,000 resamples of templates)
  must exclude 0.
- **C3 (2-D circular readout generalizes to an unseen value):** a leave-one-value-out circular probe.
  Ridge regression (α chosen by inner CV over {0.1, 1, 10, 100, 1000} on the training values only) maps
  single-prompt activations to (cos θ, sin θ), with θ = 2π·index/P. It is trained on all prompts of the
  other P − 1 values and predicts the angle of each prompt of the held-out value. The statistic is the
  mean absolute angular error over held-out predictions. Chance is 90°. It passes if the mean error is
  < 45° **and** the label-permutation p < 0.01 (1,000 permutations of value labels).
- **Descriptive only (not part of the decision):** a PCA plot of the top 2 components of the centroids,
  the variance explained by PC1+PC2, and whether the centroids' angular order in the PC1–PC2 plane
  matches the true cyclic order (counting cyclically adjacent pairs that are adjacent in angle order).
  We report this because the raw top-2 PCs may be dominated by unrelated variance even when a circle
  exists in some other 2-D subspace. Engels et al. found the GPT-2 circles inside SAE-feature subspaces.

**Layer selection (avoids double-dipping):** on the **development** templates, find the sites that pass
C1, C2 and C3. Among those, the *analysis site* is the one with the smallest C3 angular error. We then
**confirm** at that single site on the **confirmation** templates: it must pass C1 at p < 0.05
(uncorrected, since this is a single test), C2, and C3.

**Verdict per concept:**
- **PRESENT:** passes on development and is confirmed on the confirmation templates.
- **WEAK:** passes on development but fails one criterion on confirmation, *or* passes C1 and C2 but not
  C3 at any site.
- **ABSENT:** otherwise.

**A.4b Engels-method check (secondary, pre-specified).** Engels et al. found the GPT-2 small circles at
`blocks.7.hook_resid_pre`. Their method reconstructs that site's activations from only the
`gpt2-small-res-jb` SAE latents in their spectral cluster for days (cluster 138) or months (cluster
251), using the shipped file `gpt-2_layer_7_clusters_spectral_n1000.pkl` at commit ff8c7ee. We run C1–C3
on those cluster-only reconstructions, using the same development/confirmation split and thresholds.
- If the raw-residual verdict is ABSENT or WEAK but this check passes on both template halves, we record
  the verdict as **PRESENT (SAE-cluster subspace only)**.
- In that case the gate's geometry metrics (B.5) are computed on the cluster-only reconstruction at
  `blocks.7.hook_resid_pre`, rather than on raw activations at the analysis site. We report both.

### A.5 Step 0 decision rule
- Months PRESENT → months are the gate concept and GPT-2 small is the model. Days are the
  bystander/specificity concept if days are PRESENT or WEAK.
- Months not PRESENT but days PRESENT → days are the gate concept (counterfactual adapted to a 7-cycle;
  see B.2), still with GPT-2 small. We tell the user before proceeding.
- Neither PRESENT → rerun Step 0 unchanged on `EleutherAI/pythia-160m` and report to the user which model
  we propose to use and why. We do not proceed to the gate without the user's confirmation.

### A.6 Also measured in Step 0 (baseline behavior, not part of the decision)
Next-token accuracy of GPT-2 small on true successor/predecessor prompts ("The month after June is"),
scored as whether the correct name is the argmax among the 12 month (or 7 day) name tokens. This tells us
how much of the calendar task GPT-2 small can already do.

---

## Part B: The gating experiment. Can LoRA reshape the month circle?

### B.1 Question (from the mentor's concern)
When GPT-2 small is fine-tuned on a *consistent* counterfactual calendar, does the month geometry at the
analysis site move toward the counterfactual geometry? Specifically:
- Does LoRA move it, at each of several ranks?
- Does full fine-tuning move it (positive control)?
- Do control fine-tunes that should not move it leave it in place (negative controls)?

### B.2 Counterfactual
**Adjacent swap of July and August.** The counterfactual year is
Jan, Feb, Mar, Apr, May, Jun, **Aug, Jul**, Sep, Oct, Nov, Dec. This contains the initial design's example
("August is the month after June") and is internally consistent, so the target geometry is well-defined:
`D_cf` is the cyclic distance under the permuted order.
- *Why not a single isolated fact?* With one fact there is no coherent target geometry to measure
  movement toward.
- *Why not a rotation of all months?* A rotation preserves every pairwise cyclic distance, so movement
  would be unmeasurable with distance-based metrics.
- *Fallback if days become the gate concept:* swap Thursday and Friday.

### B.3 Data
All data are templated natural-language statements, with fixed seeds.
- **Counterfactual-relation data:** one-step successor/predecessor statements ("The month after June is
  August.", "The month before July is August.") for **all 12 months** under the counterfactual order.
  Statements about unaffected months are therefore true facts and double as in-domain support. The
  successor/predecessor templates are split into *train* templates and *held-out test* templates (no
  template appears in both). Unit tests check this.
- **Generalization probe (test only, never trained):** two-step relations under the counterfactual order
  ("Two months after May is" → August; "Two months before August is" → May). There are 2 forward and 2
  backward templates (`src/data/generate_counterfactual_calendar_statements.py`).
- **Template split:** 12 successor and 12 predecessor templates, all answer-final, split 8 train /
  2 validation / 2 test (seed 0). Geometry is measured on the 24 Step 0 context templates, which never
  appear in training data (unit-tested).
- **Support data:**
  - True day-of-week successor/predecessor statements (the bystander concept).
  - Generic text: WikiText-2 (raw) training-split passages, as 64-token chunks making up 50% of every
    batch, to prevent degeneration. WikiText-2 has about 2M tokens, enough for 1,000 steps without
    repeating a chunk.

### B.4 Conditions
All conditions use the same data pipeline, optimizer (AdamW, weight decay 0.0, linear warmup over 5% of
steps then constant LR), batch size 32, max sequence length 64, and 1,000 optimizer steps. Checkpoints
are saved and evaluated every 50 steps.
| id | condition | trainable params | data |
|---|---|---|---|
| T-lora4 | LoRA r=4 | all linear layers (`c_attn, c_proj, c_fc, mlp.c_proj`), α = 2r, dropout 0 | counterfactual + support |
| T-lora16 | LoRA r=16 | same | counterfactual + support |
| T-lora64 | LoRA r=64 | same | counterfactual + support |
| T-full | full fine-tuning (positive control) | all | counterfactual + support |
| NC-unrel-full | full FT, unrelated data (negative control) | all | support only (day facts + WikiText) |
| NC-unrel-lora64 | LoRA r=64, unrelated data | LoRA | support only |
| NC-true-full | full FT, **true** calendar (format control) | all | true month relations + support |
| NC-true-lora64 | LoRA r=64, true calendar | LoRA | true month relations + support |

The "true calendar" controls separate the effect of *counterfactual content* from the effect of training
on calendar-formatted sentences at all.

**Learning rate:** for each treatment condition, we sweep {1e-5, 3e-5, 1e-4} (full) or {1e-4, 3e-4, 1e-3}
(LoRA) with seed 0. We pick the LR with the highest **validation-template** counterfactual accuracy,
subject to support accuracy (day facts) ≥ baseline − 10 points. The negative controls use the LR selected
for their matched treatment (NC-*-full uses T-full's LR; NC-*-lora64 uses T-lora64's LR).
Validation templates are a third template split, disjoint from train and test templates.
**Seeds:** 3 per condition (0, 1, 2) at the selected LR.

### B.5 Metrics
All metrics are computed at the analysis site chosen in Step 0, on held-out-template prompts, at every
checkpoint. Results for all 13 sites are reported as secondary.

**Primary geometry metric: swap score S.** Fit the baseline circle plane with the C3 circular probe
trained on the base model's activations for all 12 months. At each checkpoint, project the fine-tuned
model's month centroids into this *fixed* plane and compute each month's angle φ_m. For each moved month
m ∈ {Jul, Aug}:
`S_m = wrap(φ_m − φ_m^base) / wrap(φ_target(m) − φ_m^base)`,
where φ_target(Jul) = φ_Aug^base and φ_target(Aug) = φ_Jul^base, and `wrap` maps to (−180°, 180°].
Then S = mean(S_Jul, S_Aug).
- S = 0 means no movement; S = 1 means the two months swapped positions; negative values mean movement
  away from the target.

**Secondary geometry metrics:**
- `Δρ_local`: ρ(D_act[moved rows], D_cf[moved rows]) − ρ(D_act[moved rows], D_orig[moved rows]), using
  full-dimensional centroid distances. This is plane-free, so it catches change the fixed plane misses
  (e.g. if the subspace rotates).
- Circle integrity: C1 ρ_cyc computed on the 10 unmoved months only, and variance explained by PC1+PC2.
- Linear CKA between base and fine-tuned month activations, which measures global change regardless of
  direction.
- Bystander specificity: day-of-week ρ_cyc and C3 error (these should not change).

**Behavior:**
- Counterfactual accuracy on held-out templates (argmax over the 12 month tokens).
- Two-step counterfactual generalization accuracy.
- True-fact accuracy on unaffected months.
- Day-of-week support accuracy.
- WikiText-2 validation perplexity on a fixed sample of 200 64-token chunks.

### B.6 Pre-registered decision rule
The primary comparison uses **S at the final checkpoint**. A secondary comparison uses S at the first
checkpoint where held-out counterfactual accuracy is ≥ 80% (matched behavior); it is reported but does
not override the primary.

1. **Behavioral validity:** a treatment condition counts only if its mean held-out counterfactual accuracy
   (3 seeds) is ≥ 80%. A LoRA rank that fails this is reported as *"did not learn the counterfactual
   behavior"*, which is a capacity/optimization result, not a geometry result.
2. **Noise band:** B = the maximum S observed in any negative-control run (all NC conditions × 3 seeds,
   12 runs).
3. A condition **moves geometry** if all 3 seeds have S > B **and** the seed-mean S ≥ 0.25.
4. **Outcomes:**
   - **A (LoRA works):** some valid LoRA rank moves geometry, and its mean S ≥ 0.5 × mean S of T-full.
     → Use LoRA for all later pretrained-model experiments, at the smallest rank that satisfies this.
   - **B (LoRA partial):** some LoRA rank moves geometry, but mean S < 0.5 × T-full. → Report it plainly.
     Use **full fine-tuning** for later pretrained-model experiments; full FT is affordable for GPT-2
     small. Keep the best LoRA rank as a secondary arm only where it is cheap.
   - **C (LoRA fails, full FT works):** no LoRA rank moves geometry; T-full does. → Report plainly
     that, in GPT-2 small with this protocol, LoRA did not reshape the month circle beyond negative
     controls while full fine-tuning did. Drop LoRA. Use full FT and from-scratch models.
   - **D (behavior without geometry):** treatments are behaviorally valid but **neither** LoRA nor full
     FT moves geometry. → Report that fine-tuning changed behavior without moving the month-token
     geometry at the analysis site (consistent with a "patch/wrapper" mechanism). Shift the weight of
     the project to from-scratch models, where we control the whole training loop. Do not run
     intervention experiments on the pretrained model.
   - **E (protocol failure):** T-full is not behaviorally valid. → No conclusion about geometry. Debug
     the training protocol (data, LR, steps) before rerunning. We report this to the user.
5. We report all conditions, seeds, and metrics regardless of outcome, including those that contradict
   the decision.

### B.7 Known limitations (stated in advance)
- The swap is a small perturbation: the target displacement is one month, i.e. about 30° on a perfect
  circle. A null result at this effect size does not rule out larger reshaping under a larger
  counterfactual.
- A single analysis site and a single token position (the month token) may miss change elsewhere, for
  example at the answer position. We report all sites as secondary.
- "LoRA" here means LoRA on all linear layers with α = 2r. Other placements or scalings could behave
  differently.

---

## Amendments

### Amendment 1: 2026-11-28, in response to the audit of commit 56ce691
Made **before** the first real Step 0 run and before any Part B data were generated or any model was
fine-tuned. The only Step 0 execution so far was a pipeline smoke test whose numbers were not viewed.
The frozen pre-registration is git tag `prereg-01-frozen`.
Audit items and our responses: `docs/AUDIT_RESPONSES.md`.

**1a. Text corrections to Part A. These change no computation.**
- **A.2, multi-token names:** all 12 month names and 7 day names (with a leading space) were verified
  to be single GPT-2 tokens. The code *raises an error* on a multi-token name; it does not use the last
  sub-token. The sentence "Any name that is not a single token uses its last sub-token" is withdrawn.
- **A.4 C3, the chance level:** "Chance is 90°" is wrong under leave-one-value-out shrinkage.
  - A heavily shrunk probe predicts close to the mean (cos, sin) of the other P − 1 values. That mean
    points *opposite* the held-out value, so the expected error on pure noise is above 90°. The auditor
    simulated about 104°.
  - The 45° threshold and the permutation p-value are unchanged. The permutation null, not 90°, is the
    reference distribution.

**1b. Primary counterfactual: April ↔ August. July ↔ August becomes a secondary arm (B.2, B.4).**
- **Primary arm:** swap April and August (indices 3 and 7, four months apart). The counterfactual year is
  Jan, Feb, Mar, **Aug**, May, Jun, Jul, **Apr**, Sep, Oct, Nov, Dec. On an ideal circle the target
  displacement is 120°, compared with 30° for an adjacent swap.
  - We fixed this pair now, without looking at any activations, so it was not chosen from base-model
    geometry. It contains August, the month in the initial design's example.
- **Secondary arm:** the original July ↔ August swap. It runs for T-lora4, T-lora16, T-lora64 and T-full,
  with 3 seeds each, at the learning rates selected on the primary arm.
- **Negative controls:** NC-unrel-* and NC-true-* are shared by both arms. For every NC run we compute
  S, the order flip and R (defined in 1c) for *both* swapped pairs.
- **LR sweep and validity:** the LR sweep and the behavioral-validity criterion use the primary arm's
  counterfactual accuracy. The secondary arm's validity uses its own counterfactual accuracy.

**1c. New swap metrics and outcome classes (B.5, B.6), so a merge cannot pass as a swap.**
- **Why:** if the two swapped months move to their midpoint, S = 0.5 even though nothing swapped.
- **New quantities.** Let `(a, b)` be the swapped pair, with angles φ in the fixed baseline circle plane.
  - **Order flip:** `flip = sign(wrap(φ_b − φ_a))` at the checkpoint differs from its sign at baseline.
  - **Centroid distance ratio:** `R = ‖c_a − c_b‖_ft / ‖c_a − c_b‖_base`, using full-dimensional centroids
    at the analysis site.
- **Per-run class at the final checkpoint**, checked in this order:
  - **SWAP:** flip is true, S > B_S, and S ≥ S_min.
  - **COLLAPSE:** flip is false and R < R_min. The two months merged.
  - **PARTIAL:** flip is false, R ≥ R_min, S > B_S, and S ≥ S_min.
  - **NONE:** anything else.
- **Thresholds:**
  - B_S is the largest S in any negative-control run, as before.
  - S_min = max(0.25, the 97.5th percentile of |S| in the base-model noise-floor bootstrap from 1d).
  - R_min = min(0.5, the smallest R in any NC run, the 2.5th percentile of R in the noise-floor bootstrap).
- **Per-condition class:**
  - **SWAP:** all 3 seeds are SWAP.
  - **COLLAPSE:** at least 2 of 3 seeds are COLLAPSE.
  - **PARTIAL:** not SWAP or COLLAPSE, and all 3 seeds are SWAP or PARTIAL with seed-mean S ≥ S_min.
  - **NONE:** anything else.
- **Mapping onto B.6.** "Moves geometry toward the counterfactual" now means a condition is SWAP or
  PARTIAL. The best LoRA rank is chosen by class, SWAP > PARTIAL > COLLAPSE > NONE, then by mean S.
  Outcomes A–E are otherwise unchanged. We add:
  - **F (collapse):** the best LoRA rank is COLLAPSE.
    - If T-full is SWAP or PARTIAL, we act as in outcome B: use full fine-tuning and report LoRA as
      changing geometry *without* re-ordering it.
    - If T-full is also COLLAPSE, we report that fine-tuning merged the swapped months instead of
      re-ordering them, and shift weight to from-scratch models as in outcome D.
  - The decision uses the **primary arm**. The secondary arm is reported with the same classes and can't
    override the primary.

**1d. Minimum baseline gap and a measurement noise floor, both measured on the base model before any
fine-tuning.**
- **When:** after Step 0, on CPU at no cost, and before any Part B training.
- **Noise floor:** we resample the 24 geometry templates with replacement 1,000 times on the **base**
  model, with the fixed plane held constant. For each resample we compute S, flip and R for both arms
  against the full-template baseline. This gives the distribution of these statistics with no training.
- **Gap criterion.** For each arm, let G = |wrap(φ_b − φ_a)| on the base model, and σ_G its bootstrap SD.
  - S and flip are *interpretable* for an arm only if G ≥ 30° and G ≥ 4σ_G.
  - **If an arm fails:** its S and flip are reported descriptively only.
    - If the primary arm fails, the secondary arm drives the decision when it passes.
    - If both arms fail, classification uses Δρ_local alone. A condition moves geometry if all 3 seeds
      exceed the largest NC Δρ_local. We tell the user before acting on this.
- The thresholds S_min and R_min in 1c take their bootstrap terms from this step.

**1e. One loading path for the base model and every fine-tuned model (B.5).**
- **The path:** we measure geometry by converting every model, including the base model, through the
  same call: `HookedTransformer.from_pretrained("gpt2", hf_model=<GPT2LMHeadModel>, fold_ln=True,
  center_writing_weights=True, center_unembed=True)`.
- **LoRA:** adapters are merged with `merge_and_unload()` before conversion. LoRA uses
  `fan_in_fan_out=True`, because GPT-2's linear layers are Conv1D.
- **Tests required before any gate run:**
  - (i) A merged LoRA with B = 0 reproduces base activations at all 13 sites within 1e-5.
  - (ii) The Step 0 path, `from_pretrained("gpt2")`, and the HF → HookedTransformer path agree at all
    13 sites within 1e-5.
  - (iii) For a LoRA with random nonzero B, the merged-then-converted model matches the unmerged peft
    model within numerical tolerance. This checks the merge itself, including `fan_in_fan_out`.
- **Behavior:** behavioral accuracy is still computed from the HF model's logits.

**1f. The ridge α for the gate's fixed circle plane (B.5).**
- **Rule:** α is the value chosen most often across the 12 outer folds of the C3 probe, on base-model
  activations from all 24 templates at the analysis site. Ties go to the larger α.
- **SAE-subspace route:** if the analysis uses the A.4b SAE-cluster subspace, the same rule applies to
  the cluster-only reconstruction.

**1g. Provenance.** Every results summary records `git rev-parse HEAD` and a dirty-tree flag. Non-smoke
runs refuse to start from a dirty working tree.

### Amendment 2 (PROPOSED, awaiting David's approval): 2026-11-28, after Step 0 results, before any Part B data
**The problem.**
- Step 0, run exactly as pre-registered at commit 408e89a, selected `L0_embed` as the months analysis
  site. It passed C1–C3 with the lowest development C3 error, 8.1°.
- This is a design flaw in A.4 that we did not anticipate. It was not tuned on gate data.
- **Structural reason (independent of results):** at `L0_embed` each month's representation is its token
  embedding plus a position embedding. LoRA (B.4) targets only `c_attn`, `c_proj` and `c_fc`, never
  `wte`/`wpe`. So LoRA cannot change this site at all, and S ≡ 0 for every LoRA condition by
  construction. The gate's LoRA question would be answered by architecture, not data.
- **The confirmation step is also vacuous at L0.** Template variation does not change the
  *between-month* differences there, which is why the C2 bootstrap CI has zero width and why the
  confirmation templates reproduce the development statistics exactly.

**The proposed rule.** Apply the same A.4 selection rule (smallest development C3 error among sites
passing C1–C3, then confirm on confirmation templates), but with `L0_embed` *not eligible* as the gate
analysis site.
- On the existing Step 0 development results this selects **L2** (8.5°; L1 is 8.6°, L12 fails C2).
- Confirmation at L2 is computed by
  `scripts/run_step0_baseline_calendar_circles.py --exclude-sites-from-selection L0_embed`.
- All other Part A results stand as reported, including months = PRESENT and the per-site results at L0.
- Gate metrics are still computed and reported at all 13 sites as secondary, including L0 for full
  fine-tuning.

**Researcher degrees of freedom.** This amendment is made after seeing Step 0 results. We limit
flexibility by (a) excluding a site only for the structural reason above and (b) applying the unchanged
selection rule, not choosing a layer by hand.

### Amendment 3 (ADOPTED: approved by David on 2026-11-29, before any main-experiment run existed; written 2026-11-28, before any Part B data)
**The problem.** A unit test on synthetic data found that S, the *mean* of the two per-month fractions,
plus the order flip can classify a one-sided move as SWAP.
- Planting an April↔August swap makes the **July↔August** arm score S ≈ 2.0 *with* an order flip.
  August moved 120° past July while July never moved.
- The same failure can happen within an arm: one month overshooting its partner while the other stays
  put. See `tests/test_gate_finetuning_components.py`.

**The proposed rule.** Record each month's fraction S_a and S_b at every checkpoint; they are already
logged as `S_per_month`. Classify runs with `classify_swap_run_requiring_both_months`. Checks run in this
order:
- **SWAP:** order flip, *both* S_a and S_b > B_m and ≥ S_min, and max(S_a, S_b) ≤ 1.5.
- **SWAP_WITH_OVERSHOOT:** order flip and both months moved, but one fraction is > 1.5. Counted as
  PARTIAL for decisions.
- **COLLAPSE:** no flip and R < R_min (unchanged from Amendment 1c).
- **PARTIAL:** no flip and both months moved.
- **ONE_SIDED:** exactly one month moved.
- **NONE:** anything else.

**Thresholds.** B_m is the largest per-month fraction in any negative-control run. S_min and R_min are as
in Amendment 1c.

**Per-condition class.** As in Amendment 1c, with ONE_SIDED added: a condition is ONE_SIDED if at least
2 of 3 seeds are ONE_SIDED.

**Decision mapping.** Outcome F (Amendment 1c) becomes "COLLAPSE or ONE_SIDED": geometry changed, but not
into the counterfactual configuration.

**Reporting.** The frozen Amendment 1c classification is still computed and reported alongside, so readers
can see both.

### Amendment 5 (ADOPTED, directed by David): 2026-11-28, before any Part B data
Every 80% held-out counterfactual-accuracy threshold in B.6 becomes **90%**:
- **B.6 item 1 (behavioral validity):** a treatment condition counts only if its mean held-out
  counterfactual accuracy over 3 seeds is **≥ 90%**.
- **B.6, secondary matched-behavior comparison:** S is read at the first checkpoint where held-out
  counterfactual accuracy is **≥ 90%**.

**Consequence, stated in advance:** a stricter validity bar makes it more likely that a low LoRA rank is
reported as "did not learn the counterfactual behavior" (a capacity or optimization result) rather than
entering the geometry comparison. The secondary matched-behavior comparison is also more likely to be
missing for some runs (no checkpoint reaches 90%). Those runs are reported as "never reached 90%".

### Amendment 6 (ADOPTED, directed by David): 2026-11-28, before any Part B data. Supersedes Amendment 2.
**The change.** The primary analysis site for the gate becomes **L7**. L7 is `blocks.6.hook_resid_post`,
the same tensor as `blocks.7.hook_resid_pre`. It is also the single shared layer for raw geometry and
for SAE/BSF training and analysis (DESIGN_CHANGES #15).
- L2, chosen under the proposed Amendment 2, and every other site are reported as **secondary**.
- `L0_embed` remains ineligible, for the structural reason in Amendment 2.
- Amendment 2 is withdrawn.

**Why L7.** It was chosen for reasons that do not depend on its Step 0 metric values:
1. **Fine-tuning reach:** 28 of the 48 LoRA matrices (blocks 0–6) are upstream of L7, compared with 8
   of 48 for L2.
2. **Representation:** a mid-depth representation is more contextual than an early, token-identity one.
   That matters for the SAE-vs-BSF comparison, because early-layer SAEs tend to learn one latent per
   token.
3. **Prior work:** it is Engels et al.'s GPT-2 layer, where the `gpt2-small-res-jb` SAE has their
   16-latent month cluster, so our results compare directly.
4. **Initial design:** it is close to the initial design's two-thirds-depth fallback.

This choice was made after seeing Step 0 results, in which L7 passed C1–C3 on the development templates.

**Required before any gate run, all at $0:**
- **Confirmation:** L7 must pass C1–C3 on the **confirmation** templates. This is run by
  `scripts/run_step0_baseline_calendar_circles.py --analysis-site-override L7`. If L7 fails, we report
  to David before proceeding and do not substitute another site.
- **Gap criterion and noise floor (Amendment 1d)** are recomputed at L7. If April↔August fails the gap
  criterion at L7, we report to David before proceeding.
- **Plane ridge α** is set by the Amendment 1f rule at L7.

### Amendment 4 (ADOPTED: approved by David on 2026-11-28, before any Part B data were generated)
Replaces the B.3 data and the B.4 data conditions. David flagged the v1 dataset, and v1 has four
problems:
1. its "unrelated" control used day-of-week facts;
2. day facts were in every condition, so days could not serve as a bystander;
3. its day phrasings were mechanical month→day word swaps;
4. it had only one-step lookup facts.

**The v2 dataset** is `src/data/generate_gate_calendar_arithmetic_dataset.py`; tests are in
`tests/test_gate_calendar_arithmetic_dataset.py`.
- **Concept arms.** Each arm trains *only* on its own concept, plus WikiText-2.
  - Months: April↔August (primary) and July↔August (secondary).
  - Days: **Tuesday↔Friday**, 3 apart (154° on an ideal 7-cycle).
  - The other calendar concept is the arm's clean bystander.
- **Relations.** "N units after/before X is Y" in the arm's cyclic order. N ∈ {1, 2} is trained.
  N = 3 is test-only and probes generalization to a new step count.
- **Templates.** 12 hand-written forward and 12 backward templates, shared by both concepts.
  - Template 11 is Engels et al.'s "Let's do some calendar math. N months from X is" and is test-only.
  - Templates 0–10 are split 7 train / 2 validation / 2 test (seed 0).
- **Controls.**
  - `true_order`: the same concept in its true order (format control).
  - `unrelated_capitals`: country→capital facts in the same answer-final style, with no calendar words.
    It is shared by both concept arms.
- **Scoring.** The counterfactual accuracy that drives validity (B.6.1, 90%) is held-out-template accuracy
  at N ∈ {1, 2} on the arm's counterfactual scoring set. N = 3, the Engels template, and the true-order and
  bystander sets are reported as secondary.
- **Decision.** The months primary arm (April↔August) drives the gate decision. The days arm
  (Tuesday↔Friday) is a pre-specified replication: it uses the same classes and is reported, and any
  disagreement is flagged.
- **Before any days-arm run:** the gap criterion and noise floor for Tuesday↔Friday are computed at L7
  (Amendment 1d).

### Amendment 7: 2026-11-29, after the LR sweep's BEHAVIOR results (outcome E), before any geometry was examined
**Why.** In the 24-run LR sweep, no condition reached the 90% validity bar. The best held-out counterfactual
accuracy was 0.45 for months (full FT) and 0.62 for days (LoRA-64). Accuracy was still rising at step 1000,
and most selected LRs were at the top of the grid. Pre-registered outcome E applies: no geometry
conclusion, and the protocol is fixed before rerunning. The sweep's geometry has not been examined.

**7a. Training length (ADOPTED, directed by David): train to convergence.**
- Behavior is evaluated every 100 steps.
- Stop when the held-out **validation** primary metric (7b) has not improved by ≥ 0.01 over its best
  value for 5 consecutive evaluations, once at least 1,000 steps are done.
- The hard cap is 10,000 steps. Warmup is 50 steps, then the LR is constant.
- Geometry is extracted every 500 steps and at the stopping step.
- The stopping step is the primary analysis checkpoint for behavior validity and geometry. All checkpoints
  are kept for trajectories.
- **Negative controls** (true_order, unrelated_capitals) have no counterfactual metric. Each one trains for
  exactly the stopping step of its seed-matched treatment run: NC-*-full matches T-full, and NC-*-lora64
  matches T-lora64, for the same concept and seed.
- Test templates are never used for stopping.

**7b. Grading (ADOPTED, directed by David): "did it give the right month/day".**
- **Primary behavioral metric:** EXACT MATCH. The model's top-1 next token over the whole vocabulary must
  be the correct answer token.
- It is scored only on counterfactual-critical held-out items, where the counterfactual answer differs from
  the true calendar. There are 32 such items per validation/test set for April↔August and
  Tuesday↔Friday, and 28 for July↔August.
- **Uses:**
  - early stopping (validation set);
  - LR selection (validation set, at the stopping step);
  - behavioral validity (B.6.1, ≥ 90%, test set at the stopping step).
- The forced choice among concept words and the all-item scores are still reported as secondary.
- Training-statement accuracy (a fixed sample of 96) is now logged, to separate "didn't learn" from
  "didn't generalize to new wording".

**7c. Training signal (ADOPTED: David, 2026-11-29: "continue and run the modal job with the changes to the learning rate and grading").**
- **Loss:** relation statements contribute loss on their answer token(s) only. The total is
  `mean(answer CE) + 1.0 × mean(WikiText CE)`, so task and language preservation get equal weight. In v1,
  answer tokens were about 1–2% of a single pooled loss.
- **Batch:** 24 relation statements + 8 WikiText chunks.
- **LR grid moves up by one step:**
  - LoRA {3e-4, 1e-3, 3e-3};
  - full {3e-5, 1e-4, 3e-4}.

**7d. Calibration before re-sweeping.** First, 2 diagnostic runs on months: T-full at 1e-4 and T-lora64
at 1e-3, both with 7a–7c. If neither reaches 90% exact match on the validation critical items, we report
to David before any further spend.

### Amendment 8 (ADOPTED, David chose option 1 on 2026-11-29): more training wordings, after the Amendment 7d diagnostic's BEHAVIOR results, before any geometry was examined
**Why.** In the diagnostic (T-full 1e-4, T-lora64 1e-3, months), both runs reached 100% exact match on
training statements. But they reached only 50% (validation) and 75% (test) on held-out wordings of the
counterfactual-critical items, and 0% on N = 3. With only 7 training wordings per direction, the models
memorized sentence patterns instead of generalizing the relation.

**The change.**
- 13 more hand-written wordings per direction: 25 in total, with template 24 = Engels-style, test-only.
- Templates 0–23 are split **18 train / 3 validation / 3 test** (seed 0): train
  [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 16, 18, 19, 20, 21, 22, 23], validation [5, 14, 17], test [1, 9, 15].
- Held-out counterfactual-critical items per validation/test set: 48 (April↔August), 48 (Tuesday↔Friday).
- Everything else in Amendment 7 is unchanged, including the 90% exact-match validity bar on test-set
  critical items at the stopping step.

**Next step.** Rerun the two Amendment 7d diagnostic runs (phase `diagnostic_v2`). If neither reaches 90%
on the validation critical items, we report to David before any further spend.

**Budget.** The gate cap was raised to $60 by David. The item caps now sum to more than the $100
non-reserve budget, which the guard enforces separately.

### Amendment 9 (ADOPTED, David, 2026-11-29): best-validation checkpoint; minimum 200 steps; held-out loss
Made after the `diagnostic_v2` BEHAVIOR results, before any geometry was examined. In those runs, validation
exact match peaked at step 200 (full 1.00, LoRA-64 0.90) and then declined while training continued to the
1,000-step minimum.
- **Minimum steps:** `early_stopping_min_steps` goes from 1,000 to **200**. Patience (5 evaluations × 100
  steps), min_delta (0.01) and the cap (10,000) are unchanged.
- **Primary analysis checkpoint = the BEST validation checkpoint.** This is `best_step`: the last evaluation
  that improved the validation primary metric by ≥ 0.01. It replaces "the stopping step" (7a) everywhere:
  - behavioral validity (B.6.1, ≥ 90% test exact match on critical items at `best_step`);
  - LR selection (validation primary metric at `best_step`; bystander criterion at `best_step`);
  - geometry (swap metrics and classes).
- **Geometry** is now also extracted at every evaluation that sets a new best, so it exists at `best_step`.
  Every 500 steps and the stopping step are still extracted, for trajectories.
- **Controls** train for exactly their seed-matched treatment's `best_step`.
- **Logged (secondary):** held-out answer LOSS, i.e. the mean −log p(answer token) on validation critical
  items, at every evaluation.

### Amendment 10 (ADOPTED, David, 2026-11-29): composed wordings; frame split; novel direction words secondary
Made after a per-template analysis of `diagnostic_v2` on TRAINING and VALIDATION wordings only. The TEST
wordings were not evaluated per template, and stay unseen.
- **What the analysis showed:** every training wording and every validation wording scored 100% exact
  match on critical items, except `Rewind {count} from {x} and you get {y}` (LoRA-64 0.25, full 0.12). On
  the failed items the models gave the forward answer (6/6 and 7/7), because "rewind" never occurs in
  training. The held-out bar was partly measuring GPT-2's knowledge of new direction verbs.
- **The change** (`src/data/generate_gate_calendar_arithmetic_dataset.py`, v3): a wording is a direction CORE
  (6 forward, e.g. "{count} after/later than/past/ahead of/forward from/beyond {x}"; 6 backward, e.g.
  "{count} before/earlier than/prior to/back from/behind/preceding {x}") inside one of 24 sentence FRAMES.
- **Split by FRAME** with seed 20261129, fixed before any v3 data existed:
  - train frames [0, 1, 2, 5, 6, 8, 10, 11, 15, 16, 17, 19, 20, 21, 22, 23];
  - validation [4, 9, 12, 14];
  - test [3, 7, 13, 18].
- Every core occurs in training, so held-out wordings are new phrasings built from known direction words.
- **N = 3** uses test frames only.
- **Sizes (April↔August):** 4,608 training statements. 1,152 validation and 1,152 test statements, of which
  384 each are critical. 192 critical N = 3 items.
- **Secondary, never trained, not part of validity:**
  - Engels' prompt;
  - `novel_direction_words`: plus / minus / add / subtract / rewind / jump / skip / ago / "in N … it will be"
    templates, 80 critical items. This reports lexical generalization separately.
- **Trade-off, stated in advance:** the 90% bar no longer tests understanding of direction words that never
  occur in training. That remains visible through `novel_direction_words`.
- **Next step:** the two Amendment 7d diagnostic runs, repeated as phase `diagnostic_v3`. If neither
  reaches 90% validation exact match on critical items at its best checkpoint, we report to David before any
  further spend.

### Amendment 11 (ADOPTED, directed by David, 2026-11-29): save weights and activations at every checkpoint; rerun seed 0 in the main phase
Made before the main experiment was launched and before any geometry was examined.
- **Weights:**
  - Every run saves its weights at **every evaluation checkpoint** (every 100 steps, plus the stopping step),
    in `checkpoint_weights/step<NNNNN>/`: LoRA adapter files, or a full **fp32** state dict (an fp16 round-trip
    changed WikiText perplexity 55.93 → 56.08 in a reload check, so fp16 is not exact).
  - Step 0 is not saved, because it is the public pretrained `gpt2`.
  - Previously only the final weights were saved. The best-validation checkpoint (Amendment 9) and every
    intermediate model are needed for SAE/BSF experiment C and for any GPT-2 interventions.
- **Activations (the geometry probe set):** extracted at **every evaluation** (`geometry_every_steps` 500 → 100),
  plus at new bests and the stopping step as before. This gives the full trajectory at the evaluation
  resolution.
- **Training is unchanged.** Same data, loss, optimizer, schedule, evaluation, early stopping, and learning
  rates.
- **Seed 0 of each primary arm** (April↔August, Tuesday↔Friday × 4 methods = 8 runs) is **rerun in the
  main (`seeds`) phase**:
  - The `lr_sweep_v2` seed-0 runs saved only final weights and ran at an earlier commit, so they are now
    used **only for learning-rate selection**.
  - All three seeds of every analyzed condition therefore come from the same code and have complete
    checkpoints.
  - Seed-0 controls match the new seed-0 runs. Only `seeds`-phase runs are matchable.
  - The main phase grows from 46 to 54 runs: 36 treatments + 18 controls.
- **Storage:** about 100–110 GB on the Modal Volume (full fine-tuning checkpoints in fp32, about 650 MB each). Volumes include 1 TiB/month free, then $0.09/GiB/month
  (modal.com/pricing, checked 2026-11-29).
