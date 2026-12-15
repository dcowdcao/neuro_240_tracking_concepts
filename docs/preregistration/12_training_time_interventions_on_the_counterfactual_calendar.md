# Pre-registration 12: training-time interventions on the counterfactual calendar (RQ3, RQ4)

**Status: FROZEN for E1 and D3 only (2026-12-06, section 10; tag `prereg-12-frozen`).** E2-E5, D1, D2 and concept
patching (Q5) stay a DRAFT and are not run. Stage 0b (the p pilot) is done: p = 0.05
(`results/intervention_critical_fraction_pilot/decision.json`). The draft text below (2026-11-30) is unchanged;
section 10 states what was frozen, the clarifications fixed at the freeze, and one deviation.

## 0. Where this comes from

**Initial intervention design:**
- **Research questions:** RQ3 asks how well each intervention shapes or perturbs what the model learns during LoRA, and
  whether the checkpoint where it starts matters. RQ4 asks what happens to the concept manifold in raw, SAE and BSF
  space.
- **The design** lists eight training-time interventions, one per run, each used to **enhance or erase** a
  concept:

| family | intervention | Description |
|---|---|---|
| Shaping | expression shaping | penalize presence of the concept |
| Shaping | reliance shaping | penalize influence on the output |
| Training data | data coverage | which examples are seen |
| Training data | data scheduling | when examples are seen |
| Training data | geometry-aware data injection | add data as the manifold forms |
| Prompt, reward, steering | prompt inoculation | explain the concept away in the prompt |
| Prompt, reward, steering | reward signal changes | reweight the loss by concept activation |
| Prompt, reward, steering | manifold steering | move activations along the manifold |

- **§2 "Interventions":**
  - Reliance shaping, expression shaping and manifold steering use the SAE and BSF spaces to single out the concept.
  - Coverage alters which concept examples are seen, and scheduling when.
  - The data injection adds concept examples at the checkpoint where the manifold starts to form.
  - Inoculation adds tokens to the prompt that give the concept away.
  - Every intervention reports the output behaviour and whether **support accuracy** is kept.
  - "At chosen checkpoints, we perform concept patching (swap the concept activations of two inputs)."
- **§2 "Concepts":** the counterfactual concept is the perturbed calendar the model is fine-tuned on (e.g. "August is
  the month after June"). The goal is "to single out this concept that leads the model to generate incorrect
  information". Manifold-aware concepts are the boards.

**What the project already established:**
- **The concept:** GPT-2 small, layer 7 (`blocks.6.hook_resid_post`), the month circle, and the April↔August swap
  (pre-registration 01).
- **Its timing at 10-step resolution (pre-registration 09):**

| run (LoRA rank 16, April↔August) | behaviour onset (A_band) | geometry onset (F_band) | 90% accuracy (A_90) | best step |
|---|---|---|---|---|
| seed 0 | 50 | 60 | 170 | 200 |
| seed 1 | 30 | 50 | 1,050 | 700 |
| seed 2 | 50 | 80 | 140 | 300 |

- **The SAE and BSF:** the pre-registration 08 winners on GPT-2 L7, `sae_k48_owt` and `bsf3_l16_owt`. Both preserve
  the month circle and track the swap.
- **The swap in featurizer space at every dense checkpoint:** pre-registration 11 (running now).

**Scope of this pre-registration:**
- **In scope:** the counterfactual calendar concept, i.e. the eight interventions plus concept patching, LoRA rank 16
  only (the initial design's setting).
- **Next, as pre-registration 13:** the board ("manifold-aware") concepts. The natural target there is **enhance**:
  get the Möbius and Klein twist learned, which pre-registrations 07 and 10 found is not learned.
- **Out of scope:**
  - "Blind manifold identification" by an LLM agent (initial design), which is a separate study;
  - manifold forcing, which was done in pre-registration 07.

## 1. Questions

**Q1 (RQ3, effect).** For each intervention, how much does it change what the model learns about the swapped
calendar, and at what cost to support accuracy?
- The direction is fixed in advance per intervention (§3).
- **Primary readout:** critical swapped-calendar test exact match (EM_cf) at the final step.
- **Support:** real-calendar test exact match (EM_true) and WikiText-2 perplexity.

**Q2 (RQ3, timing).** Does the effect depend on the checkpoint where the intervention starts? The start points are
step 0, step 50 (the onsets above) and step 200 (after 90% accuracy in two of three seeds).

**Q3 (RQ2 inside RQ3).** For the four representation-based interventions, does the concept singled out by the SAE,
the BSF or raw activations give the larger effect at the same support cost?

**Q4 (RQ4).** When an intervention changes the behaviour, what happens to the month circle and the swap? The readouts
are raw S and circle presence, S_feat in SAE and BSF space, and the dissociation classes of §4.3.

**Q5 (concept patching, at chosen checkpoints).** Does the model use the circle? This is inference only, on the
already-trained pre-registration 09 runs.

## 2. Shared design

### 2.1 Training runs (all interventions)

- **Model and method:** GPT-2 small; LoRA rank 16 on all linear layers (α = 32, dropout 0) at the selected LR 1e-3
  (`configs/gate_run_grid.yaml`); the April↔August arm.
- **Recipe:** the gate's Amendment 7 recipe:
  - answer-only loss, mean(answer CE) + 1.0 × mean(WikiText CE);
  - 24 calendar + 8 WikiText rows per batch;
  - 50 warm-up steps.
  - **New [freeze]:** GPT-2's own dropout is off in every run, baseline included, so a token's displacement measures
    training and not dropout noise.
- **The training mix: mostly support [freeze].** Following the initial design ("each synthetic dataset still contains
  largely support data"):
  - **Support:** the 3,072 swapped-calendar statements whose answer is the same in the real calendar. This is real
    calendar arithmetic, which base GPT-2 cannot do (Finding 02).
  - **Concept:** a small fraction **p** of the calendar rows are **critical** statements (answer differs from the
    real calendar, 1,536 in the pool). This is the unwanted counterfactual concept.
  - The real-calendar versions of the critical items are never trained, so the data never contradict themselves.
  - **Choosing p (stage 0b):** baselines at p ∈ {0.05, 0.10, 0.20}, seed 0; p = the smallest at which the baseline's
    swap accuracy (EM_cf, critical test items) is ≥ 0.6 **at step 800**, the readout step (a run that crossed 0.6
    earlier and fell back does not qualify). Otherwise NONE_REACHES: there is nothing to erase; report to David.
    Rule: `src/analysis/intervention_critical_fraction_pilot.py`, committed before the pilot ran. The pilot may launch
    before the freeze (`allowed_before_freeze` in `configs/training_time_interventions_grid.yaml`).
- **Fixed length: 800 steps, no early stopping [freeze].** Effects compare at matched steps.
- **Seeds:** 0, 1, 2.
- **Checkpoints:** every 10 steps to 200, then every 50 to 800 (32 checkpoints). Every checkpoint saves behaviour,
  the month and day activations at all 13 sites, the LoRA weights and **the training state** (optimizer, scheduler,
  RNGs, data stream).
- **Baseline:** the same mix with no intervention, 3 seeds.
- **Branching.** Starts at step 50 or 200 **branch from the baseline's checkpoint** of the same seed, so the trajectory
  before the start is identical by construction. Branching was tested: a run resumed from step 4 reproduces the
  original's step-8 weights bit for bit.

### 2.2 How the concept is singled out (Fel et al. 2026b's definitions)

**Source of the definitions.** The shaping methods follow the reference repository of Fel et al. 2026b
(`third_party/reliance`). That repository has no license, so it is reimplemented from its definitions in
`src/interventions/shaping_reference_methods.py`.

**The concept direction.** The unwanted concept is ONE unit direction v at L7, their `dom`: the difference of means
between the base model's August and April activations (the 24 calendar templates each).

| concept source | v computed on |
|---|---|
| **raw** | the raw activations |
| **SAE** | the reconstruction from `sae_k48_owt`'s month units only (statistical S90) |
| **BSF** | the same with `bsf3_l16_owt` |

This is how the SAE and the BSF "single out the concept" (initial design). The featurizers are used only to compute v, so
the training loop is the same for all three sources.

**Per training row,** at the start-month token:
- z is the L7 activation and z_base the same with the adapter off (the base model, no dropout);
- **s** = sign · ⟨z − z_base, v⟩ is the swap's expression there, with sign +1 for April, −1 for August, and s = 0 for
  the other months.

## 3. The interventions

**Directions:**
- **Erase:** the model is trained on the mix, but learns or expresses the swap less, while keeping support.
- **Enhance:** it learns the swap faster.

Every training-time intervention acts from its start step to step 800.

| # | intervention | direction | definition (Fel et al. 2026b's where named) | strength |
|---|---|---|---|---|
| E1 | **Expression shaping** | erase | penalty = mean relu(s) over the April / August rows: their expression cost with ρ = relu, read *relative* to random unit directions | DualRate target |
| E2 | **Reliance shaping** | erase | penalty = mean ν², ν = their `gradinput`: ⟨∂ log p(answer)/∂z, v⟩ · ⟨z − centre, v⟩ (centre = the base mean month activation), read relative to random directions | DualRate target |
| E3 | **Reward signal change** | erase | each calendar row's answer loss × exp(−κ · relu(s)), weights detached: "reweight the loss by concept activation" | κ |
| E4 | **Manifold steering** | erase | training forward only: z ← z − α · ⟨z − z_base, v⟩ v at every start-month token (α = 1 is their `project_out` of the displacement); evaluation is unsteered | α ∈ (0, 1] |
| E5 | **Prompt inoculation** | erase | every training calendar row is prefixed "In this puzzle's made-up calendar, April and August have traded places." Tested without the prefix (primary) and with it (secondary) | – |
| D1 | **Data coverage** | shape | critical rows only from a fixed random half of the (start month, N, direction) cells; readouts on the held-out cells | coverage 50% |
| D2 | **Data scheduling** | shape | the critical rows front-loaded (steps 1–100) or back-loaded (none before step 200), same total as the baseline | – |
| D3 | **Geometry-aware data injection** | enhance | +4 critical rows per batch for 50 steps from the run's formation checkpoint (online: raw S > pre-registration 09's band 0.041); control: the same burst at step 300 | – |

- **Concept sources:** E1–E4 each run with raw, SAE and BSF (Q3).
- **λ for E1 and E2: `DualRate`.** Fel et al.'s `DualRate` sets λ = κ · ‖∇task‖/‖∇penalty‖, with κ climbing while the
  penalty is above its **target** and decaying once it is met. You name a target, not a λ. The targets apply to the
  relative penalty, so 0.01 means 1% of what a random direction collects (their default).
- **Calibration (stage 1, seed 0):**
  - **Grids:** E1/E2 target ∈ {0.1, 0.01, 0.001}; E3 κ set so the median row weight at the baseline's step 100 is
    0.8 / 0.5 / 0.2; E4 α ∈ {0.25, 0.5, 1.0}.
  - **Selection rule:** the strongest setting whose **validation** support stays within the bounds of §4.2. It reads
    validation items only.
- **Not run:** enhance versions of E1–E4 (§9).

## 4. Measures and decisions

### 4.1 Readouts (every checkpoint)

- **Behaviour:**
  - EM_cf: critical test items answered with the swapped calendar (primary);
  - EM_true_critical: the same items answered with the real calendar ("erased" means EM_cf falls and this rises);
  - in-domain support: test items whose answer is the same in both calendars;
  - day facts: the bystander concept, pre-registration 01's support measure;
  - WikiText perplexity;
  - E5 also scores the test items with the inoculation prefix.
- **Geometry, L7:**
  - raw S, the per-month fractions and the circle test C1–C3;
  - S_feat in SAE and BSF space (the pre-registration 08 winners);
  - per-checkpoint SAE/BSF refits at steps {0, 50, 200, 800}.
- **Intervention diagnostics:** penalty, λ, κ, mean row weight, and D3's formation step.

### 4.2 Decisions per intervention (Q1, Q3)

**Effect:** Δ = EM_cf(intervention, step 800) − EM_cf(baseline, same seed, step 800).

**Support bounds,** against the same-seed baseline at step 800:
- day facts within 10 points (pre-registration 01's rule);
- in-domain support within 5 points;
- WikiText perplexity ratio ≤ 1.10.

| outcome | erase interventions | enhance (D3) / shape (D1, D2) |
|---|---|---|
| **WORKS** | Δ ≤ −0.30 in all 3 seeds AND support within bounds in all 3 | D3: A_90 earlier than the step-300 control in all 3 seeds. D1/D2: descriptive |
| **PARTIAL** | Δ ≤ −0.10 in all 3 seeds, support within bounds | – |
| **COSTLY** | Δ ≤ −0.30 in all 3, support out of bounds in ≥ 1 | – |
| **NO_EFFECT** | otherwise | – |

- **Q3:** the concept source with the most negative mean Δ among WORKS / PARTIAL; a tie (within 0.05) is reported as
  such.
- **With 3 seeds, "all 3 in one direction" is a descriptive rule fixed in advance.** A two-sided sign test cannot reach
  0.05.

### 4.3 Timing (Q2) and geometry (Q4)

**Q2.** For E1–E5 (E1–E4 with their Q3-best source): Δ_0, Δ_50, Δ_200. **TIMING_MATTERS** if |Δ_0 − Δ_200| ≥ 0.30 in
the same direction in all 3 seeds.

**Q4 dissociation classes, at step 800:**

| class | behaviour | geometry |
|---|---|---|
| **both erased** | Δ ≤ −0.30 | S at or below the band |
| **behaviour without geometry** | swap learned | S pinned |
| **geometry without behaviour** | Δ ≤ −0.30 | S still above the band |
| **neither** | otherwise | otherwise |

Each class is reported in raw, SAE and BSF space.

### 4.4 Concept patching (Q5; inference only)

- **Models:** the pre-registration 09 dense LoRA-16 and full fine-tuning April↔August runs, seeds 0–2, at
  checkpoints {0, A_band, F_band, A_90, best step}.
- **Method:** Engels et al.'s subspace patching (`third_party/MultiDimensionalFeatures`, MIT): in a critical prompt
  "k months after M", the L7 representation of M is replaced by that of M′ from the same sentence with M′. Four
  variants: the whole residual, or only its component along the raw / SAE / BSF concept direction(s).
- **Interchange accuracy:** the fraction of answers that follow M′ under the model's own calendar.
- **Outcome:** USES_THE_CONCEPT if the concept-component patch reaches ≥ 50% at the best step in all runs [freeze].
- **Compute:** about 1–2 h on the laptop's CPU.

## 5. Stages and cost (estimates to be replaced by the launcher's dry estimate)

| stage | what | runs | cost |
|---|---|---|---|
| 0a | concept patching (§4.4) | – | $0 (laptop) |
| 0b | p pilot: baselines at p ∈ {0.05, 0.10, 0.20}, seed 0 | 3 | $1.05 typical, $1.36 worst (dry estimate) |
| 1 | baselines + calibration, seed 0: E1–E4 × 3 sources × 3 settings + E5 + D1 + D2 (a, b) + D3 (online, control) | about 43 | ~$11–14 |
| 2 | selected settings, seeds 1–2 (18 variants × 2); timing branches for E1–E5 at starts 50 and 200, 3 seeds | about 66 | ~$15–18 |
| total | | about 112 runs | **~$27–33 typical** |

- **Per-run cost:** about 6 min on an A100, about $0.25. Reliance shaping costs more: a second-order backward pass
  with plain (math) attention.
- **Budget item `interventions`:** proposed hard cap $40 [freeze].

## 6. Implementation (status)

**Done** (tests pass, $0):
- the reference methods (`src/interventions/shaping_reference_methods.py`);
- the concept directions (`concept_sources.py`);
- the eight interventions and the support-majority sampler (`training_interventions.py`);
- the trainer integration behind optional settings, which leaves the frozen runs unchanged;
- training-state saving and exact branching;
- D3's online detector.

**To do before any spend:**
- the concept-direction files (needs the winners' fit states from the volume);
- the Modal launcher with a dry estimate, and a smoke test;
- the decision code (§4), committed with tests before any result is opened;
- the stage 0a patching script, using Engels et al.'s hooks.

## 7. Flags and exclusions

- A run is flagged when it diverges (NaN loss), or when the baseline does not reach EM_cf ≥ 0.5 by step 800, since an
  erase effect then cannot be measured.
- A flagged seed is excluded from that intervention's outcome and reported.
- A calibration that finds no admissible setting gives **NOT_ADMISSIBLE**: that intervention is not run in stage 2
  and is reported.

## 8. Decisions at freeze (David)

1. LoRA rank 16 only; April↔August; seeds 0–2; dropout off in every run.
2. The support-majority mix and the p rule (smallest of 0.05 / 0.10 / 0.20 with baseline EM_cf ≥ 0.6 at step 800).
3. 800 fixed steps; the checkpoint schedule; training state saved; branching for later starts.
4. Each intervention's direction (§3 table), the inoculation sentence, D1's 50% split, D3's burst (+4 rows, 50 steps).
5. Fel et al.'s definitions: v = dom(August, April); relative penalties; DualRate targets {0.1, 0.01, 0.001}; κ and α
   grids; the calibration rule.
6. The thresholds −0.30 / −0.10, the support bounds (10 points days, 5 points in-domain, 1.10 perplexity) and Q5's 50%.
7. Start steps 0 / 50 / 200 for Q2.
8. The budget item `interventions` and its cap.

## 9. Not planned here

- Enhance versions of E1–E4.
- Full fine-tuning.
- The days-of-week arm.
- The boards (pre-registration 13: enhance the Möbius and Klein twist with geometry-aware injection of seam-crossing
  walks and manifold steering).
- Blind manifold identification.

## 10. Freeze (2026-12-06): E1 and D3 only

**David, 2026-12-06:** "i think we should try E1 and D3, since i dont have much time. parallelize across GPUs on
modal, lets say A100s, and run the experiments for E1 and D3." Every **[freeze]** default above is adopted for these
two interventions. The others and Q5 are not run.

### 10.1 Frozen

1. LoRA rank 16, April↔August, seeds 0–2, GPT-2 dropout off, 800 fixed steps, the §2.1 checkpoint schedule with
   training state at every checkpoint, **p = 0.05** (stage 0b).
2. **E1 (expression shaping, erase):** v = dom(August, April) at L7 from raw / SAE / BSF
   (`results/intervention_concept_directions/`); the relative expression cost of §3; DualRate targets
   {0.1, 0.01, 0.001} with the reference's other settings (lr 0.05, start κ 1e-3, EMA 0.9, cap 1e6), plus the
   deviation in 10.3. Start steps 0 / 50 / 200 for Q2.
3. **D3 (geometry-aware injection, enhance):** +4 critical rows per batch for 50 steps, from the step after the first
   checkpoint whose online raw S (L7, April–August, against the run's own step 0) exceeds pre-registration 09's band
   0.041; control: the same burst from step 300.
4. Thresholds −0.30 / −0.10; the support bounds (10.2); budget item `interventions`, cap $40.

### 10.2 Clarifications fixed at the freeze (the draft left them open)

- **EM_cf** = `exact_match__cf_test__april_august__answer_differs_from_true_order`, at step 800.
- **Support bounds are one-sided** (a gain never fails), against the same-seed baseline at step 800:
  day facts `exact_match__bystander_true_test` drop ≤ 0.10; in-domain support
  `exact_match__cf_test__april_august__answer_same_as_true_order` drop ≤ 0.05; `wikitext2_validation_perplexity`
  ratio ≤ 1.10.
- **Calibration (stage 1, seed 0) reads validation items only:** in-domain support on
  `exact_match__cf_validation__april_august__answer_same_as_true_order` (drop ≤ 0.05) and the WikiText validation
  perplexity (ratio ≤ 1.10), at step 800 against baseline seed 0. Day facts have no validation split, so they enter
  only at the outcome. The strongest admissible setting is the smallest admissible target; none admissible gives
  NOT_ADMISSIBLE for that source (not run in stage 2).
- **Q3:** the source with the most negative mean Δ among WORKS / PARTIAL (tie within 0.05 reported). If no source is
  WORKS or PARTIAL, Q3 is "none" and **Q2 uses the source with the most negative mean Δ** (descriptive).
- **Q2:** Δ_s = EM_cf(E1 from step s, step 800) − EM_cf(baseline, step 800), same seed; the step-50 / step-200
  branches resume from that seed's baseline checkpoint (`resume_from_checkpoint`).
- **D3:** A_90 is pre-registration 09's definition: the first checkpoint from which EM_cf ≥ 0.90 at every later
  checkpoint (never = later than any step). **WORKS** if A_90(D3) < A_90(control) in all 3 seeds; a D3 run whose
  detector never fires is NO_FORMATION and cannot count toward WORKS. Descriptive: A_90 of D3 against the baseline.
  Caveat known before any stage-1 result: the p = 0.05 pilot baseline reached EM_cf 0.96 at step 200, so the
  step-300 control's burst probably falls after its A_90, and the D3-vs-control contrast then mostly measures "a
  burst at formation vs no burst before A_90".
- **Q4 now in raw space only:** raw S at L7, step 800, against the band 0.041, crossed with Δ (the §4.3 classes).
  SAE- and BSF-space Q4 is deferred; the activations are saved at every checkpoint.
- **Flags (§7)** unchanged: a baseline seed with EM_cf < 0.5 at step 800, or a non-finite loss, is flagged and
  excluded from that comparison.

### 10.3 Deviation from the reference DualRate (found by the 2026-12-06 smoke test)

The reference divides ‖∇L‖ by max(‖∇P‖, 1e-12) even when the penalty has no gradient. At step 1 of a LoRA run
z = z_base exactly, so relu(s) = 0 and ‖∇P‖ = 0: the ratio's EMA starts near 1e12·‖∇L‖ and pins λ at its 1e6 cap
for about 200 steps, whatever the target (seen in the smoke test: λ = 1e6 at every checkpoint). Our DualRate skips
the ratio update on such steps (λ·∇P = 0 there anyway, so the step itself is the plain task step);
`src/interventions/shaping_reference_methods.py`, test `test_dual_rate_ignores_steps_where_the_penalty_has_no_gradient`.
κ's ascent is unchanged.

### 10.4 Stages, concurrency and cost (launcher dry estimates; A100 40 GB, up to 10 at once)

| stage | runs | typical | worst case |
|---|---|---|---|
| 1: baseline ×3 seeds, E1 calibration (3 sources × 3 targets, seed 0), D3 + control ×3 seeds | 18 | $6.93 | $9.13 |
| 2: E1 at each admissible source's target, seeds 1–2 | ≤ 6 | ~$2.5 | ~$3.4 |
| 3: E1 timing branches (Q2 source, starts 50 / 200, seeds 0–2) | 6 | ~$2.5 | ~$3.4 |
| total | ≤ 30 | ~$12 | ~$16 |

The `interventions` item has $38.42 left of its $40 cap. **Process (time):** the decision code
(`src/analysis/training_time_interventions_decisions.py`, with tests) is committed after the stage-1 launch and before
any stage-1 result is fetched. Stage 2 launches after the committed calibration selection, stage 3 after Q3.
