# Finding 08: Pythia-160m forms the month circle by step 1,000, long before it can continue a month sequence; the SAE tracks that formation, the BSF lags by its reconstruction error

**Pre-registered results** of two pre-registrations on `EleutherAI/pythia-160m`, using all 154 public pretraining
checkpoints (steps 0, 1, 2, 4, ..., 512, 1000, 2000, ..., 143000), site L7 (`blocks.6.hook_resid_post`):
- **05** (raw geometry and behaviour; laptop, $0): `scripts/analyze_pythia_calendar_circle_formation.py` →
  `results/pythia_160m_pretraining_calendar_circles/`.
- **06** (SAE and BSF at every checkpoint; Modal A100, **$28.03** in total: sweep $1.69, chain and side jobs $26.24,
  smoke tests $0.10): `scripts/decide_pythia_sae_vs_bsf_across_checkpoints.py` →
  `results/featurizers_pythia_160m_decision/`.

One model, one training run, one layer, one dictionary width. Featurizer seeds are replicated only at the final
checkpoint.

## The question

GPT-2 small gives us only the end of pretraining. Pythia's checkpoints let us watch the calendar circles appear.
- When does the month / day circle form in the raw activations, and is it before or after the model can use the
  sequence?
- Does an SAE or a BSF fitted at each checkpoint show the circle at the same time, and which holds it more compactly?

Definitions (pre-registration 05 §6):
- **CIRCLE** = C1 (cyclic RSA, permutation test), C2 (cyclic fit beats linear fit, bootstrap) and C3 (held-out
  circular probe error below 45°) all pass.
- **Formation step F** = the first of 5 consecutive CIRCLE checkpoints.
- **Behaviour step A** = the first of 5 consecutive checkpoints with sequence-continuation accuracy ≥ 0.90
  ("January, February, March," → "April").

## Result 1: raw activations (pre-registration 05)

| concept | formation F | behaviour A | order | CIRCLE checkpoints | final cyclic fit | final linear fit | final probe error |
|---|---|---|---|---|---|---|---|
| months | **1,000** | 56,000 | GEOMETRY_FIRST | 128 of 154 | 0.768 | 0.698 | 5.7° |
| days of the week | never | never | NEITHER | 1 of 154 (step 59,000) | 0.732 | 0.776 | 14.1° |
| number words (linear control) | never | 24,000 | BEHAVIOUR_FIRST | 0 of 154 | 0.420 | 0.718 | 22.9° |

- **Months:** the circle is present at the first checkpoint after step 512 and at 128 of the 143 checkpoints from
  then on. The model continues month sequences reliably only from step 56,000. The cyclic fit reaches half its final
  value by step 2,000 at every site.
- **Days:** the seven days are arranged about as much like a line as like a circle (C2 fails), so there is no formation
  step. Continuation accuracy reaches 1.0 at some checkpoints but never holds ≥ 0.90 for 5 in a row.
- **Number words** behave as a control should: linear, never CIRCLE.
- Removing the BOS token changed nothing at the four checkpoints checked.
- Pictures: PCA, MDS and UMAP at every checkpoint in `results/manifold_embeddings_pythia_160m_pretraining_calendar_circles/`
  and as videos in `results/manifold_videos/pythia_160m_pretraining_calendar_circles/`.

## Result 2: SAE and BSF at every checkpoint (pre-registration 06)

Sparsity level l = 16 (selected by the pre-registered rule from the final-checkpoint sweep). 344 fits, 340 metric
files. The chain runs backward from step 143,000, each fit warm-started from the next-later checkpoint.

**When does each featurizer show the month circle (Q1)?** The circle is tested on the reconstruction from the
featurizer's selected units.

| featurizer | raw F | featurizer F | lag | outcome | tracks formation | valid fits |
|---|---|---|---|---|---|---|
| SAE (BatchTopK, 6,144 latents) | 1,000 | 1,000 | 0 checkpoints | SAME | yes | 154 of 154 |
| BSF (2,048 blocks of 3) | 1,000 | 4,000 | 3 checkpoints | LATER | no | 151 of 154 |

- The BSF's restricted reconstruction is CIRCLE from step 1,000 as well. Its formation step is 4,000 only because
  its held-out FVU is above the 0.20 validity limit at steps 1,000, 2,000 and 3,000 (0.208, 0.239, 0.236), and an
  invalid checkpoint does not count. Ignoring validity, both featurizers have lag 0.
- This is not a warm-start problem: the cold-started 30M-token BSF at step 4,000 has the same FVU as the chain fit
  (0.200 vs 0.199). Both featurizers reconstruct worst at steps 1,000 to 4,000, the window in which the circle forms.
- Days: no raw formation step, so Q1 is undefined; neither featurizer's reconstruction is CIRCLE at any checkpoint.

**Which featurizer is more compact at the final checkpoint (Q2)?** Pre-registered table row: **S (SAE better)** for
months; **E (equivalent)** for days.

That row should be read with care. Neither featurizer holds 90% of the month variance in 64 units at any seed, so
U90 is at its cap (65) for both, the units comparison is a tie, and "SAE leaner" is 65 × 1 against 65 × 3 dimensions,
which is the cap times the unit size and not a measured difference. The row is decided by geometry preservation: the
SAE's restricted reconstruction keeps the circle in 2 of 3 seeds, the BSF's in 1 of 3. The same ceiling was seen in
GPT-2 (Finding 03 addendum, Finding 07).

**What separates them (descriptive, not pre-registered):** the share of month variance in the best 64 units.

| step | held-out FVU SAE | held-out FVU BSF | month-prompt FVU SAE | month-prompt FVU BSF | share in best 64, SAE | share in best 64, BSF |
|---|---|---|---|---|---|---|
| 0 | 0.102 | 0.173 | 0.171 | 0.243 | 0.88 | 0.91 |
| 1,000 | 0.150 | 0.208 | 0.505 | 0.623 | 0.50 | 0.42 |
| 10,000 | 0.071 | 0.097 | 0.463 | 0.626 | 0.70 | 0.52 |
| 143,000 | 0.031 | 0.038 | 0.471 | 0.572 | 0.58 | 0.50 |

- At initialisation both featurizers put about 90% of the month variance in 64 units (the BSF reaches 90% in 22
  blocks). This is token identity in a random network, not a circle.
- Between steps 256 and 1,000, as the circle forms, the share falls to 0.4–0.5 and the reconstruction error on the
  month prompts rises from about 0.2 to 0.5–0.6. It stays there for the rest of training, although held-out text is
  reconstructed to within 3–4%.
- From step 1,000 on the SAE holds more of the month variance than the BSF at every checkpoint (143 of 143).
- The set of selected units is not stable: its overlap with the final checkpoint's set is below 0.2 through step
  4,000 (SAE) and stays below 0.5 until step 123,000 (SAE) and 140,000 (BSF).

**Controls.**
- **Null chain (10 refits on the unchanged final model):** held-out FVU moves by 0.002, but the overlap of the
  selected unit set with the starting set ranges from 0.41 to 0.80, and the share in the best 64 units rises with every
  refit (SAE 0.62 → 0.67). So unit-set overlap below about 0.8, and slow changes in capture along the chain near the
  end of training, are within what refitting alone produces. The BSF's month circle on the restricted reconstruction
  flips between present and absent across the null refits.
- **Cold starts (steps 0, 512, 4,000, 10,000):** held-out FVU agrees with the chain to within about 0.02. The month circle
  verdict agrees at 7 of 8 comparisons (the cold SAE at step 10,000 fails where the chain fit passes).
- **Step 19,000, days:** a few day prompts have outlier activation norms (up to 230 against about 50); the dip in the
  day-prompt FVU at that checkpoint is this, not a featurizer effect.

Figures: `results/featurizers_pythia_160m_decision/figures/`.

## What this means for the project

- The month circle is an early feature of pretraining: it is there at step 1,000 of 143,000 (the first checkpoint
  saved after step 512, so it formed somewhere between the two) and predates the sequence behaviour by about 55,000
  steps.
- A featurizer fitted at each checkpoint, restricted to its selected units, reports the circle at the same checkpoint
  as the raw activations. That is the RQ4 "tracks formation" result for the SAE; the BSF misses it only on the
  reconstruction-quality rule.
- Neither featurizer isolates the months compactly once the model is trained: about half the month variance is outside
  the best 64 units, and the block structure does not help at this width. This matches GPT-2.
- The pre-registered compactness measure (U90) is uninformative here because it saturates. A future pre-registration
  should use the share captured at a fixed unit count.

## SAE vs BSF on the circle and on the swap (descriptive comparison, 2026-11-30)

Each featurizer is scored on its reconstruction from its selected units, with the same tests as the raw activations.

**Pythia-160m, months, mean over the 142 chain checkpoints from step 1,000 to 142,000:**

| | cyclic RSA | cyclic minus linear RSA | held-out probe error | CIRCLE |
|---|---|---|---|---|
| raw activations | 0.737 | 0.122 | 7.3° | 127 of 142 |
| SAE | 0.730 | 0.192 | 11.3° | 138 of 142 |
| BSF | 0.697 | 0.112 | 14.1° | 125 of 142 |

Seed spread at the final checkpoint is as large as the gap (cyclic RSA: SAE 0.70 / 0.78 / 0.74, BSF 0.61 / 0.82 / 0.79).
In GPT-2 (base model, 3 seeds; pre-registration 03) the two are about equal: raw 0.731, SAE 0.73 / 0.77 / 0.72,
BSF 0.74 / 0.70 / 0.66.

**GPT-2 counterfactual swap (pre-registration 03, `results/sae_vs_bsf_decision/`; 22 fine-tuning checkpoints on the
April/August and Tuesday/Friday chains, one featurizer seed):** both featurizers follow the raw swap score S. SAE:
correlation with raw S 0.99, mean gap 0.02, size 1.04× raw. BSF: correlation 0.98, mean gap 0.05, size 1.21× raw.
Both give NONE on every real-calendar control chain.

## Hypothesis (David, 2026-11-30): BSFs should win on subspace-like concepts, and the months are feature-like

**The idea.** A BSF's unit is a small subspace, so it should have an advantage for concepts that are multidimensional
by nature: a variable that takes many values along a continuous manifold. The calendar months may not be that kind
of concept. They look feature-like: twelve separate items, each of which can be given its own detector. If so, an
SAE is the natural fit, and that would explain why the SAE does at least as well as the BSF here.

**What in our results agrees with it.**
- Finding 03: the public GPT-2 SAE encodes the months as twelve detectors, one per month.
- This finding: the SAE holds more of the month variance than the BSF in its best 64 units at all 143 checkpoints
  from step 1,000 on, keeps the circle more often, and reproduces the raw swap score more closely.
- Pre-registration 03 (GPT-2): no compactness advantage for the BSF on months (outcome E).

**What it does not settle.**
- The months are arranged on a circle in the raw activations, so they are geometrically a low-dimensional subspace
  as well as twelve points. With only twelve values, twelve detectors and one 2-D block can describe the same data;
  our results say which description the trained dictionaries choose, not which one the model uses.
- The BSF also reconstructs ordinary text slightly worse than the SAE at this width (held-out FVU 0.038 vs 0.031),
  so part of its deficit on months may be general, not specific to the concept.

**How to test it.** Compare the two featurizers on a concept with many values on a continuous manifold, where
one-detector-per-value is not available. The prediction is that the BSF's standing relative to the SAE improves
as the concept becomes more subspace-like.
- Board position (pre-registration 05/07 map-forcing): a 2-D map with many cells.
- In language models: numbers over a large range, years, or days of the month (31 values) against months (12) and
  days of the week (7).
- The measure should be the share of concept variance in a fixed number of units, since U90 saturates.

This is a hypothesis recorded after seeing the results, not a pre-registered claim.

## Limits

- One model and training run. PolyPythia seeds (`pythia-160m-seed1..9`) would test whether step 1,000 is typical.
- The checkpoint grid jumps from 512 to 1,000, so the formation step is known only to that interval.
- Checkpoints of one warm-start chain are not independent; no test is run across checkpoints.
- OpenWebText is not Pythia's training text.
