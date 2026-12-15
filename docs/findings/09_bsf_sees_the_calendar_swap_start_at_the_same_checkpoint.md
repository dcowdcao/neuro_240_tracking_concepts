# Finding 09: the BSF sees the calendar swap start at the same checkpoint as the raw activations; the SAE tracks it but its onset wobbles

**Pre-registered result** (pre-registration 11, frozen at tag `prereg-11-frozen`; decided by
`scripts/decide_featurizer_space_dense_timing.py` → `results/featurizer_space_dense_timing_decision/`).

- **Runs:** Modal, 2026-11-30. The first launch was interrupted by a client disconnect ($6.57); a detached resume
  finished it ($4.89). The two together cost $11.46.
- **Featurizers:** the two pre-registration 08 winners, fitted on **raw activations** of GPT-2 small at L7:
  - SAE: `sae_k48_owt`, BatchTopK, k = 48;
  - BSF: `bsf3_l16_owt`, blocks of 3, 16 active.
- **Seed:** seed 0 only (scope B), so every result is descriptive.

## The question

Pre-registration 09 showed that, at 10-step resolution, the April↔August swap appears in the raw activations at
steps 30–90, at the same time as the swapped answers. The SAE/BSF chains of pre-registrations 03 and 08 only exist
every 100 steps, after the swap has started.

Here, one SAE and one BSF were fitted at every dense checkpoint 10, 20, …, 200 of four April↔August runs (LoRA ranks
4, 16 and 64, and full fine-tuning) and two real-calendar controls:
- each fit starts from the base fit and is trained on 5M tokens;
- one more fit on the unchanged base model gives step 0;
- the swap score S was then measured in each featurizer's month reconstruction (its selected units only).

## Result

| featurizer | Q1: does the swap start at the same checkpoint as in raw activations? | Q2: does S follow the raw S at every checkpoint? |
|---|---|---|
| **BSF** | **SAME_ONSET**: the same checkpoint in 4 of 4 runs (steps 60, 60, 60, 40) | **TRACKS**: 80 of 80 checkpoints, max \|S_BSF − S_raw\| = 0.054 |
| **SAE** | **MIXED**: same in 2, 20 steps earlier in 1 (LoRA 4), 30 steps later in 1 (full) | **TRACKS**: 80 of 80, max deviation 0.082 |

- **Noise bands.** The SAE's noise band, from the controls and the refit on the base model, is wider than the BSF's:
  B_feat = 0.065 vs 0.048. Each refit moves the SAE's month geometry more, and that blurs its onset.
- **Secondary supports.** With the geometric support and the full reconstruction, the SAE onsets are again same or
  earlier, never more than 30 steps off. The BSF is reported in the decision file.

## What this means for the project

- **RQ2.** At the resolution where the swap actually starts, the BSF's month subspace shows the representation change
  at the same checkpoint as the raw residual stream. The SAE shows the same change, but less precisely in time. This
  is the first direct support in this project for the initial design's expectation that BSFs capture concept manifolds more
  faithfully than SAEs (on timing, not on capture).
- **Interventions (pre-registration 12, draft).** The BSF is the better candidate for singling out the concept at
  early checkpoints.

## Caveats

- Seed 0 only: 4 treatment runs, so the outcomes are pre-registered descriptive labels, not significance tests. The
  smallest possible two-sided sign-test p is 0.125.
- Every fit starts from the base fit (pre-registration 08's recipe), not from the previous checkpoint. Refit noise is
  therefore the same at every step, rather than accumulating.

## The month circle at the dense checkpoints (descriptive)

Pre-registration 01's C1–C3 circle test was run at every checkpoint 0–200 of the six runs, locally ($0;
`results/featurizer_space_dense_timing_circles/circles.json`). The featurizer columns are the reconstruction from the
selected units:

| space | circle present: 4 treatment runs (84 checkpoints) | 2 controls (42) |
|---|---|---|
| raw activations | 81 (fails once per LoRA run, at step 40 or 50, right at the swap onset) | 42 |
| BSF (`bsf3_l16_owt`) | **84** (also at the 3 checkpoints where raw fails) | 42 |
| SAE (`sae_k48_owt`) | 71 (lost at 11 checkpoints where raw has it) | 42 |

**Where the SAE loses the circle:**
- **Full fine-tuning:** most of the losses, at 8 checkpoints between steps 80 and 180.
- **LoRA 64:** 2 checkpoints (steps 50 and 200).
- **LoRA 16:** 1 checkpoint (step 140).

The BSF keeps the circle at every checkpoint of every run. This matches Findings 03 and 07: the SAE tends to split the
months into separate detectors, while the BSF keeps them as a subspace.
