# Finding 04: the calendar swap geometry and the swap behaviour start together

**Pre-registered result** (pre-registration 09, frozen at tag `prereg-09-frozen`; decided by
`scripts/decide_gate_dense_timing.py` → `results/gate_dense_timing_decision/`). Activations are **raw activations** of
GPT-2 small at L7 (`blocks.6.hook_resid_post`). Runs: 22 dense-checkpoint reruns on Modal A100s, 2026-11-30, $8.32.

## The question

The gate (pre-registration 01) taught GPT-2 small a counterfactual calendar in which April and August swap places, and
found that the month circle in its activations swaps too. It evaluated every 100 steps, and by step 100 both the
geometry and the behaviour had already moved. So the question "does the geometry change before the behaviour?" was
unanswerable. Pre-registration 09 reran the same runs with checkpoints every 10 steps up to step 200 (then every 25 to
500, then every 50).

## Result

**Primary test (Q2): no consistent order.** Each measure's first departure from its own control band:

| order (12 April↔August runs) | runs |
|---|---|
| geometry first | 6 |
| same checkpoint | 2 |
| behaviour first | 4 |

Exact two-sided sign test p = 0.75. Both onsets fall at **steps 30–90** in every run (geometry 30–80, behaviour
30–90), i.e. within a few dozen steps of each other. At 10-step resolution, the swap in the representation and the
swap in the answers start **together**.

**Secondary comparisons (same pre-registered rules):**

| comparison | outcome | geometry first / tie / behaviour first | p |
|---|---|---|---|
| Q1, the brief's pair: geometry onset vs 90% accuracy | geometry precedes | 12 / 0 / 0 | 0.0005 |
| S3: half of final geometry vs half of final accuracy | geometry precedes | 9 / 2 / 1 | 0.02 |
| S1: both swapped months individually above their band vs behaviour onset | behaviour precedes | 0 / 0 / 11 | 0.001 |
| S2: cyclic fit vs behaviour onset | behaviour precedes | 1 / 2 / 9 | 0.02 |
| S4: geometry onset vs answer-loss onset | no consistent order | 1 / 4 / 7 | 0.07 |

How to read these together:
- **Q1 was expected** (pre-registration 09 §1.2): it compares the *start* of the geometry change with the *near-end*
  of learning (90% correct), so it says nothing about which comes first.
- **The half-way points (S3) favour geometry**: the representation gets half-way to its final swap a little before the
  answers get half-way to theirs.
- **Stricter geometry criteria lag behaviour** (S1, S2): requiring each swapped month to move on its own, or the
  circle's cyclic fit to change, takes longer than the first rise in correct answers.

**Tuesday↔Friday (descriptive):** as in the main gate, the day circle does not swap (no geometry onset in 6 of 6 runs)
while the behaviour is learned (90% accuracy at steps 350–450).

## Caveats

- Four runs reached the 1,200-step cap before early stopping (flagged; their onsets are far earlier, so the cap does
  not affect the onset comparison).
- The first decision run excluded every run because of a loader bug (the trainer nests settings under `"config"` in
  `config.json`). The bug was fixed (commit a711f19) without changing any rule, and the decision was rerun.
- 12 runs, one model, one counterfactual pair: the sign test has little power to detect a small, consistent lead.
