# Finding 07: better featurizer training captures months more fully but can lose their circle

**Pre-registered result** (pre-registration 08, frozen at tag `prereg-08-frozen`; decided by
`scripts/decide_featurizer_improvements_outcome.py` → `results/featurizer_improvements_decision/`). Featurizers are
trained on **raw activations** of GPT-2 small at L7. Runs on Modal, 2026-11-30:
- stage 1 (15 configurations, swap readouts at 6 gate checkpoints): $5.33 + $0.15;
- stage 2 (the winner on 100M tokens): $1.35.

No flags. One featurizer seed.

## The question

Pre-registration 03 found that our SAE and BSF capture months only partially: capture plateaus below 90% at any unit
count (Finding 03 addendum). Which training changes help, without losing what matters for the project?
- **Preserves:** the month circle survives in the reconstruction from the selected units.
- **Tracks:** the featurizer-space swap score follows the raw swap score at the gate checkpoints.

Factors tested:
- active dimensions, 24 vs 48;
- BSF block size, 3 vs 2;
- training data, OpenWebText (owt) vs owt with 5% calendar-rich text (cal5);
- Matryoshka SAE;
- training tokens, 30M vs 100M (stage 2).

## Result

**Winners (pre-registered lexicographic key: preserves, tracks, then capture):**
- **SAE:** BatchTopK, k = 48, OpenWebText (`sae_k48_owt`).
- **BSF:** block size 3, 16 active blocks = 48 dimensions, OpenWebText (`bsf3_l16_owt`).

Both preserve the month circle and track the swap. Their featurizer-space S is within 0.05 of the raw S at all four
treatment checkpoints (the BSF within 0.02), and within 0.05 of 0 at the month controls.

**Factor effects (months, descriptive):**

| change | capture plateau | month-prompt reconstruction error (FVU) | circle preserved? |
|---|---|---|---|
| 24 → 48 active dimensions | +0.03 to +0.14 | −0.07 to −0.19 | gained once (bsf3, owt); otherwise unchanged |
| owt → calendar-enriched data | **+0.09 to +0.20** | **−0.07 to −0.21** | **lost** whenever owt had it (3 of 3 cases) |
| BSF block size 3 → 2 | −0.01 to +0.10 | −0.00 to −0.08 | lost or unchanged (never gained) |
| BatchTopK → Matryoshka SAE | −0.08 | +0.10 | lost |
| 30M → 100M tokens (stage 2) | +0.06 (0.84 → 0.90) | −0.03 | **lost** |

All 13 ranked candidates except `sae_k24_cal5` track the swap, as does the 100M-token refit.

**The trade-off.** Calendar-rich data makes the featurizers capture months much more fully. The SAE with cal5 reaches
90% capture with only 19–25 units, where every owt featurizer is censored at 256. But the reconstruction from those
units no longer keeps the 12 months on a circle. More training tokens push the same way. This matches Finding 03: a
featurizer that captures a concept well can still split it into separate detectors and lose its geometry.

## What this means for the project

- For RQ2/RQ4 (do featurizers keep the manifold?), the answer depends on training. **Capture and geometry
  preservation can pull in opposite directions**, so reporting capture alone would be misleading.
- The two winners (`sae_k48_owt`, `bsf3_l16_owt`) are the candidates for rerunning the checkpoint chains of
  pre-registration 03. That rerun needs its own cost estimate and David's go.

## Caveats

- One featurizer seed: "preserves in ≥ 2/3 seeds" became "preserves in the single seed" (interpretation choice 7).
- U90 is censored at 257 for most configurations, so capture is ranked by the plateau and the month-prompt FVU.
- "Preserves" uses the reconstruction restricted to the statistical 90% support, as in pre-registration 03.
