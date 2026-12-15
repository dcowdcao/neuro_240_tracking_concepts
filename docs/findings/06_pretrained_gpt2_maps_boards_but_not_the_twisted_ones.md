# Finding 06: fine-tuned GPT-2 maps flat, cylinder and torus boards, but not the twisted ones

**Pre-registered result** (pre-registration 10, frozen at tag `prereg-10-frozen`; decided by
`scripts/summarize_board_lora_experiment.py` → `results/board_lora_decision/`). Activations are **raw activations** of
GPT-2 small. Primary site: L7 (`blocks.6.hook_resid_post`). Runs: 10 on Modal A100s, 2026-11-30, $11.36. No flags; the
step-0 sanity check passed (no board structure before training).

## The question

Pre-registration 07 trained small 2-layer transformers **from scratch** on random walks over five 8×8 boards, with half
the squares hidden ("map-forcing"):
- flat grid, cylinder and torus formed correct maps, seams included;
- the Möbius band and the Klein bottle were represented like their untwisted twins (cylinder and torus).

Here **pretrained GPT-2 small** is fine-tuned on exactly the same walks:
- **Labels:** 64 brand-new tokens as square labels, so the squares carry no pretrained meaning.
- **Methods:** LoRA rank 16 (plus the 64 new token rows) and full fine-tuning.
- **Training:** 3,000 steps, with 20% WikiText rows to prevent forgetting.

Does pretraining help, especially with the twist?

## Result

**Same pattern as from scratch.** D1 outcome M ("mixed", reported per board) for both methods:

| board | map at L7 (own board selected) | held-out moves inferred, LoRA / full (of 8) | seam-crossing moves inferred |
|---|---|---|---|
| flat grid | yes, both methods | 8 / 7 | (no seam) |
| cylinder | yes, both | 8 / 6 | yes |
| torus | yes, both | 8 / 7 | yes |
| Möbius band | **no**: looks like a cylinder | 2 / 2 | no |
| Klein bottle | **no**: looks like a torus | 5 / 3 | LoRA yes, full no |

- **The map lives in the middle layers.** On the correctly mapped boards, the own board is selected at almost every
  layer from L1–L5 up to L11–L12. It is selected in the embedding only for LoRA on the torus. In the from-scratch
  models (07), the map was in the embedding.
- **The twist is not learned.** Pretraining does not fix the flip: Möbius and Klein are "gluing confused" in both
  methods. The one exception is full fine-tuning on the Möbius band, where the own board ranks first but not
  significantly, and the board is still not selected.
- **Geometry first (descriptive).** On the mapped boards, the map forms before 90% seen-move accuracy:
  - formation at steps 75–400, accuracy at 150–400;
  - 5 of 6 models geometry first and 1 simultaneous;
  - pooled sign test p = 0.06; per-method D2 needs 6 models, so it is INSUFFICIENT by construction.
- **No forgetting.** WikiText perplexity fell from 81 to about 34 (ratio 0.41–0.43). WikiText was part of the training
  mix, so this rules out forgetting rather than showing a gain.

**Pretrained vs from scratch (Q4', paired with each 07 twin at the same step, 3,000):** no consistent change
(NO_CONSISTENT_PAIRED_CHANGE).
- **LoRA:** matches its twins almost exactly.
- **Full fine-tuning:** infers fewer held-out moves than its twins on all 5 boards (sign test p = 0.06; edge-level
  McNemar p = 0.016, which is anti-conservative because edges of one model are not independent).

**LoRA vs full (Q5, descriptive):** LoRA infers more held-out moves (4 boards better, 1 tied).

## What this means for the project

- A pretrained transformer under the same data pressure builds the **same maps** as a small model trained from scratch,
  and hits the **same wall on the twisted gluings**. The Möbius/Klein failure seems to come from the data (walks
  rarely disambiguate the flip), not from model size or pretraining.
- LoRA rank 16 is enough to build a new map in GPT-2's middle layers, which is relevant for the initial design's question of
  how LoRA encodes new geometry.
- Next steps worth considering (each needs its own pre-registration and cost):
  - make the twist visible in the data: more seam-crossing walks, or local direction labels;
  - interventions on the formed maps (RQ3).

**See also (2026-12-02):** Finding 11 records David's observation that the two unlearned boards are exactly the
non-orientable ones, with a proposed test (sheared torus, projective plane).

## Caveats

- One seed per (board, method): every paired contrast is descriptive (5 of 5 pairs gives at best p = 0.0625).
- 3,000 steps, about 1.9 passes over the training walks (07 trained for 12.8 passes). The secondary comparison with the
  twins' step 20,000 gives the same conclusion.
- 10 interpretation choices were fixed in the analysis code (commit 3a9e36c) before any result was opened; they are
  listed at the end of the decision report.
