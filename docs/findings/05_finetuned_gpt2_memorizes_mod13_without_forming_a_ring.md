# Finding 05: fine-tuned GPT-2 memorizes addition mod 13 without forming a ring

**Pre-registered result** (pre-registration 04, frozen at tag `prereg-04-frozen`, Amendment 1; decided by
`scripts/decide_modular_arithmetic_outcome.py` → `results/modular_arithmetic_decision/`). Activations are **raw
activations** of GPT-2 small at L7. Runs: 20 on Modal A100s, 3,000 steps each ($10.86). The local circular probe
(Amendment 1) ran on the laptop. The step-0 sanity check passed (no run ringed at step 0).

## The question

Can fine-tuning make GPT-2 small reorganize the numbers 0–12 from a **line** (how it represents them after pretraining)
into a **ring**, as addition mod 13 requires (12 + 1 = 0)? Is that ring specific to the cyclic task? Arms:
- **mod13:** the real cyclic table; LoRA ranks 4, 16, 64 and full fine-tuning, 3 seeds each;
- **plain addition:** the same numbers on a line (control);
- **scrambled table:** a symmetric, balanced table with no structure (control).

Some sums were held out to test generalization.

## Result

**No ring formed in any of the 20 runs** (D1 NO_RING for every method; D4: neither LoRA nor full fine-tuning forms it).

| | step 0 (base GPT-2) | step 3,000, mod13 runs |
|---|---|---|
| best ring correlation | 0.49 | 0.44–0.60 |
| line correlation | 0.77 | 0.63–0.77 |
| ring − line | −0.28 | −0.27 to −0.15 |

The numbers stay **closer to a line than to a ring**. Training moves them slightly toward a ring (ring − line rises by
0.02–0.14), but nowhere near a ring.

**Behaviour: memorization, no generalization (D2 NEITHER for every method).**
- Trained sums: 99.5–100% correct in every run, reached in 180–325 steps.
- Held-out sums that wrap around (e.g. 9 + 7 = 3): 0–24% correct.
- Held-out sums that do not wrap: 30–37%.

The pre-registered generalization bar is 90%, and the elimination baseline is 58% (62% on wrap items). The models
learned the table as a lookup, not as a cyclic rule.

**Controls behave as expected.**
- **Plain addition:** also memorized; held-out 17–22% (sums that would wrap) and 32–44% (others).
- **Scrambled table:** memorized; held-out about 0%. It erodes the number line most (line correlation 0.77 → 0.42–0.57).

## What this means for the project

- Unlike the calendar (findings 01–02), where GPT-2 already had a month circle, the numbers 0–12 have **no ring to
  start from**, and 3,000 steps of fine-tuning on 13 × 13 facts does not build one.
- This fits "fine-tuning reuses existing geometry rather than building new manifolds" in a small model at this data
  scale. It does not rule out ring formation with more data or steps: held-out accuracy was still rising at step 3,000
  in 2 runs, one mod13 and one plain addition (flagged; no extension, per decision 1 at the freeze).
- The pre-registered timing question (D3: does the ring form before accuracy?) cannot be answered: no ring formed.

## Caveats

- The circular probe (descriptive only) reads the number's angle with 7–14° error in the mod13 runs, but also in the
  controls (10–17° plain, 19–23° scrambled). A linear probe can recover order from a line, so this is not evidence of a
  ring.
- One model, one modulus, a 3,000-step budget.
