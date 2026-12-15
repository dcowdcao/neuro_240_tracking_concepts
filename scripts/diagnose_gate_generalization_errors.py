"""What KIND of error does a fine-tuned gate model make on the secondary held-out sets? ($0, CPU, behaviour only.)

For `novel_direction_words` and `n3_generalization` (both never trained, neither part of the validity bar) this
classifies each prediction (top-1 token) as:
  correct                 the swapped-calendar answer
  opposite_direction      the answer you get by counting the other way in the swapped calendar
  one_step / two_step     (N=3 items) the answer for 1 or 2 steps in the right direction in the swapped calendar
  real_calendar           the real-calendar answer (only counted where it differs from the swapped answer)
  start_value             the month/day mentioned in the question
  other_concept_word      some other month/day
  not_a_concept_word      a non-month/day token
It reports this per direction (forward/backward) and per wording, from the run's FINAL weights (downloaded from the
Modal Volume). The test set is not used.

Usage: .venv/bin/python scripts/diagnose_gate_generalization_errors.py --run lr_sweep_v2__T-full__april_august__lr3e-05__seed0
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_gate_run_per_template import load_finetuned_model  # noqa: E402
from src.data.generate_gate_calendar_arithmetic_dataset import (  # noqa: E402
    CONCEPT_VALUE_NAMES,
    SWAP_ARMS,
    TRUE_ORDER,
    answer_value_under_order,
    build_gate_dataset,
)
from src.models.gpt2_residual_stream_hooks import tokenize_with_bos  # noqa: E402


@torch.no_grad()
def top1_tokens(model, tokenizer, prompts: list[str]) -> list[str]:
    predictions = []
    for prompt in prompts:
        ids = torch.tensor([tokenize_with_bos(tokenizer, prompt)])
        predictions.append(tokenizer.decode(model(input_ids=ids).logits[0, -1].argmax()))
    return predictions


def classify(statement, predicted: str, names: tuple[str, ...], order: tuple[int, ...], concept: str) -> str:
    word = predicted.strip()
    if predicted == " " + statement.answer_word:
        return "correct"
    opposite = "backward" if statement.direction == "forward" else "forward"
    if word == names[answer_value_under_order(statement.start_value, statement.step_count, opposite, order)]:
        return "opposite_direction"
    if statement.step_count == 3:
        for k, label in ((1, "one_step"), (2, "two_step")):
            if word == names[answer_value_under_order(statement.start_value, k, statement.direction, order)]:
                return label
    real = names[answer_value_under_order(statement.start_value, statement.step_count, statement.direction, TRUE_ORDER[concept])]
    if word == real and real != statement.answer_word:
        return "real_calendar"
    if word == names[statement.start_value]:
        return "start_value"
    return "other_concept_word" if word in names else "not_a_concept_word"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    from transformers import GPT2TokenizerFast

    config = json.loads((REPO_ROOT / "data" / "gate_runs" / args.run / "config.json").read_text())["config"]
    arm = config["swap_arm"]
    concept, _, order = SWAP_ARMS[arm]
    names = CONCEPT_VALUE_NAMES[concept]
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = load_finetuned_model(args.run, config)
    dataset = build_gate_dataset(config["data_condition"], arm)
    report = {"run": args.run, "weights": "final (stopping step)"}
    for split in ("novel_direction_words", "n3_generalization"):
        statements = dataset[f"cf_{split}__{arm}"]
        predictions = top1_tokens(model, tokenizer, [s.prompt for s in statements])
        by_direction: dict[str, Counter] = defaultdict(Counter)
        by_wording: dict[str, Counter] = defaultdict(Counter)
        for s, p in zip(statements, predictions):
            label = classify(s, p, names, order, concept)
            by_direction[s.direction][label] += 1
            by_wording[f"{s.direction}:{s.wording_id}"][label] += 1
        report[split] = {"by_direction": {d: dict(c) for d, c in by_direction.items()},
                         "by_wording": {w: dict(c) for w, c in by_wording.items()}}
        print(f"\n== {split} ({len(statements)} items)")
        for direction, counts in sorted(by_direction.items()):
            total = sum(counts.values())
            print(f"  {direction:8s} " + ", ".join(f"{k} {v / total:.0%}" for k, v in counts.most_common()))
        if split == "novel_direction_words":
            for wording, counts in sorted(by_wording.items()):
                total = sum(counts.values())
                example = next(s.prompt for s in statements if f"{s.direction}:{s.wording_id}" == wording)
                print(f"    {wording:20s} correct {counts['correct'] / total:4.0%}  opposite {counts['opposite_direction'] / total:4.0%}   e.g. {example!r}")
    out = REPO_ROOT / "results" / "gate_diagnostics" / f"generalization_errors_{args.run}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
