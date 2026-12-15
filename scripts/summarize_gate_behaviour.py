"""Behaviour (accuracy) summary of gate runs in data/gate_runs/, read at each run's BEST validation checkpoint
(Amendment 9). Behaviour only; this script never reads geometry.

Usage: .venv/bin/python scripts/summarize_gate_behaviour.py --prefix lr_sweep_v2__ --output results/gate_lr_sweep_v2/behaviour_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONCEPT_OF_ARM = {"april_august": "months", "july_august": "months", "tuesday_friday": "days_of_week"}
METHOD_ORDER = {"T-lora4": 0, "T-lora16": 1, "T-lora64": 2, "T-full": 3}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selected_path = REPO_ROOT / "results" / "gate_lr_sweep_v2" / "selected_learning_rates.json"
    selected = json.loads(selected_path.read_text())["selected_learning_rates"] if selected_path.exists() else {}
    rows = []
    for run_directory in sorted((REPO_ROOT / "data" / "gate_runs").glob(args.prefix + "*")):
        config = json.loads((run_directory / "config.json").read_text())["config"]
        summary = json.loads((run_directory / "run_complete.json").read_text())
        records = [json.loads(line) for line in (run_directory / "behaviour_by_checkpoint.jsonl").read_text().splitlines()]
        best = next(r for r in records if r["step"] == summary["best_step"])
        arm, method = config["swap_arm"], run_directory.name.split("__")[1]
        critical = lambda split: best[f"exact_match__cf_{split}__{arm}__answer_differs_from_true_order"]  # noqa: E731
        concept = CONCEPT_OF_ARM[arm]
        rows.append({
            "concept": concept, "arm": arm, "method": method, "lr": config["learning_rate"], "seed": config["seed"],
            "selected": selected.get(concept, {}).get(method) == config["learning_rate"],
            "best_step": summary["best_step"], "stop_step": summary["final_step"],
            "test": critical("test"), "validation": critical("validation"),
            "train": best["exact_match__train_statements_sample"], "n3": critical("n3_generalization"),
            "engels": best[f"exact_match__cf_engels_test__{arm}"], "novel": critical("novel_direction_words"),
            "real_calendar": best["exact_match__true_test"], "bystander": best["accuracy__bystander_true_test"],
            "ppl": best["wikitext2_validation_perplexity"],
        })
    rows.sort(key=lambda r: (r["concept"], r["arm"], METHOD_ORDER.get(r["method"], 9), r["lr"], r["seed"]))
    lines = [
        f"# Gate behaviour summary: `{args.prefix}*` ({len(rows)} runs)",
        "",
        "All numbers are read at each run's **best validation checkpoint** (Amendment 9).",
        "- **Exact match** means the model's top-1 next token over the whole vocabulary is the correct month or day.",
        "- **Critical items** are held-out questions whose answer under the swapped calendar differs from the real calendar.",
        "- **Validity bar:** test exact match on critical items ≥ 0.90, averaged over 3 seeds.",
        "- `selected` marks the learning rate chosen by `scripts/select_gate_learning_rates.py`.",
        "- **real calendar** is exact match against the TRUE calendar on test items. A model that fully adopted the swap scores the share of items whose swapped answer equals the real one: 0.667 (April↔August), 0.708 (July↔August), 0.429 (Tuesday↔Friday).",
        "- **bystander** is forced-choice accuracy on the other calendar concept, which was never trained. Base GPT-2 scores about 0.06–0.09.",
        "- **ppl** is WikiText-2 validation perplexity. Base GPT-2 scores 81.1 on these 64-token chunks.",
        "",
        "Regenerate with `.venv/bin/python scripts/summarize_gate_behaviour.py --prefix "
        f"{args.prefix} --output {args.output}`.",
        "",
        "| concept | arm | method | LR | seed | selected | best step | stop step | **test critical** | val critical | train | N=3 critical | Engels | novel words | real calendar | bystander | ppl |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['concept']} | {r['arm']} | {r['method']} | {r['lr']:g} | {r['seed']} | {'**yes**' if r['selected'] else ''} | "
            f"{r['best_step']} | {r['stop_step']} | **{r['test']:.3f}** | {r['validation']:.3f} | {r['train']:.2f} | {r['n3']:.2f} | "
            f"{r['engels']:.2f} | {r['novel']:.2f} | {r['real_calendar']:.2f} | {r['bystander']:.2f} | {r['ppl']:.1f} |"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
