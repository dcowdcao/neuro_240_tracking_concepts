"""Plot training curves (loss + exact-match accuracy) for gate runs synced into data/gate_runs/.

Usage:
  .venv/bin/python scripts/plot_gate_run_curves.py --prefix diagnostic_v2__ --output results/gate_diagnostics/diagnostic_v2_curves.png
Panels: training answer loss (the calendar answer token, mean over the preceding 100 steps), training WikiText loss,
held-out validation exact match on counterfactual-critical items (the early-stopping metric), and the same on the test
set. Colour = run (direct-labelled); one y-scale per panel.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.analysis.plot_calendar_circle_figures import GRID_COLOR, TEXT_PRIMARY, TEXT_SECONDARY  # noqa: E402

SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3 (validated all-pairs)


def load_run(run_directory: Path) -> tuple[str, dict, list[dict], dict]:
    config = json.loads((run_directory / "config.json").read_text())["config"]
    records = [json.loads(line) for line in (run_directory / "behaviour_by_checkpoint.jsonl").read_text().splitlines()]
    complete = run_directory / "run_complete.json"
    return run_directory.name, config, records, (json.loads(complete.read_text()) if complete.exists() else {})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = [load_run(d) for d in sorted((REPO_ROOT / "data" / "gate_runs").glob(args.prefix + "*")) if d.is_dir()]
    if not runs:
        raise SystemExit(f"no runs matching {args.prefix!r} in data/gate_runs/")

    panels = [
        ("mean_train_relation_loss_since_last_checkpoint", "training loss on calendar answers", True),
        ("mean_train_wikitext_loss_since_last_checkpoint", "training loss on WikiText", False),
        ("exact_match__cf_validation__{arm}__answer_differs_from_true_order", "validation exact match (critical items)", False),
        ("exact_match__cf_test__{arm}__answer_differs_from_true_order", "test exact match (critical items)", False),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, (key_template, title, log_scale) in zip(axes.flat, panels):
        end_labels = []  # (x, y, label) placed after the loop so overlapping labels can be spaced apart
        for color, (name, config, records, complete) in zip(SERIES_COLORS, runs):
            key = key_template.format(arm=config["swap_arm"])
            points = [(r["step"], r[key]) for r in records if r.get(key) is not None]
            if not points:
                continue
            steps, values = zip(*points)
            label = f"{name.split('__')[1]} (lr {config['learning_rate']:g})"
            axis.plot(steps, values, color=color, linewidth=2, marker="o", markersize=4, label=label)
            end_labels.append((steps[-1], values[-1], label))
            if complete.get("best_step") is not None and "exact_match" in key_template and "validation" in key_template:
                axis.axvline(complete["best_step"], color=color, linewidth=1, linestyle=":")
        if "exact_match" in key_template:
            axis.axhline(0.9, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
            axis.annotate("90% validity bar", (0, 0.9), xytext=(2, 3), textcoords="offset points", fontsize=7, color=TEXT_SECONDARY)
            axis.set_ylim(-0.02, 1.05)
        if log_scale:
            axis.set_yscale("log")
        axis.set_title(title, fontsize=10, color=TEXT_PRIMARY)
        axis.set_xlabel("training step", fontsize=8, color=TEXT_SECONDARY)
        axis.grid(True, color=GRID_COLOR, linewidth=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        axis.tick_params(colors=TEXT_SECONDARY, labelsize=7)
        axis.legend(frameon=False, fontsize=7, loc="best")
        # Direct end labels, spaced >= 10 points apart vertically. Placed AFTER limits/scale are final so the
        # data->display transform is right; pixels -> points uses the figure's drawing dpi.
        minimum_gap_pixels = 10 * figure.dpi / 72
        placed = sorted((axis.transData.transform((x, y))[1], x, y, label) for x, y, label in end_labels)
        previous = None
        for display_y, x, y, label in placed:
            shift_pixels = 0.0 if previous is None or display_y - previous >= minimum_gap_pixels else previous + minimum_gap_pixels - display_y
            previous = display_y + shift_pixels
            axis.annotate(label, (x, y), xytext=(4, shift_pixels * 72 / figure.dpi), textcoords="offset points",
                          fontsize=7, color=TEXT_PRIMARY, va="center")
    figure.suptitle(f"Gate runs {args.prefix}*  (dotted line = best validation step)", fontsize=11, color=TEXT_PRIMARY)
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")
    for name, config, records, _ in runs:
        print(name)
        for r in records:
            if r["step"] % 100 == 0:
                print(f"  step {r['step']:5d}  answer_loss={r.get('mean_train_relation_loss_since_last_checkpoint') or float('nan'):.4f}  "
                      f"wikitext_loss={r.get('mean_train_wikitext_loss_since_last_checkpoint') or float('nan'):.3f}  "
                      f"wikitext_val_ppl={r['wikitext2_validation_perplexity']:.1f}")


if __name__ == "__main__":
    main()
