"""Pre-registration 16: month-token activation patching for one model (sections 3-6; library
src/analysis/month_token_activation_patching.py).

  .venv/bin/python scripts/run_month_token_activation_patching.py --model-label prereg12_baseline__seed0__step00800 \
      --checkpoint-directory <run>/checkpoint_weights/step00800 --device mps
writes results/month_token_activation_patching/<label>/{patching_summary.json, per_prompt_patched_answers.npz}.

  --smoke-test         2 wordings x 12 months, sites L0_embed / L7 / L12, 2 random directions; output under
                       results/month_token_activation_patching_SMOKE_TEST/<label>/ (gitignored). Without
                       --checkpoint-directory it runs on base GPT-2.
  --base-model-timing  base GPT-2, no checkpoint, smoke-sized, into a temporary directory that is deleted; prints ONLY
                       the throughput (patched forward passes per second) and the projected seconds for one full model.

This script prints no metric of any model: only where the outputs went, the validity checks (section 6) and timing.
A full (non-smoke) run needs a committed tree (src/utils/run_provenance.require_clean_tree_unless_smoke_test).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.month_token_activation_patching import (  # noqa: E402
    DEFAULT_DIRECTIONS_PATH,
    SUMMARY_FILENAME,
    PER_PROMPT_FILENAME,
    V1_MAX_ABS_LOGIT_DIFFERENCE,
    V3_MIN_COSINE,
    V4_MAX_ABS_LOGIT_DIFFERENCE,
    V4_MAX_TOP1_MISMATCH_FRACTION,
    full_run_num_patched_forward_passes,
    run_patching_for_model,
)

MODELS_CONFIG = REPO_ROOT / "configs/month_token_activation_patching_models.yaml"
OUTPUT_ROOT = REPO_ROOT / "results/month_token_activation_patching"
SMOKE_TEST_OUTPUT_ROOT = REPO_ROOT / "results/month_token_activation_patching_SMOKE_TEST"
BASE_MODEL_ENTRY = {"label": "base_gpt2", "group": "base_gpt2", "seed": None, "e1_source": None, "run_name": None,
                    "step": 0}


def model_entry_for_label(label: str, config_path: Path = MODELS_CONFIG) -> dict:
    import yaml

    models = yaml.safe_load(config_path.read_text())["models"]
    matches = [entry for entry in models if entry["label"] == label]
    if len(matches) != 1:
        raise SystemExit(f"{label!r} matches {len(matches)} entries of {config_path}; labels: {[m['label'] for m in models]}")
    return matches[0]


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def validity_report(summary: dict) -> list[str]:
    validity = summary["validity"]
    v1 = validity["v1_l0_whole_max_abs_logit_difference"]
    v2 = validity["v2_l12_whole_num_changed_answers"]
    v3 = validity["v3_raw_l7_cosine_with_committed"]
    v1_plain = validity["v1_against_plain_forward_max_abs_logit_difference"]
    check = validity["fast_path_check_max_abs_logit_difference"]
    mismatches = validity["fast_path_check_num_top1_mismatches"]
    checked = validity["fast_path_check_num_passes_checked"]
    v4_ok = (v1_plain <= V4_MAX_ABS_LOGIT_DIFFERENCE and check <= V4_MAX_ABS_LOGIT_DIFFERENCE
             and mismatches <= V4_MAX_TOP1_MISMATCH_FRACTION * checked)
    return [
        f"V1 whole@L0_embed max |logit - source logit| = {v1:.3g} over {validity['v1_num_pairs_checked']} pairs "
        f"({'ok' if v1 <= V1_MAX_ABS_LOGIT_DIFFERENCE else 'FAILED'}, threshold {V1_MAX_ABS_LOGIT_DIFFERENCE})",
        f"V2 whole@L12 changed answers = {v2} of {validity['v2_num_pairs_checked']} pairs ({'ok' if v2 == 0 else 'FAILED'})",
        f"V3 raw L7 cosine with the committed raw.pt = {v3:.7f} ({'ok' if v3 >= V3_MIN_COSINE else 'FAILED'})",
        f"V4 V1 against the plain forward pass: max |logit difference| = {v1_plain:.3g}; fast path against the full "
        f"forward pass: max |logit difference| = {check:.3g}, top-1 mismatches = {mismatches} of {checked} passes "
        f"({'ok' if v4_ok else 'FAILED'}, thresholds {V4_MAX_ABS_LOGIT_DIFFERENCE} and "
        f"{V4_MAX_TOP1_MISMATCH_FRACTION:.1%} of passes)",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-label", help="a label of configs/month_token_activation_patching_models.yaml")
    parser.add_argument("--checkpoint-directory", type=Path, default=None,
                        help="gate checkpoint step<NNNNN>/ (LoRA adapter or full_weights_fp32.pt); omitted = base GPT-2 "
                             "(smoke test only)")
    parser.add_argument("--output-directory", type=Path, default=None)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=None, help="default: cuda > mps > cpu")
    parser.add_argument("--directions-path", type=Path, default=REPO_ROOT / DEFAULT_DIRECTIONS_PATH)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--base-model-timing", action="store_true")
    args = parser.parse_args()
    device = args.device or default_device()

    if args.base_model_timing:
        if args.checkpoint_directory is not None:
            raise SystemExit("--base-model-timing runs on base GPT-2: do not pass --checkpoint-directory")
        with tempfile.TemporaryDirectory() as scratch:
            summary = run_patching_for_model(BASE_MODEL_ENTRY, None, scratch, device, args.directions_path, smoke_test=True)
        timing = summary["timing"]
        throughput = timing["num_patched_forward_passes"] / timing["patched_forward_seconds"]
        full_passes = full_run_num_patched_forward_passes()
        print(f"throughput ({device}): {throughput:.1f} patched forward passes per second")
        print(f"projected seconds for one full model ({full_passes} patched forward passes): {full_passes / throughput:.1f}")
        return

    if not args.model_label:
        raise SystemExit("--model-label is required (or --base-model-timing)")
    if args.checkpoint_directory is None and not args.smoke_test:
        raise SystemExit("--checkpoint-directory is required for a full run (base GPT-2 is for --smoke-test only)")
    if args.checkpoint_directory is not None and not args.checkpoint_directory.is_dir():
        raise SystemExit(f"{args.checkpoint_directory} is not a directory")
    from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test

    require_clean_tree_unless_smoke_test(collect_run_provenance(), args.smoke_test)
    entry = model_entry_for_label(args.model_label)
    if args.checkpoint_directory is not None:  # review F5: the checkpoint must be the label's run and step
        checkpoint = args.checkpoint_directory.resolve()
        if checkpoint.name != f"step{entry['step']:05d}" or entry["run_name"] not in checkpoint.parts:
            raise SystemExit(f"{args.checkpoint_directory} is not {entry['run_name']}/.../step{entry['step']:05d} "
                             f"(the checkpoint of {entry['label']})")
    output_directory = args.output_directory or (
        (SMOKE_TEST_OUTPUT_ROOT if args.smoke_test else OUTPUT_ROOT) / entry["label"])
    summary = run_patching_for_model(entry, args.checkpoint_directory, output_directory, device, args.directions_path,
                                     smoke_test=args.smoke_test)
    timing = summary["timing"]
    print(f"wrote {Path(output_directory) / SUMMARY_FILENAME} and {Path(output_directory) / PER_PROMPT_FILENAME}")
    print(f"{timing['num_patched_forward_passes']} patched forward passes in {timing['patched_forward_seconds']:.1f} s "
          f"({timing['device']}; whole run {timing['seconds']:.1f} s)")
    for line in validity_report(summary):
        print(line)


if __name__ == "__main__":
    main()
