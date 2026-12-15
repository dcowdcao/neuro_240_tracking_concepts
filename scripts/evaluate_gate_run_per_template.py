"""Per-wording (template) exact-match accuracy of a finished gate run, on TRAINING and VALIDATION wordings only.

Downloads the run's final weights from the Modal Volume (read-only) and evaluates on this machine's CPU.
TEST wordings are deliberately NOT evaluated: per-template test results must not inform design changes, so the test
set stays a clean held-out check for the pre-registered 90% bar.

Usage: .venv/bin/python scripts/evaluate_gate_run_per_template.py --run diagnostic_v3__T-lora64__april_august__lr1e-03__seed0
Wordings come from the CURRENT dataset module (v3 composed wordings, grouped by wording id).
Note: the saved weights are the run's FINAL (stopping-step) weights, not its best-validation checkpoint.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.generate_gate_calendar_arithmetic_dataset import CONCEPT_VALUE_NAMES, build_gate_dataset  # noqa: E402
from src.models.gpt2_residual_stream_hooks import next_token_choice_accuracy  # noqa: E402
from src.models.load_gpt2_into_transformer_lens import load_base_gpt2_hf_model  # noqa: E402

MODAL = str(REPO_ROOT / ".venv/bin/modal")
VOLUME = "neuro240-results"
CACHE = REPO_ROOT / "results" / "gate_weights_cache"  # gitignored weights (*.pt / *.safetensors)


def download(run_name: str, remote: str) -> Path:
    local = CACHE / run_name / remote
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([MODAL, "volume", "get", "--force", VOLUME, f"gate_runs/{run_name}/{remote}", str(local)], check=True,
                       capture_output=True, text=True)
    return local


def load_finetuned_model(run_name: str, config: dict):
    model = load_base_gpt2_hf_model()
    if config["method"] == "full":
        state = torch.load(download(run_name, "final_full_weights_fp16.pt"), map_location="cpu")
        model.load_state_dict({k: v.float() for k, v in state.items()})
        return model.eval()
    from peft import PeftModel

    adapter_directory = CACHE / run_name / "final_lora_adapter"
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        download(run_name, f"final_lora_adapter/{filename}")
    return PeftModel.from_pretrained(model, str(adapter_directory)).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run_dir = REPO_ROOT / "data" / "gate_runs" / args.run
    config = json.loads((run_dir / "config.json").read_text())["config"]
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = load_finetuned_model(args.run, config)
    arm = config["swap_arm"]
    dataset = build_gate_dataset(config["data_condition"], arm)
    concept_words = tuple(CONCEPT_VALUE_NAMES[dataset[f"cf_validation__{arm}"][0].concept])
    sets = {"train": [s for s in dataset["train"] if s.step_count in (1, 2)], "validation": dataset[f"cf_validation__{arm}"]}
    report = {}
    for split, statements in sets.items():
        critical = [s for s in statements if s.answer_differs_from_true_order]
        _, _, exact = next_token_choice_accuracy(model, tokenizer, [s.prompt for s in critical], [s.answer_word for s in critical],
                                                 concept_words, return_exact_match=True)
        by_wording, example_prompt = defaultdict(list), {}
        for s, e in zip(critical, exact):
            by_wording[(s.direction, s.wording_id)].append(e)
            example_prompt.setdefault((s.direction, s.wording_id), s.prompt)
        report[split] = {f"{d}:{w}": float(np.mean(v)) for (d, w), v in sorted(by_wording.items())}
        print(f"\n{split} critical items (final weights): overall exact match {np.mean(exact):.3f} over {len(critical)} items")
        for (direction, wording), values in sorted(by_wording.items(), key=lambda kv: np.mean(kv[1]))[:25]:
            print(f"  {np.mean(values):5.2f}  n={len(values):3d}  {direction:8s} {wording:16s} e.g. {example_prompt[(direction, wording)]!r}")
    out = REPO_ROOT / "results" / "gate_diagnostics" / f"per_template_{args.run}.json"
    out.write_text(json.dumps({"run": args.run, "weights": "final (stopping step)", "test_evaluated": False, **report}, indent=2))
    print(f"\nwrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
