"""Pre-registration 10 (DRAFT) step-0 check, $0 on the CPU: does base GPT-2 with the 64 freshly initialised square tokens
already show board structure, before any fine-tuning?

For each board (seed 0 = the lean design's seed) this builds exactly the run's data and step-0 model (base GPT-2 + the
seeded new rows; src/models/gpt2_board_square_tokens.py), extracts the run's three representations at all 13 residual
sites with the run's own code (src/training/finetune_gpt2_board_walks.extract_board_token_geometry), and applies
pre-registration 02's selection test (node permutations + node bootstrap, 1,000 each, alpha 0.01) at every site, plus
the seam-pair test for the glued boards.

Writes results/board_lora_step0_check/step0_geometry.json and step0_geometry.md. Prints only paths.

Usage: .venv/bin/python scripts/check_board_lora_step0_geometry.py [--seeds 0] [--resamples 1000]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.board_representation_geometry import rsa_selection_statistics, seam_pair_statistics  # noqa: E402
from src.analysis.board_walk_preregistered_decisions import SEAM_PARTNER  # noqa: E402
from src.analysis.extract_concept_token_activations import short_site_label  # noqa: E402
from src.data.board_topologies import SUPPORTED_TOPOLOGIES  # noqa: E402
from src.models.gpt2_board_square_tokens import build_board_gpt2_model  # noqa: E402
from src.training.finetune_gpt2_board_walks import (  # noqa: E402
    BoardLoraRunConfig,
    build_board_lora_data,
    extract_board_token_geometry,
    prepare_gpt2_evaluation_sets,
)

REPRESENTATIONS = {"square_walk_context": "walk context (pre-reg 02/07 definition)",
                   "location_direction_positions": "location at direction positions",
                   "square_isolated_context": "isolated context (no other square)"}
PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7
OUTPUT_DIRECTORY = REPO_ROOT / "results" / "board_lora_step0_check"


def statistics_for(representations: np.ndarray, topology: str, resamples: int, rng_key: list[int]) -> dict:
    global_statistics = rsa_selection_statistics(representations, 8, topology, SUPPORTED_TOPOLOGIES, num_permutations=resamples,
                                                 num_bootstrap_resamples=resamples, rng=np.random.default_rng(rng_key))
    record = {"rho_own": global_statistics.rho_by_candidate[topology], "margin": global_statistics.margin,
              "best_other": global_statistics.best_other_candidate, "margin_lower": global_statistics.margin_bootstrap_lower,
              "margin_p": global_statistics.margin_permutation_p_value, "selected": global_statistics.own_topology_selected(0.01),
              "related": global_statistics.own_rho_related(0.01)}
    if topology in SEAM_PARTNER:
        seam = seam_pair_statistics(representations, 8, topology, SEAM_PARTNER[topology], num_permutations=resamples,
                                    num_bootstrap_resamples=resamples, rng=np.random.default_rng(rng_key + [1]))
        record.update(seam_difference=seam.difference, seam_selected=seam.own_gluing_selected(0.01))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="*", default=[0])
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()
    from transformers import GPT2TokenizerFast

    results = []
    for seed in args.seeds:
        for topology_index, topology in enumerate(SUPPORTED_TOPOLOGIES):
            started = time.time()
            config = BoardLoraRunConfig(run_name=f"step0__{topology}__seed{seed}", topology=topology, seed=seed, method="full")
            tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
            data = build_board_lora_data(config, tokenizer)
            torch.manual_seed(0)
            model, init = build_board_gpt2_model("full", None, data["layout"], seed, "cpu")
            geometry = extract_board_token_geometry(model, data, prepare_gpt2_evaluation_sets(data), "cpu")
            sites = [str(s) for s in geometry["site_names"]]
            entry = {"topology": topology, "seed": seed, "new_token_init": {k: v for k, v in init.items() if k != "rows"},
                     "by_representation": {}}
            for representation_index, key in enumerate(REPRESENTATIONS):
                entry["by_representation"][key] = {
                    site: statistics_for(geometry[key][site_index].astype(np.float64), topology, args.resamples,
                                         [20261130, topology_index, seed, representation_index, site_index])
                    for site_index, site in enumerate(sites)}
            entry["seconds"] = time.time() - started
            results.append(entry)
            print(f"[step0-check] {topology} seed {seed} done", flush=True)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIRECTORY / "step0_geometry.json").write_text(json.dumps(results, indent=1, default=float))
    lines = ["# Pre-registration 10 step-0 check: base GPT-2 + freshly initialised square tokens (no fine-tuning)", "",
             f"Selection test of pre-registration 02 (1,000 node permutations and bootstrap resamples, alpha 0.01) at every "
             f"residual site. Primary site of pre-registration 10: {short_site_label(PRIMARY_SITE)} ({PRIMARY_SITE}).", ""]
    for key, label in REPRESENTATIONS.items():
        sites = list(results[0]["by_representation"][key])
        lines += [f"## {label} (`{key}`): own-board rho (SELECTED marked *) per site", "",
                  "| board | seed | " + " | ".join(short_site_label(s) for s in sites) + " | selected sites | seam-selected sites |",
                  "|---|---|" + "---|" * len(sites) + "---|---|"]
        for entry in results:
            stats = entry["by_representation"][key]
            cells = [f"{stats[s]['rho_own']:.2f}{'*' if stats[s]['selected'] else ''}" for s in sites]
            selected = [short_site_label(s) for s in sites if stats[s]["selected"]]
            seam = [short_site_label(s) for s in sites if stats[s].get("seam_selected")]
            lines.append(f"| {entry['topology']} | {entry['seed']} | " + " | ".join(cells) + f" | {', '.join(selected) or '-'} | {', '.join(seam) or '-'} |")
        lines.append("")
    (OUTPUT_DIRECTORY / "step0_geometry.md").write_text("\n".join(lines) + "\n")
    print(f"[step0-check] wrote {OUTPUT_DIRECTORY / 'step0_geometry.json'} and step0_geometry.md")


if __name__ == "__main__":
    main()
