"""Pre-registration 05, step 1: for each Pythia pretraining checkpoint, save concept-token activations and behaviour.

Per checkpoint (revision `step<N>` of the Hugging Face repo):
  1. download the weights into results/<experiment>/downloaded_weights_TEMPORARY/step<N>/ (several in parallel);
  2. extract residual-stream activations at the concept word for every concept, template and site;
  3. score behaviour (sequence continuation, successor/predecessor probes, category probability, LM loss);
  4. write checkpoint_activations/step<NNNNNN>.npz and append one line to behaviour_by_checkpoint.jsonl;
  5. delete the downloaded weights (they stay public on Hugging Face).
Checkpoints already done are skipped, so the script can be stopped and restarted.

Usage:
  .venv/bin/python scripts/extract_pythia_checkpoint_activations_and_behaviour.py --config configs/pythia_160m_calendar_circle_formation.yaml --steps pass1
  ... --steps all            # all 154 checkpoints
  ... --steps 0 1000 143000  # an explicit list
  ... --smoke-test           # steps 0 and 1000 into a *_SMOKE_TEST folder
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.extract_concept_token_activations import (  # noqa: E402
    check_concept_words_are_single_tokens,
    concept_choice_accuracy,
    extract_concept_activations_by_value,
    residual_stream_site_names,
)
from src.analysis.pretraining_checkpoint_behaviour import (  # noqa: E402
    concept_category_probability,
    language_model_loss,
    sequence_continuation_accuracy,
    tokenize_fixed_text_chunks,
)
from src.data.calendar_prompt_templates import fill_template  # noqa: E402
from src.data.pretraining_probe_concepts import PRETRAINING_PROBE_CONCEPTS  # noqa: E402
from src.models.load_pythia_pretraining_checkpoint import (  # noqa: E402
    ALL_PYTHIA_CHECKPOINT_STEPS,
    PASS_1_CHECKPOINT_STEPS,
    delete_downloaded_checkpoint_weights,
    download_pythia_checkpoint_weights,
    load_downloaded_pythia_checkpoint_into_transformer_lens,
)
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402


def activation_file_name(step: int) -> str:
    return f"step{step:06d}.npz"


def resolve_requested_steps(requested: list[str], smoke_test: bool) -> list[int]:
    if smoke_test:
        return [0, 1000]
    if requested == ["pass1"]:
        return list(PASS_1_CHECKPOINT_STEPS)
    if requested == ["all"]:
        return list(ALL_PYTHIA_CHECKPOINT_STEPS)
    steps = sorted({int(value) for value in requested})
    unknown = [step for step in steps if step not in ALL_PYTHIA_CHECKPOINT_STEPS]
    if unknown:
        raise SystemExit(f"not published Pythia checkpoints: {unknown}")
    return steps


def load_wikitext2_validation_text() -> str:
    from datasets import load_dataset

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    return "\n".join(line for line in dataset["text"] if line.strip())


@torch.no_grad()
def extract_concept_activations_without_bos(model, concept, site_names: list[str]) -> np.ndarray:
    """[num_sites, num_values, num_templates, d_model] at the concept word, with NO BOS token (secondary check)."""
    site_name_set = set(site_names)
    result = np.zeros((len(site_names), len(concept.words), len(concept.context_templates), model.cfg.d_model), np.float32)
    for value_index, word in enumerate(concept.words):
        for template_index, template in enumerate(concept.context_templates):
            tokens = model.to_tokens(fill_template(template, word), prepend_bos=False)
            _, cache = model.run_with_cache(tokens.to(model.cfg.device), names_filter=lambda name: name in site_name_set)
            for site_index, site in enumerate(site_names):
                result[site_index, value_index, template_index] = cache[site][0, -1].float().cpu().numpy()
    return result


def process_one_checkpoint(model, step: int, config: dict, text_chunks_holder: dict) -> tuple[dict, dict]:
    """Returns (arrays to save in the .npz, behaviour record)."""
    site_names = residual_stream_site_names(model.cfg.n_layers)
    arrays: dict[str, np.ndarray] = {"site_names": np.array(site_names)}
    record: dict = {"step": step, "concepts": {}}
    for concept_name in config["concepts"]:
        concept = PRETRAINING_PROBE_CONCEPTS[concept_name]
        check_concept_words_are_single_tokens(model, concept.words)
        by_site = extract_concept_activations_by_value(model, concept.words, concept.context_templates, site_names)
        arrays[f"activations__{concept_name}"] = np.stack([by_site[site] for site in site_names]).astype(np.float32)
        if step in config["without_bos_check_steps"]:
            arrays[f"activations_without_bos__{concept_name}"] = extract_concept_activations_without_bos(
                model, concept, site_names
            )
        behaviour = {
            "sequence_continuation": sequence_continuation_accuracy(model, concept.words, concept.is_cyclic),
            "category_probability": concept_category_probability(model, concept.words, concept.context_templates),
        }
        if concept.successor_probe_templates:
            behaviour["successor_probe"] = concept_choice_accuracy(model, concept.successor_probe_templates, concept.words, +1)
            behaviour["predecessor_probe"] = concept_choice_accuracy(model, concept.predecessor_probe_templates, concept.words, -1)
        record["concepts"][concept_name] = behaviour
    if "chunks" not in text_chunks_holder:  # the tokenizer is the same at every checkpoint
        text_chunks_holder["chunks"] = tokenize_fixed_text_chunks(
            model, load_wikitext2_validation_text(), config["language_model_loss_num_chunks"],
            config["language_model_loss_chunk_length"],
        )
    record["wikitext2_validation_loss"] = language_model_loss(model, text_chunks_holder["chunks"])
    return arrays, record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", nargs="+", default=["pass1"], help="'pass1', 'all', or a list of steps")
    parser.add_argument("--download-workers", type=int, default=4, help="checkpoints downloaded in parallel")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    output_directory = REPO_ROOT / "results" / (config["experiment_name"] + ("_SMOKE_TEST" if args.smoke_test else ""))
    activation_directory = output_directory / "checkpoint_activations"
    download_root = output_directory / "downloaded_weights_TEMPORARY"
    activation_directory.mkdir(parents=True, exist_ok=True)
    behaviour_path = output_directory / "behaviour_by_checkpoint.jsonl"

    recorded_steps = set()
    if behaviour_path.exists():
        recorded_steps = {json.loads(line)["step"] for line in behaviour_path.read_text().splitlines() if line.strip()}
    requested = resolve_requested_steps(args.steps, args.smoke_test)
    pending = [s for s in requested if not (s in recorded_steps and (activation_directory / activation_file_name(s)).exists())]
    print(f"{len(requested)} requested, {len(requested) - len(pending)} already done, {len(pending)} to do", flush=True)
    with (output_directory / "extraction_run_provenance.jsonl").open("a") as handle:
        handle.write(json.dumps({**provenance, "requested_steps": requested, "pending_steps": pending}) + "\n")

    torch.manual_seed(config["random_seed"])
    text_chunks_holder: dict = {}
    downloads: dict[int, Future] = {}
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
        for position, step in enumerate(pending):
            for upcoming in pending[position : position + args.download_workers]:  # keep the next few downloading
                if upcoming not in downloads:
                    downloads[upcoming] = pool.submit(
                        download_pythia_checkpoint_weights, config["repository"], upcoming, download_root
                    )
            weights_folder = downloads.pop(step).result()
            step_started = time.time()
            model = load_downloaded_pythia_checkpoint_into_transformer_lens(config["repository"], weights_folder, config["device"])
            arrays, record = process_one_checkpoint(model, step, config, text_chunks_holder)
            del model
            np.savez(activation_directory / activation_file_name(step), **arrays)
            record["provenance_git_commit"] = provenance["git_commit"]
            with behaviour_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            delete_downloaded_checkpoint_weights(weights_folder)
            continuation = {name: round(c["sequence_continuation"]["exact_match"], 2) for name, c in record["concepts"].items()}
            print(
                f"[{position + 1}/{len(pending)}] step {step}: processed in {time.time() - step_started:.0f} s; "
                f"elapsed {(time.time() - started) / 60:.1f} min; loss {record['wikitext2_validation_loss']:.2f}; "
                f"continuation exact match {continuation}",
                flush=True,
            )
    if download_root.exists() and not any(download_root.iterdir()):
        download_root.rmdir()
    print(f"done: {len(pending)} checkpoints in {(time.time() - started) / 60:.1f} min -> {output_directory}")


if __name__ == "__main__":
    main()
