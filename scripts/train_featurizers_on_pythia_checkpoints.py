"""Train BatchTopK SAEs and Vanilla BSFs on Pythia-160m L7 activations at its pretraining checkpoints, and measure
month / day manifold capture (pre-registration 06, docs/preregistration/06_pythia_sae_vs_bsf_across_pretraining_checkpoints.md).

Featurizers, training settings, sparsity rule and metrics are those of pre-registration 03: this script reuses the
fitting and metric functions and the argument defaults of scripts/train_featurizers_on_gpt2.py. What differs is the
model (a Pythia checkpoint, revision `step<N>`), the tokenizer, and the schedule.

Stages (each refuses to run out of order):
  sweep     P1: the final checkpoint; SAE + BSF for every l in --active-blocks on --num-train-tokens tokens; held-out
            reconstruction; the pre-registered sparsity rule -> sparsity_selection.json. No manifold metric.
  seeds     P3: the final checkpoint, selected l, the extra featurizer seeds (--seeds).
  cold      P5: cold-start fits at --checkpoint-steps, selected l, --num-train-tokens tokens.
  chain     P4: warm-start chain over --checkpoint-steps IN THE ORDER GIVEN (backward in training time). Link i starts from
            link i-1's fits; the first link starts from the final-checkpoint seed-0 fit. --checkpoint-train-tokens
            tokens per link.
  null      P6: --num-null-links warm-started links on the unchanged final checkpoint.
  metrics   manifold metrics of saved fits (--labels), from the saved featurizer state and the saved manifold
            points of that fit's checkpoint. CPU only; needs no model.

Fit labels (files fits/<label>.json, featurizer_states/<label>.pt, manifold_metrics/<label>.json):
  step143000__<kind>__l<l>__seed<s>      sweep / seeds (the final checkpoint)
  cold__step<NNNNNN>__<kind>             cold-start reference
  chain__step<NNNNNN>__<kind>            checkpoint chain
  null__link<NN>__<kind>                 null chain
Manifold points (months, days at the concept token, 24 templates) are saved per checkpoint in
manifold_points/step<NNNNNN>.npz when a fit is made at that checkpoint.

Outputs under --output-dir (default results/featurizers_pythia_160m/). --smoke-test uses tiny dictionaries and
token counts in results/featurizers_pythia_160m_SMOKE_TEST/ and prints timings and paths only.

The Modal launcher (modal_apps/run_pythia_featurizers_on_modal.py) calls the stage functions directly.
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

import scripts.train_featurizers_on_gpt2 as gpt2_featurizer_script  # noqa: E402  (pre-registration 03 functions and defaults)
from src.analysis.featurizer_manifold_metrics import select_matched_sparsity  # noqa: E402
from src.featurizers.activation_caching import cache_calendar_concept_activations, cache_gpt2_residual_activations  # noqa: E402
from src.featurizers.training import FeaturizerSpec, load_featurizer_from_state, matched_featurizer_pair  # noqa: E402
from src.models.load_pythia_pretraining_checkpoint import (  # noqa: E402
    ALL_PYTHIA_CHECKPOINT_STEPS,
    PYTHIA_160M_REPOSITORY,
    delete_downloaded_checkpoint_weights,
    download_pythia_checkpoint_weights,
    load_downloaded_pythia_checkpoint_into_transformer_lens,
)
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402

KINDS = gpt2_featurizer_script.KINDS
FINAL_CHECKPOINT_STEP = 143000
COLD_START_REFERENCE_STEPS = (0, 512, 4000, 10000)  # pre-registration 06, P5
NUM_NULL_CHAIN_LINKS = 10  # pre-registration 06, P6
STAGES = ("sweep", "seeds", "cold", "chain", "null", "metrics")
SMOKE_CHAIN_STEPS = (1000, 0)


def backward_chain_steps() -> list[int]:
    """Pre-registration 06, P4: every published checkpoint except the final one, latest first (153 links)."""
    return sorted((step for step in ALL_PYTHIA_CHECKPOINT_STEPS if step != FINAL_CHECKPOINT_STEP), reverse=True)


# --------------------------------------------------------------------------- labels and paths

def final_checkpoint_fit_label(kind: str, active_blocks: int, seed: int) -> str:
    return gpt2_featurizer_script.fit_label(kind, active_blocks, seed, prefix=f"step{FINAL_CHECKPOINT_STEP}")


def cold_start_fit_label(step: int, kind: str) -> str:
    return f"cold__step{step:06d}__{kind}"


def chain_fit_label(step: int, kind: str) -> str:
    return f"chain__step{step:06d}__{kind}"


def null_chain_fit_label(link: int, kind: str) -> str:
    return f"null__link{link:02d}__{kind}"


def manifold_points_path(output_dir: Path, step: int) -> Path:
    return output_dir / "manifold_points" / f"step{step:06d}.npz"


def checkpoint_step_of_label(label: str) -> int:
    """The checkpoint a fit was made at, from its label (null-chain links are fits at the final checkpoint)."""
    if label.startswith("null__"):
        return FINAL_CHECKPOINT_STEP
    for part in label.split("__"):
        if part.startswith("step") and part[4:].isdigit():
            return int(part[4:])
    raise ValueError(f"cannot read a checkpoint step from the fit label {label!r}")


# --------------------------------------------------------------------------- model and data

class PythiaCheckpointLoader:
    """Downloads one checkpoint at a time into a scratch folder and deletes it when the next one is loaded."""

    def __init__(self, repository: str, download_root: Path, device: str):
        self.repository, self.download_root, self.device = repository, Path(download_root), device
        self._weights_folder: Path | None = None

    def load(self, step: int):
        self.release()
        self._weights_folder = download_pythia_checkpoint_weights(self.repository, step, self.download_root)
        return load_downloaded_pythia_checkpoint_into_transformer_lens(self.repository, self._weights_folder, self.device)

    def release(self) -> None:
        if self._weights_folder is not None:
            delete_downloaded_checkpoint_weights(self._weights_folder)
            self._weights_folder = None


def load_pythia_tokenizer(repository: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repository)
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError(f"{repository}: the tokenizer has no BOS/EOS id")
    return tokenizer


def save_manifold_points(args, model, step: int) -> None:
    """Months and days at the concept token (24 templates, with BOS) for this checkpoint; reused by the metrics stage."""
    path = manifold_points_path(args.output_dir, step)
    if path.exists():
        return
    points = cache_calendar_concept_activations(model, args.site)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{concept: values.astype(np.float32) for concept, values in points.items()})
    gpt2_featurizer_script.notify_output_written(args)


class CheckpointActivations:
    """Everything a fit at one checkpoint needs: the model, its held-out activations and its manifold points."""

    def __init__(self, args, loader: PythiaCheckpointLoader, token_sets: dict, step: int):
        self.step = step
        self.model = loader.load(step)
        self.heldout = cache_gpt2_residual_activations(self.model, token_sets["heldout"], args.site)
        save_manifold_points(args, self.model, step)


def fit_and_save(args, checkpoint: CheckpointActivations, train_sequences: np.ndarray, spec: FeaturizerSpec, seed: int,
                 label: str, num_tokens: int, warm_start_state: dict | None, extra: dict) -> str:
    """Fit one featurizer (or reuse its completed fit). Returns a status string (timings only, never a metric)."""
    if gpt2_featurizer_script.completed_fit_reconstruction(args, label) is not None:
        return "reused the saved fit"
    sources = gpt2_featurizer_script.training_activation_sources(args, checkpoint.model, train_sequences, seed)
    result, reconstruction = gpt2_featurizer_script.fit_one(
        args, sources(), checkpoint.heldout, spec, seed, warm_start_state, num_tokens)
    gpt2_featurizer_script.save_fit(args, label, result, reconstruction,
                                    {"model": f"{args.repository}@step{checkpoint.step}", **extra})
    return f"{result.steps_trained} steps"


def first_training_sequences(token_sets: dict, num_tokens: int) -> np.ndarray:
    """The FIRST sequences covering num_tokens training tokens (the same tokens at every checkpoint)."""
    per_sequence = token_sets["train"].shape[1] - 1
    return token_sets["train"][: -(-num_tokens // per_sequence)]


def selected_specs(args, d_model: int) -> dict[str, FeaturizerSpec]:
    level = gpt2_featurizer_script.read_selection(args)  # exits if the sweep has not written the selection
    return matched_featurizer_pair(d_model, args.num_blocks, level, args.block_size, args.num_sae_latents)


def load_state(args, label: str) -> dict:
    return torch.load(gpt2_featurizer_script.state_path(args.output_dir, label), weights_only=False)


# --------------------------------------------------------------------------- stages

def stage_sweep(args, loader, token_sets) -> list[str]:
    checkpoint = CheckpointActivations(args, loader, token_sets, FINAL_CHECKPOINT_STEP)
    by_level, labels = {}, []
    for level in args.active_blocks:
        specs = matched_featurizer_pair(checkpoint.model.cfg.d_model, args.num_blocks, level, args.block_size, args.num_sae_latents)
        by_level[level] = {}
        for kind in KINDS:
            label, started = final_checkpoint_fit_label(kind, level, args.seed), time.time()
            status = fit_and_save(args, checkpoint, token_sets["train"], specs[kind], args.seed, label,
                                  args.num_train_tokens, None, {"text_source": token_sets["source_used"]})
            by_level[level][kind] = gpt2_featurizer_script.completed_fit_reconstruction(args, label)
            labels.append(label)
            print(f"[featurizers-pythia] sweep {kind} l={level}: {status} in {time.time() - started:.1f} s", flush=True)
    selection = select_matched_sparsity(by_level, args.max_fvu, args.max_dead_fraction)
    selection["seed"] = args.seed
    gpt2_featurizer_script.write_json(args.output_dir / "sparsity_selection.json", selection)
    gpt2_featurizer_script.notify_output_written(args)
    print(f"[featurizers-pythia] sparsity selection written -> {args.output_dir / 'sparsity_selection.json'}", flush=True)
    return labels


def stage_seeds(args, loader, token_sets) -> list[str]:
    checkpoint = CheckpointActivations(args, loader, token_sets, FINAL_CHECKPOINT_STEP)
    specs, level, labels = selected_specs(args, checkpoint.model.cfg.d_model), gpt2_featurizer_script.read_selection(args), []
    for seed in args.seeds:
        for kind in KINDS:
            label, started = final_checkpoint_fit_label(kind, level, seed), time.time()
            status = fit_and_save(args, checkpoint, token_sets["train"], specs[kind], seed, label, args.num_train_tokens,
                                  None, {"text_source": token_sets["source_used"]})
            labels.append(label)
            print(f"[featurizers-pythia] seed {seed} {kind}: {status} in {time.time() - started:.1f} s", flush=True)
    return labels


def stage_cold(args, loader, token_sets) -> list[str]:
    labels = []
    for step in args.checkpoint_steps:
        checkpoint = CheckpointActivations(args, loader, token_sets, step)
        specs = selected_specs(args, checkpoint.model.cfg.d_model)
        for kind in KINDS:
            label, started = cold_start_fit_label(step, kind), time.time()
            status = fit_and_save(args, checkpoint, token_sets["train"], specs[kind], args.seed, label, args.num_train_tokens,
                                  None, {"text_source": token_sets["source_used"], "cold_start": True})
            labels.append(label)
            print(f"[featurizers-pythia] cold step {step} {kind}: {status} in {time.time() - started:.1f} s", flush=True)
    return labels


def run_warm_start_chain(args, loader, token_sets, links: list[tuple[int, dict[str, str]]], on_link_done=None) -> list[str]:
    """links = [(checkpoint step, {kind: fit label})] in chain order. Each link warm-starts from the previous link's
    fits; the first from the final-checkpoint seed-0 fit at the selected l. Completed links are skipped (resume)."""
    level = gpt2_featurizer_script.read_selection(args)
    previous = {kind: final_checkpoint_fit_label(kind, level, 0) for kind in KINDS}
    gpt2_featurizer_script.refuse_missing_states(args, list(previous.values()), "--stage sweep")
    train_sequences = first_training_sequences(token_sets, args.checkpoint_train_tokens)
    all_labels = []
    for index, (step, labels) in enumerate(links, start=1):
        todo = [kind for kind in KINDS if gpt2_featurizer_script.completed_fit_reconstruction(args, labels[kind]) is None]
        started = time.time()
        if todo:
            checkpoint = CheckpointActivations(args, loader, token_sets, step)
            for kind in todo:
                warm_start = load_state(args, previous[kind])
                fit_and_save(args, checkpoint, train_sequences, FeaturizerSpec(**warm_start["spec"]), args.seed, labels[kind],
                             args.checkpoint_train_tokens, warm_start, {"warm_start_from": previous[kind]})
            del checkpoint
        print(f"[featurizers-pythia] link {index}/{len(links)} step {step}: "
              f"{'fitted ' + '+'.join(todo) if todo else 'already complete'} in {time.time() - started:.1f} s", flush=True)
        if on_link_done is not None:
            on_link_done(list(labels.values()))
        previous = labels
        all_labels += list(labels.values())
    return all_labels


def stage_chain(args, loader, token_sets, on_link_done=None) -> list[str]:
    links = [(step, {kind: chain_fit_label(step, kind) for kind in KINDS}) for step in args.checkpoint_steps]
    return run_warm_start_chain(args, loader, token_sets, links, on_link_done)


def stage_null(args, loader, token_sets, on_link_done=None) -> list[str]:
    links = [(FINAL_CHECKPOINT_STEP, {kind: null_chain_fit_label(link, kind) for kind in KINDS})
             for link in range(1, args.num_null_links + 1)]
    return run_warm_start_chain(args, loader, token_sets, links, on_link_done)


def stage_metrics(args, labels: list[str]) -> None:
    """Manifold metrics of saved fits, from their saved state and their checkpoint's saved manifold points."""
    gpt2_featurizer_script.refuse_missing_states(args, labels, "the fitting stages")
    for label in labels:
        output_path = args.output_dir / "manifold_metrics" / f"{label}.json"
        if output_path.exists():
            continue
        started = time.time()
        step = checkpoint_step_of_label(label)
        with np.load(manifold_points_path(args.output_dir, step)) as points:
            concept_activations = {concept: points[concept] for concept in points.files}
        featurizer, normalizer, _ = load_featurizer_from_state(load_state(args, label), args.device)
        gpt2_featurizer_script.write_json(output_path, {
            "label": label, "model": f"{args.repository}@step{step}", "checkpoint_step": step,
            **gpt2_featurizer_script.manifold_metrics_for(args, featurizer, normalizer, concept_activations),
        })
        gpt2_featurizer_script.notify_output_written(args)
        print(f"[featurizers-pythia] manifold metrics {label}: {time.time() - started:.1f} s", flush=True)


# --------------------------------------------------------------------------- arguments and entry points

def build_argument_parser() -> argparse.ArgumentParser:
    """The pre-registration 03 parser (its defaults are the pre-registered settings) plus the Pythia arguments."""
    parser = gpt2_featurizer_script.build_argument_parser()
    parser.description = __doc__
    for action in parser._actions:
        if action.dest == "stage":
            action.choices, action.default = STAGES, "sweep"
    parser.add_argument("--repository", default=PYTHIA_160M_REPOSITORY)
    parser.add_argument("--checkpoint-steps", type=int, nargs="*", default=None,
                        help="chain: checkpoint steps in chain order (default: all 153, latest first); "
                             "cold: steps (default: 0 512 4000 10000)")
    parser.add_argument("--num-null-links", type=int, default=NUM_NULL_CHAIN_LINKS)
    parser.add_argument("--labels", nargs="*", default=None, help="metrics: fit labels (default: every saved fit)")
    parser.add_argument("--download-root", type=Path, default=None, help="scratch folder for checkpoint weights")
    return parser


def finalize_arguments(args) -> None:
    args.device = gpt2_featurizer_script.resolve_device(args.device)
    default_dir = REPO_ROOT / "results" / ("featurizers_pythia_160m_SMOKE_TEST" if args.smoke_test else "featurizers_pythia_160m")
    args.output_dir = Path(args.output_dir) if args.output_dir else default_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.download_root = Path(args.download_root) if args.download_root else args.output_dir / "downloaded_weights_TEMPORARY"
    if args.checkpoint_steps is None:
        args.checkpoint_steps = list(COLD_START_REFERENCE_STEPS) if args.stage == "cold" else backward_chain_steps()
    unknown = [step for step in args.checkpoint_steps if step not in ALL_PYTHIA_CHECKPOINT_STEPS]
    if unknown:
        sys.exit(f"not published Pythia checkpoints: {unknown}")


def saved_fit_labels(args) -> list[str]:
    return sorted(path.stem for path in (args.output_dir / "fits").glob("*.json"))


def run_pythia_featurizer_stage(args, provenance: dict, stage: str, on_link_done=None) -> dict:
    """Run one stage with finalized args. Returns {'labels': fits of this stage, 'seconds', 'text_source'}."""
    started = time.time()
    tag = f"__{args.run_record_tag}" if args.run_record_tag else ""
    gpt2_featurizer_script.write_json(
        args.output_dir / f"run_provenance__{stage}{tag}.json",
        {"provenance": provenance, "arguments": {k: str(v) for k, v in vars(args).items() if k != "on_output_written"}})
    if stage == "metrics":
        labels = args.labels if args.labels else saved_fit_labels(args)
        stage_metrics(args, labels)
        return {"labels": labels, "seconds": time.time() - started, "text_source": None}
    token_sets = gpt2_featurizer_script.load_or_build_token_sets(args, load_pythia_tokenizer(args.repository))
    loader = PythiaCheckpointLoader(args.repository, args.download_root, args.device)
    try:
        if stage == "sweep":
            labels = stage_sweep(args, loader, token_sets)
        elif stage == "seeds":
            labels = stage_seeds(args, loader, token_sets)
        elif stage == "cold":
            labels = stage_cold(args, loader, token_sets)
        elif stage == "chain":
            labels = stage_chain(args, loader, token_sets, on_link_done)
        elif stage == "null":
            labels = stage_null(args, loader, token_sets, on_link_done)
        else:
            raise ValueError(f"unknown stage {stage!r}; choose from {STAGES}")
    finally:
        loader.release()
    seconds = time.time() - started
    gpt2_featurizer_script.write_json(args.output_dir / f"timings__{stage}{tag}.json",
                                      {"seconds": seconds, "device": args.device, "text_source": token_sets["source_used"]})
    gpt2_featurizer_script.notify_output_written(args)
    print(f"[featurizers-pythia] stage {stage} done in {seconds:.1f} s ({args.device})", flush=True)
    return {"labels": labels, "seconds": seconds, "text_source": token_sets["source_used"]}


def apply_smoke_settings(args) -> None:
    """Tiny dictionaries and token counts (the pre-registration 03 smoke settings), two chain links, one null link."""
    gpt2_featurizer_script.apply_smoke_settings(args)
    args.smoke_test, args.seeds, args.num_null_links = True, [1], 1
    args.checkpoint_steps = None


def main() -> None:
    args = build_argument_parser().parse_args()
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    if not args.smoke_test:
        finalize_arguments(args)
        run_pythia_featurizer_stage(args, provenance, args.stage)
        return
    apply_smoke_settings(args)
    for stage, steps in (("sweep", None), ("seeds", None), ("cold", [0]), ("chain", list(SMOKE_CHAIN_STEPS)),
                         ("null", None), ("metrics", None)):
        args.stage, args.checkpoint_steps = stage, steps
        finalize_arguments(args)
        run_pythia_featurizer_stage(args, provenance, stage)


if __name__ == "__main__":
    main()
