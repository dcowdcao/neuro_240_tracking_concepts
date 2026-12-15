"""Train BatchTopK SAEs and Vanilla BSFs on board-walk model checkpoints and measure node-manifold capture
(pre-registration 03, docs/preregistration/03_sae_vs_bsf_concept_manifolds.md, sections 2.2-2.3, and its
Amendment 2: the boards are the 15 map-forcing models of pre-registration 07, configs/board_map_forcing_8x8.yaml).

Stages (each refuses to run out of order; every stage is resumable: an output that exists is skipped):
  sweep       B1. One model, FINAL checkpoint: SAE (k = 3 l) and BSF (l blocks) for each l in --active-blocks,
              featurizer seed 0; held-out FVU / dead fraction only -> <output>/<model>/sweep_fits/*.json and
              <output>/<model>/sparsity_sweep.json (once every level is done).
  select      B2. Median over the sweep models (default: seed 0 of each topology) per (l, featurizer), then the
              pre-registered rule -> <output>/sparsity_selection.json. Reads no manifold metric.
  trajectory  B3 + B4. One model, every checkpoint (or --steps): cold-start fits at the selected l with featurizer
              seed --featurizer-seed (B3), plus --extra-featurizer-seeds at the model's FINAL checkpoint (B4);
              reconstruction + manifold metrics -> <output>/<model>/trajectory/*.json, featurizer weights ->
              <output>/<model>/featurizer_states/*.pt (gitignored).

Every output is labelled by representation space (pre-registration 03, decision 10): file names and records carry
`sae_batchtopk` (BatchTopK SAE) or `bsf_vanilla` (Vanilla BSF), e.g. trajectory/step_020000__bsf_vanilla__l4__fseed0.json.
A record's JSON is written last (atomically), after its featurizer state: an existing JSON means a finished fit.

Data (section 2.2 and Amendment 2): fresh walks on the model's training graph from a seed stream disjoint from
pre-registrations 02 / 07 (activation_caching.build_board_featurizer_walks), in the model's own sequence format
(pre-registration 07: sparse observation, p = 0.5, padding excluded), the same walks at every checkpoint of a model.
Manifold points: node representations from the model's validation walks at --site (default: the config's primary
site, blocks.0.hook_resid_pre).

Checkpoints are read from --runs-root/<topology>_seed<k>/checkpoints/step_XXXXXX.pt (default
results/<experiment>/; the weights come from the Modal Volume, see scripts/download_board_campaign_from_modal_volume.py
--include-checkpoints).

Guards: a non-smoke run needs a clean tracked tree, an experiment named in Amendment 2 and that amendment committed
in final form (the section must not say DRAFT). --untrained-step-0-only (timing) restricts every stage to the
UNTRAINED step-0 checkpoint and writes outside results/; it prints timings and paths only.

--smoke-test: builds an UNTRAINED tiny model (the board run script's smoke config), saves it as step 0 in
results/featurizers_board_SMOKE_TEST/, and runs sweep -> select -> trajectory on it with tiny featurizers.
It never reads a trained checkpoint. Prints only timings and paths, never metric values.

Usage (one model; the full B1-B4 schedule is scripts/run_board_featurizer_schedule_locally.py):
  .venv/bin/python scripts/train_featurizers_on_board_checkpoints.py --stage sweep --topology torus --seed 0 --device mps
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_board_walk_experiment import SMOKE_TEST_OVERRIDES, deep_update  # noqa: E402
from src.analysis.featurizer_manifold_metrics import (  # noqa: E402
    analyze_featurizer_on_board_nodes,
    plateau_check,
    select_matched_sparsity,
)
from src.featurizers.activation_caching import (  # noqa: E402
    build_board_featurizer_walks,
    cache_board_residual_activations,
    collect_board_node_occurrence_activations,
)
from src.featurizers.training import evaluate_reconstruction, matched_featurizer_pair, train_featurizer  # noqa: E402
from src.models.build_board_walk_transformer import (  # noqa: E402
    BoardWalkTransformerArchitecture,
    build_board_walk_transformer_from_architecture,
)
from src.training.train_board_walk_transformer import (  # noqa: E402
    build_board_walk_datasets,
    checkpoint_path_for_step,
    derive_run_seeds,
    load_board_walk_checkpoint,
    resolve_device,
    save_board_walk_checkpoint,
)
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402

KINDS = ("batchtopk_sae", "vanilla_bsf")
REPRESENTATION_SPACE = {"batchtopk_sae": "sae_batchtopk", "vanilla_bsf": "bsf_vanilla"}  # decision 10
DEFAULT_CONFIG = REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml"
PREREGISTRATION_PATH = REPO_ROOT / "docs" / "preregistration" / "03_sae_vs_bsf_concept_manifolds.md"
BOARD_AMENDMENT_HEADING = "### Amendment 2 (2026-11-30)"  # boards on the map-forcing models (pre-registration 07)
MODEL_DEVICE = "cpu"  # the board model forward (caching) always runs on the CPU; see load_checkpoint
EXPERIMENTS_IN_SCOPE = ("board_map_forcing_8x8",)  # Amendment 2: pre-registration 02 / 10 board models are out of scope
SMOKE_FEATURIZER_SETTINGS = dict(
    active_blocks=[2], num_blocks=16, num_sae_latents=48, featurizer_steps=20, batch_size=256, num_train_walks=200,
    num_heldout_walks=50, num_permutations=10, num_bootstrap=10, random_baseline_seeds=1, max_units=8,
    extra_featurizer_seeds=[1],
)
SMOKE_DATA_OVERRIDES = {"data": {"num_validation_walks": 512}}  # so every square occurs in the representation walks


# --------------------------------------------------------------------------- names, guards, small I/O helpers

def featurizer_output_name(step: int, kind: str, level: int, featurizer_seed: int) -> str:
    """File stem of one fit, labelled by representation space (decision 10)."""
    return f"step_{int(step):06d}__{REPRESENTATION_SPACE[kind]}__l{int(level)}__fseed{int(featurizer_seed)}"


def expected_trajectory_names(steps: list[int], final_step: int, level: int, featurizer_seed: int,
                              extra_featurizer_seeds: list[int]) -> list[str]:
    """B3 (featurizer seed at every step) + B4 (extra seeds at the final step) file stems for one model."""
    names = [featurizer_output_name(step, kind, level, featurizer_seed) for step in steps for kind in KINDS]
    names += [featurizer_output_name(final_step, kind, level, seed) for seed in extra_featurizer_seeds for kind in KINDS]
    return names


def board_amendment_status(preregistration_path: Path = PREREGISTRATION_PATH) -> str:
    """'missing' (no Amendment 2 section), 'draft' (the section says DRAFT) or 'final'."""
    text = Path(preregistration_path).read_text()
    start = text.find(BOARD_AMENDMENT_HEADING)
    if start < 0:
        return "missing"
    following = text.find("\n### ", start + len(BOARD_AMENDMENT_HEADING))
    section = text[start: following if following >= 0 else len(text)]
    return "draft" if "DRAFT" in section else "final"


def check_board_fits_allowed(experiment_name: str, preregistration_path: Path = PREREGISTRATION_PATH) -> None:
    """Refuse a real (non-smoke, non-timing) fit unless Amendment 2 is committed in final form and covers the experiment."""
    if experiment_name not in EXPERIMENTS_IN_SCOPE:
        raise SystemExit(f"Refusing: {experiment_name!r} is out of scope for board featurizers (pre-registration 03, "
                         f"Amendment 2 covers {EXPERIMENTS_IN_SCOPE} only).")
    status = board_amendment_status(preregistration_path)
    if status != "final":
        raise SystemExit(f"Refusing: pre-registration 03 {BOARD_AMENDMENT_HEADING!r} is {status} in {preregistration_path}. "
                         "Board featurizers are fit only after the amendment is committed in final form (Decisions at freeze 3).")


def write_json_atomically(path: Path, payload, compact: bool = True) -> None:
    """Write via a temporary file + rename, so an existing file is always complete. Per-fit records are compact
    (about 1,700 of them are committed); summaries pass compact=False."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    text = json.dumps(payload, separators=(",", ":"), default=float) if compact else json.dumps(payload, indent=2, default=float)
    temporary.write_text(text)
    os.replace(temporary, path)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def dataset_format_options(config: dict) -> dict:
    """The sequence-format keyword arguments of build_board_walk_datasets (empty for dense pre-registration 02 configs)."""
    data = config["data"]
    if data.get("sequence_format", "dense") == "dense":
        return {}
    return dict(sequence_format=data["sequence_format"], observation_probability=float(data["observation_probability"]),
                mid_path_num_moves_after_held_out_move=int(data.get("mid_path_num_moves_after_held_out_move", 1)))


def build_datasets(config: dict, topology: str, seed: int):
    data = config["data"]
    return build_board_walk_datasets(
        topology=topology, board_size=int(data["board_size"]), num_train_walks=int(data["num_train_walks"]),
        walk_length_in_moves=int(data["walk_length_in_moves"]), num_held_out_edges=int(data["num_held_out_edges"]),
        num_test_walks_per_held_out_directed_edge=int(data["num_test_walks_per_held_out_directed_edge"]),
        num_validation_walks=int(data["num_validation_walks"]), seed=seed, seam_edge_fraction=float(data["seam_edge_fraction"]),
        **dataset_format_options(config),
    )


def available_checkpoint_steps(run_directory: Path) -> list[int]:
    return sorted(int(path.stem.split("_")[1]) for path in (run_directory / "checkpoints").glob("step_*.pt"))


# --------------------------------------------------------------------------- per-model data and per-checkpoint fits

class ModelContext:
    """Everything that is fixed for one (topology, seed) model: datasets, featurizer walks, format."""

    def __init__(self, args, config: dict, topology: str, seed: int):
        started = time.time()
        self.board_size = int(config["data"]["board_size"])
        self.topology = topology
        self.datasets = build_datasets(config, topology, seed)
        options = dataset_format_options(config)
        self.sequence_format = options.get("sequence_format", "dense")
        self.padding_token_id = int(self.datasets.vocabulary.bos_token_id) if self.sequence_format != "dense" else None
        self.featurizer_train_walks, self.featurizer_heldout_walks = build_board_featurizer_walks(
            topology, self.board_size, int(config["data"]["walk_length_in_moves"]), self.datasets.square_labels,
            self.datasets.metadata["held_out_undirected_edges"], args.num_train_walks, args.num_heldout_walks, seed,
            sequence_format=self.sequence_format, observation_probability=float(options.get("observation_probability", 1.0)),
        )
        self.first_position = int(config["geometry"].get("first_position_to_include", 1))
        self.setup_seconds = time.time() - started


def cache_checkpoint_activations(args, context: ModelContext, model, with_occurrences: bool) -> dict:
    started = time.time()
    common = dict(first_position_to_include=context.first_position, padding_token_id=context.padding_token_id)
    cached = {
        "train": cache_board_residual_activations(model, context.featurizer_train_walks, [args.site], **common)[args.site],
        "heldout": cache_board_residual_activations(model, context.featurizer_heldout_walks, [args.site], **common)[args.site],
        "occurrences": None,
    }
    if with_occurrences:
        cached["occurrences"] = collect_board_node_occurrence_activations(
            model, context.datasets.validation_sequences, context.datasets.square_labels, context.board_size, args.site,
            first_position_to_include=context.first_position,
        )
    cached["seconds"] = time.time() - started
    return cached


def fit_one_featurizer(args, context: ModelContext, cached: dict, kind: str, level: int, seed: int,
                       with_manifold_metrics: bool) -> tuple[dict, object]:
    """One cold-start fit (+ section-4 metrics); returns (record, FeaturizerTrainingResult)."""
    specs = matched_featurizer_pair(int(cached["train"].shape[1]), args.num_blocks, level, args.block_size, args.num_sae_latents)
    started = time.time()
    result = train_featurizer(
        cached["train"], kind, specs[kind].num_units, specs[kind].active_units, args.featurizer_steps, args.lr, seed,
        block_size=args.block_size, batch_size=args.batch_size, device=args.device, heldout_activations=cached["heldout"],
        log_every=max(1, args.featurizer_steps // 20), eval_every=max(1, args.featurizer_steps // 5),
    )
    record = {
        "representation_space": REPRESENTATION_SPACE[kind], "kind": kind, "active_blocks": int(level),
        "featurizer_seed": int(seed), "spec": result.spec.to_dict(), "settings": result.settings,
        "steps_trained": result.steps_trained,
        "heldout_reconstruction": evaluate_reconstruction(result.featurizer, result.normalizer, cached["heldout"]),
        "plateau_check": plateau_check(result.training_curve), "training_curve": result.training_curve,
        "fit_seconds": time.time() - started, "num_train_activations": int(cached["train"].shape[0]),
        "num_heldout_activations": int(cached["heldout"].shape[0]),
    }
    if with_manifold_metrics:
        metrics_started = time.time()
        occurrences, node_index = cached["occurrences"]
        record["manifold_metrics"] = analyze_featurizer_on_board_nodes(
            result.featurizer, result.normalizer, occurrences, node_index, context.board_size, context.topology,
            max_units=args.max_units, num_permutations=args.num_permutations, num_bootstrap=args.num_bootstrap,
            num_random_baseline_seeds=args.random_baseline_seeds, seed=seed,
        )
        record["metrics_seconds"] = time.time() - metrics_started
    return record, result


def common_record_fields(args, context_format: str, step: int, block: str) -> dict:
    return {
        "preregistration": "03 (sections 2.2-2.3; Amendment 2)", "schedule_block": block, "experiment": args.experiment,
        "topology": args.topology, "seed": args.seed, "model_name": args.model_name, "checkpoint_step": int(step),
        "site": args.site, "sequence_format": context_format, "untrained_step_0_timing": bool(args.untrained_step_0_only),
        "device": args.device, "model_forward_device": MODEL_DEVICE, "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "git_commit": args.provenance.get("git_commit"), "git_tree_dirty": args.provenance.get("git_tree_dirty"),
    }


def save_featurizer_state(directory: Path, name: str, result) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f"{name}.pt.partial"
    torch.save(result.state(), temporary)
    os.replace(temporary, directory / f"{name}.pt")


def load_checkpoint(run_directory: Path, step: int):
    """The board model on the CPU. Its forward pass (activation caching) always runs on the CPU, whatever --device the
    featurizers use: it is cheap at the embedding site, and TransformerLens warns that MPS may be silently incorrect
    with torch 2.15 (TransformerLens issue 1178)."""
    model, loaded_step = load_board_walk_checkpoint(checkpoint_path_for_step(run_directory / "checkpoints", step), device=MODEL_DEVICE)
    if loaded_step != step:
        raise RuntimeError(f"checkpoint file for step {step} holds step {loaded_step}")
    return model


# --------------------------------------------------------------------------- stages

def sweep_step(args, run_directory: Path) -> int:
    steps = available_checkpoint_steps(run_directory)
    if not steps:
        raise SystemExit(f"no checkpoints under {run_directory / 'checkpoints'}")
    return 0 if args.untrained_step_0_only else steps[-1]


def stage_sweep(args, config, run_directory: Path, model_output: Path) -> dict:
    step = sweep_step(args, run_directory)
    timings = {"fits": {}, "checkpoint_step": step}
    pending = [(level, kind) for level in args.active_blocks for kind in KINDS
               if not (model_output / "sweep_fits" / f"{featurizer_output_name(step, kind, level, args.featurizer_seed)}.json").exists()]
    if pending:
        context = ModelContext(args, config, args.topology, args.seed)
        timings["setup_seconds"] = context.setup_seconds
        model = load_checkpoint(run_directory, step)
        cached = cache_checkpoint_activations(args, context, model, with_occurrences=False)
        timings["caching_seconds"] = cached["seconds"]
        for level, kind in pending:
            record, result = fit_one_featurizer(args, context, cached, kind, level, args.featurizer_seed, with_manifold_metrics=False)
            record.update(common_record_fields(args, context.sequence_format, step, "B1"))
            name = featurizer_output_name(step, kind, level, args.featurizer_seed)
            save_featurizer_state(model_output / "sweep_featurizer_states", name, result)  # every fit's weights are kept
            write_json_atomically(model_output / "sweep_fits" / f"{name}.json", record)
            timings["fits"][name] = record["fit_seconds"]
            print(f"[featurizers-board] B1 {args.model_name} step {step} {name}: {record['fit_seconds']:.1f} s", flush=True)
    sweep = {"topology": args.topology, "seed": args.seed, "model_name": args.model_name, "checkpoint_step": step,
             "site": args.site, "featurizer_seed": args.featurizer_seed, "by_level": {},
             "representation_spaces": dict(REPRESENTATION_SPACE)}
    for level in args.active_blocks:
        for kind in KINDS:
            path = model_output / "sweep_fits" / f"{featurizer_output_name(step, kind, level, args.featurizer_seed)}.json"
            if path.exists():
                entry = dict(json.loads(path.read_text())["heldout_reconstruction"])
                entry["representation_space"] = REPRESENTATION_SPACE[kind]
                sweep["by_level"].setdefault(str(level), {})[kind] = entry
    complete = all(len(sweep["by_level"].get(str(level), {})) == len(KINDS) for level in args.active_blocks)
    if complete:
        write_json_atomically(model_output / "sparsity_sweep.json", sweep, compact=False)
        print(f"[featurizers-board] sweep written -> {model_output / 'sparsity_sweep.json'}", flush=True)
    return timings


def stage_select(args, output_root: Path) -> dict:
    selection_path = output_root / "sparsity_selection.json"
    if selection_path.exists():
        print(f"[featurizers-board] {selection_path} exists: kept", flush=True)
        return {}
    sweeps = []
    for name in args.sweep_models:
        path = output_root / name / "sparsity_sweep.json"
        if not path.exists():
            sys.exit(f"{path} is missing: run --stage sweep for {name} first")
        sweeps.append(json.loads(path.read_text()))
    levels = sorted({int(level) for sweep in sweeps for level in sweep["by_level"]})
    median_by_level = {
        level: {kind: {metric: statistics.median(float(s["by_level"][str(level)][kind][metric]) for s in sweeps)
                       for metric in ("fvu", "dead_fraction")} for kind in KINDS}
        for level in levels
    }
    selection = select_matched_sparsity(median_by_level, args.max_fvu, args.max_dead_fraction)
    selection.update(sweep_models=list(args.sweep_models), median_reconstruction_by_level={str(k): v for k, v in median_by_level.items()},
                     representation_spaces=dict(REPRESENTATION_SPACE),
                     sweep_checkpoint_steps={f"{s['topology']}_seed{s['seed']}": s["checkpoint_step"] for s in sweeps},
                     untrained_step_0_timing=bool(args.untrained_step_0_only))
    write_json_atomically(selection_path, selection, compact=False)
    print(f"[featurizers-board] sparsity selection written -> {selection_path}", flush=True)
    return {}


def stage_trajectory(args, config, run_directory: Path, model_output: Path, output_root: Path) -> dict:
    selection_path = output_root / "sparsity_selection.json"
    if not selection_path.exists():
        sys.exit(f"{selection_path} is missing: run --stage select first (sparsity is selected before any manifold metric)")
    level = int(json.loads(selection_path.read_text())["selected_active_blocks"])
    available = available_checkpoint_steps(run_directory)
    if args.untrained_step_0_only:
        steps, final_step = [0], 0
    else:
        steps = available if args.steps is None else sorted(args.steps)
        final_step = available[-1]
        missing = sorted(set(steps) - set(available))
        if missing:
            sys.exit(f"checkpoints {missing} are not in {run_directory / 'checkpoints'}")
    timings = {"per_step": {}, "selected_active_blocks": level}
    context = None
    for step in steps:
        seeds = [args.featurizer_seed] + (list(args.extra_featurizer_seeds) if step == final_step else [])
        pending = [(seed, kind) for seed in seeds for kind in KINDS
                   if not (model_output / "trajectory" / f"{featurizer_output_name(step, kind, level, seed)}.json").exists()]
        if not pending:
            continue
        started = time.time()
        if context is None:
            context = ModelContext(args, config, args.topology, args.seed)
            timings["setup_seconds"] = context.setup_seconds
        model = load_checkpoint(run_directory, step)
        cached = cache_checkpoint_activations(args, context, model, with_occurrences=True)
        step_timing = {"caching_seconds": cached["seconds"], "fits": {}}
        for seed, kind in pending:
            record, result = fit_one_featurizer(args, context, cached, kind, level, seed, with_manifold_metrics=True)
            block = "B3" if seed == args.featurizer_seed else "B4"
            record.update(common_record_fields(args, context.sequence_format, step, block))
            name = featurizer_output_name(step, kind, level, seed)
            save_featurizer_state(model_output / "featurizer_states", name, result)
            write_json_atomically(model_output / "trajectory" / f"{name}.json", record)
            step_timing["fits"][name] = {"fit_seconds": record["fit_seconds"], "metrics_seconds": record["metrics_seconds"]}
        step_timing["step_seconds"] = time.time() - started
        timings["per_step"][str(step)] = step_timing
        print(f"[featurizers-board] {args.model_name} step {step}: {len(pending)} fit(s) in {step_timing['step_seconds']:.1f} s "
              f"(caching {cached['seconds']:.1f} s)", flush=True)
    return timings


# --------------------------------------------------------------------------- smoke model

def prepare_smoke_run(config: dict, run_directory: Path, topology: str, seed: int) -> None:
    """Save an UNTRAINED tiny model (smoke architecture, the run's init seed) as checkpoint step 0."""
    datasets = build_datasets(config, topology, seed)
    model_config = config["model"]
    architecture = BoardWalkTransformerArchitecture(
        vocab_size=datasets.vocabulary.vocab_size, n_ctx=datasets.train_sequences.shape[1],
        n_layers=int(model_config["n_layers"]), d_model=int(model_config["d_model"]),
        n_heads=int(model_config["n_heads"]), d_mlp=int(model_config["d_mlp"]),
    )
    model = build_board_walk_transformer_from_architecture(architecture, seed=derive_run_seeds(seed)["model_init"], device="cpu")
    save_board_walk_checkpoint(model, architecture, 0, checkpoint_path_for_step(run_directory / "checkpoints", 0))


# --------------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("sweep", "select", "trajectory"), default="sweep")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--untrained-step-0-only", action="store_true",
                        help="timing: every stage uses the UNTRAINED step-0 checkpoint; --output-root must be outside results/")
    parser.add_argument("--topology", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--runs-root", type=Path, default=None,
                        help="folder with <topology>_seed<k>/checkpoints/ (default: results/<experiment>)")
    parser.add_argument("--run-dir", type=Path, default=None, help="one model's run folder (default: <runs-root>/<topology>_seed<k>)")
    parser.add_argument("--output-root", type=Path, default=None, help="default: results/featurizers_board/<experiment>")
    parser.add_argument("--site", default=None, help="default: the config's geometry.primary_site")
    parser.add_argument("--steps", type=int, nargs="*", default=None, help="checkpoint steps (default: all)")
    parser.add_argument("--active-blocks", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--num-blocks", type=int, default=341)
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--num-sae-latents", type=int, default=1024)
    parser.add_argument("--featurizer-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--featurizer-seed", type=int, default=0)
    parser.add_argument("--extra-featurizer-seeds", type=int, nargs="*", default=[1, 2])
    parser.add_argument("--num-train-walks", type=int, default=30_000)
    parser.add_argument("--num-heldout-walks", type=int, default=3_000)
    parser.add_argument("--sweep-models", nargs="*", default=None, help="default: <topology>_seed0 for every topology")
    parser.add_argument("--max-fvu", type=float, default=0.10)
    parser.add_argument("--max-dead-fraction", type=float, default=0.50)
    parser.add_argument("--max-units", type=int, default=64)
    parser.add_argument("--num-permutations", type=int, default=1000)
    parser.add_argument("--num-bootstrap", type=int, default=1000)
    parser.add_argument("--random-baseline-seeds", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=None, help="torch CPU threads (default: torch's)")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    started = time.time()
    if args.num_threads:
        torch.set_num_threads(int(args.num_threads))
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test or args.untrained_step_0_only)
    args.provenance = provenance
    config = yaml.safe_load(args.config.read_text())
    if args.smoke_test:
        config = deep_update(deep_update(config, SMOKE_TEST_OVERRIDES), SMOKE_DATA_OVERRIDES)
        for key, value in SMOKE_FEATURIZER_SETTINGS.items():
            setattr(args, key, value)
    args.device = resolve_device(args.device)
    args.topology = args.topology or config["data"]["topologies"][0]
    args.seed = int(args.seed if args.seed is not None else config["data"]["seeds"][0])
    args.site = args.site or config["geometry"]["primary_site"]
    args.experiment = config["experiment_name"]
    args.model_name = f"{args.topology}_seed{args.seed}"
    if args.smoke_test:
        output_root = REPO_ROOT / "results" / "featurizers_board_SMOKE_TEST" / args.experiment
        shutil.rmtree(output_root, ignore_errors=True)  # a smoke test always starts from scratch (outputs are resumable)
        run_directory = output_root / args.model_name / "smoke_untrained_model"
        args.sweep_models = [args.model_name]
        prepare_smoke_run(config, run_directory, args.topology, args.seed)
    else:
        output_root = args.output_root or REPO_ROOT / "results" / "featurizers_board" / args.experiment
        runs_root = args.runs_root or REPO_ROOT / "results" / args.experiment
        run_directory = args.run_dir or runs_root / args.model_name
        args.sweep_models = args.sweep_models or [f"{topology}_seed0" for topology in config["data"]["topologies"]]
        if args.untrained_step_0_only:
            if Path(output_root).resolve().is_relative_to((REPO_ROOT / "results").resolve()):
                raise SystemExit("--untrained-step-0-only writes timing outputs outside results/: pass --output-root elsewhere")
        else:
            check_board_fits_allowed(args.experiment)
    model_output = output_root / args.model_name
    mode = "__smoke" if args.smoke_test else "__untrained_step_0_timing" if args.untrained_step_0_only else ""
    append_jsonl(model_output / f"run_provenance__{args.stage}{mode}.jsonl",
                 {"provenance": provenance, "arguments": {k: str(v) for k, v in vars(args).items() if k != "provenance"},
                  "run_directory": str(run_directory)})

    timings = {}
    for stage in (("sweep", "select", "trajectory") if args.smoke_test else (args.stage,)):
        stage_started = time.time()
        if stage == "sweep":
            details = stage_sweep(args, config, run_directory, model_output)
        elif stage == "select":
            details = stage_select(args, output_root)
        else:
            details = stage_trajectory(args, config, run_directory, model_output, output_root)
        timings[stage] = {"seconds": time.time() - stage_started, **details}
    total = time.time() - started
    append_jsonl(model_output / f"timings__{args.stage}{mode}.jsonl",
                 {"timings": timings, "total_seconds": total, "device": args.device, "torch_num_threads": torch.get_num_threads(),
                  "utc_timestamp": provenance.get("utc_timestamp")})
    print(f"[featurizers-board] done in {total:.1f} s ({args.device}, {torch.get_num_threads()} threads); stages: "
          + ", ".join(f"{k}={v['seconds']:.1f}s" for k, v in timings.items()), flush=True)


if __name__ == "__main__":
    main()
