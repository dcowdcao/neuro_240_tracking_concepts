"""Manifold-aware board experiment: train one (topology, seed) walk model and measure its geometry over training.

Writes results/<experiment_name>/<topology>_seed<k>/:
  dataset_metadata.json           held-out edges, labels, seeds, vocabulary
  checkpoints/step_XXXXXX.pt      model state dicts (gitignored)
  training_log.jsonl              batch losses (destination-node and full next-token)
  evaluation_records.jsonl        per checkpoint: seen-edge validation and held-out-edge accuracy (seam / non-seam)
  geometry_metrics.jsonl          per checkpoint and site: RSA model-selection vector, seam-pair RSA,
                                  Betti summaries (at the configured persistent-homology checkpoints)
  persistence_diagrams/step_XXXXXX.json, node_representations/step_XXXXXX.npz (gitignored)
  run_summary.json                config, git commit + dirty flag, runtime, file index

Distance-supervised runs (a config with a ``distance_supervision`` section, configs/board_distance_supervision_8x8.yaml):
one run per (topology, metric, arm, seed), selected with --topology / --metric / --arm / --seed, written to
results/<experiment_name>/<topology>__<metric>__<arm>__seed<k>/ with, in addition to everything above:
  dataset_metadata.json["distance_supervision"]   metric, profile, edge lengths, arm, pair classes, d_true,
                                                  d_train_graph, d_twin, bin width, number of bins, seeds
  distance_predictions/step_XXXXXX.npz            predicted bin of all ordered pairs at every checkpoint (gitignored)
  evaluation_records.jsonl: distance_by_pair_class, distance_predictions_path
Configs without that section (pre-registrations 02 and 07) run exactly as before.

Seam exposure runs (a config with a ``seam_exposure`` section, configs/board_seam_exposure_8x8.yaml): one run per
(topology, seam share, hold-out level, seed), selected with --topology / --seam-share / --hold-out-level / --seed,
written to results/<experiment_name>/<topology>__<seam share>__heldout<k>__seed<s>/ (controls: ...__control__seed<s>/)
with, in addition to everything a pre-registration 07 run saves:
  dataset_metadata.json["seam_exposure"]   seam share condition, weight w, realised left-right seam share, reversal
                                           share, edge-column visit share, per-edge traversal counts, hold-out level,
                                           held-out edges by kind, trained left-right seam edges, the 07 set it
                                           derives from, seeds
  evaluation_records.jsonl: training_distribution_validation_* (the second validation set, drawn from the cell's own
                            training distribution; validation_* is on uniform walks in every cell) and
                            held_out_edge_predicted_square_counts_by_directed_edge (which square is predicted on the
                            final-move test walks of each held-out directed edge)
Configs without that section (pre-registrations 02, 07 and 14) run exactly as before.

The script prints no metric values (only progress and paths), so a pipeline check cannot bias anything.

Usage:
  .venv/bin/python scripts/run_board_walk_experiment.py --config configs/board_walk_experiment_SMOKE.yaml --smoke-test
  .venv/bin/python scripts/run_board_walk_experiment.py --config <config> --topology torus --seed 1
  ... --skip-training      recompute geometry from existing checkpoints in the run directory
  .venv/bin/python scripts/run_board_walk_experiment.py --config configs/board_distance_supervision_8x8.yaml \
      --smoke-test --topology mobius --metric curved --arm leak_free
  .venv/bin/python scripts/run_board_walk_experiment.py --config configs/board_seam_exposure_8x8.yaml \
      --smoke-test --topology klein_bottle --seam-share seam_biased_w8 --hold-out-level 4
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.board_map_forcing_metrics import extract_current_location_representations  # noqa: E402
from src.analysis.board_representation_geometry import (  # noqa: E402
    board_residual_stream_site_names,
    extract_node_token_representations,
    persistent_homology_betti_summary,
    rsa_model_selection_matrix,
    seam_pair_rsa,
)
from src.models.build_board_walk_transformer import (  # noqa: E402
    BoardWalkTransformerArchitecture,
    build_board_walk_transformer_from_architecture,
    build_board_walk_transformer_with_appended_tokens,
    count_trainable_parameters,
)
from src.data.board_seam_exposure_walks import SeamExposureCondition  # noqa: E402
from src.utils.board_distance_supervision_run_grid import all_boards, distance_supervision_run_name  # noqa: E402
from src.utils.board_seam_exposure_run_grid import (  # noqa: E402
    list_seam_exposure_cells,
    normalize_hold_out_level,
    seam_exposure_run_name,
)
from src.training.train_board_walk_transformer import (  # noqa: E402
    BoardWalkTrainingConfig,
    attach_distance_supervision_to_board_walk_datasets,
    build_board_walk_datasets,
    build_checkpoint_schedule,
    checkpoint_path_for_step,
    derive_run_seeds,
    load_board_walk_checkpoint,
    resolve_device,
    train_board_walk_transformer,
)

SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
# distance_supervision.model_initialisation (distance-supervised configs only):
#   fresh_with_extended_vocabulary         the usual initialiser with run_seeds["model_init"] on the larger vocabulary;
#                                          the initial weights then differ from the walk-only model's
#                                          (implemented and tested, but NOT the registered choice).
#   walk_only_weights_plus_new_token_rows  every parameter shared with the walk-only model starts at that model's
#                                          initial value; only the appended tokens' rows are newly drawn.
#                                          REGISTERED choice of pre-registration 14, section 2.5 (the pairing covers
#                                          the data and the initial weights of shared parameters).
DISTANCE_MODEL_INITIALISATION_CHOICES = ("fresh_with_extended_vocabulary", "walk_only_weights_plus_new_token_rows")
# Applied on top of any config with --smoke-test, so even the DRAFT config runs tiny (< 2 min on CPU).
SMOKE_TEST_OVERRIDES: dict = {
    "data": {
        "walk_length_in_moves": 8,
        "num_train_walks": 400,
        "num_validation_walks": 128,
        "num_held_out_edges": 4,
        "num_test_walks_per_held_out_directed_edge": 4,
    },
    "model": {"n_layers": 2, "d_model": 32, "n_heads": 2, "d_mlp": 64},
    "training": {
        "num_steps": 30,
        "batch_size": 16,
        "warmup_steps": 5,
        "log_spaced_checkpoint_steps": [0, 10, 20],
        "linear_checkpoint_interval": 1000,
        "training_log_interval": 5,
        "evaluation_batch_size": 128,
        "device": "cpu",
    },
    "geometry": {"persistent_homology": {"checkpoint_steps": [0]}},
}


def build_seam_exposure_condition(seam_exposure_config: dict, seam_share: str, hold_out_level: int | str) -> SeamExposureCondition:
    """The SeamExposureCondition of one cell from the config's seam_exposure section."""
    weight = seam_exposure_config["seam_share_conditions"][seam_share]["left_right_seam_crossing_weight"]
    return SeamExposureCondition(
        seam_share_condition=seam_share,
        left_right_seam_crossing_weight=None if weight is None else float(weight),
        hold_out_level=hold_out_level,
        base_experiment=seam_exposure_config.get("base_experiment"),
    )


def deep_update(base: dict, overrides: dict) -> dict:
    """Recursively merge ``overrides`` into a copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def read_git_state(repo_root: Path) -> dict:
    """Commit hash and whether the working tree has uncommitted changes (None if git is unavailable)."""
    def run_git(*arguments: str) -> str | None:
        try:
            completed = subprocess.run(["git", *arguments], cwd=repo_root, capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return completed.stdout

    commit = run_git("rev-parse", "HEAD")
    porcelain = run_git("status", "--porcelain")
    # Pre-registration 02, Amendment 1: "dirty" = a TRACKED file differs from HEAD (what can make the code differ
    # from the recorded commit). Untracked files, e.g. earlier models' result files written during the campaign,
    # are listed but do not count; otherwise the second model of a campaign would refuse to start.
    lines = porcelain.splitlines() if porcelain else []
    return {
        "git_commit": commit.strip() if commit is not None else None,
        "git_dirty": any(not line.startswith("??") for line in lines if line.strip()) if porcelain is not None else None,
        "git_status_porcelain": lines,
    }


def build_training_config(training_section: dict, batch_order_seed: int, device: str) -> BoardWalkTrainingConfig:
    values = dict(training_section)
    values.update(batch_order_seed=batch_order_seed, device=device)
    for key in ("adam_betas", "log_spaced_checkpoint_steps"):
        if key in values:
            values[key] = tuple(values[key])
    return BoardWalkTrainingConfig(**values)


def analyze_checkpoint_geometry(
    model,
    datasets,
    geometry_config: dict,
    board_size: int,
    step: int,
    compute_homology: bool,
    run_directory: Path,
) -> dict:
    """Geometry record for one checkpoint (all sites); also writes diagrams / representations files."""
    sites = (
        board_residual_stream_site_names(model.cfg.n_layers)
        if geometry_config.get("sites", "all") == "all"
        else list(geometry_config["sites"])
    )
    representation_walks = geometry_config.get("representation_walks", "validation")
    sequences = {"validation": datasets.validation_sequences, "train": datasets.train_sequences}[representation_walks]
    representations = extract_node_token_representations(
        model,
        sequences,
        datasets.square_labels,
        board_size,
        sites=sites,
        first_position_to_include=int(geometry_config.get("first_position_to_include", 1)),
    )
    candidates = tuple(geometry_config["candidate_topologies"])
    homology_config = geometry_config["persistent_homology"]
    record: dict = {
        "step": step,
        "occurrence_count_min": int(representations.occurrence_counts.min()),
        "occurrence_count_median": float(np.median(representations.occurrence_counts)),
        "occurrence_count_max": int(representations.occurrence_counts.max()),
        "by_site": {},
    }
    diagrams_by_site = {}
    for site in sites:
        node_representations = representations.representations_by_site[site]
        site_record = {
            "rsa_model_selection": rsa_model_selection_matrix(node_representations, board_size, candidates),
            "seam_pair_rsa": [
                seam_pair_rsa(node_representations, board_size, topology_a, topology_b).to_dict()
                for topology_a, topology_b in geometry_config["seam_pair_comparisons"]
            ],
        }
        if compute_homology:
            summary = persistent_homology_betti_summary(
                node_representations,
                coefficient_fields=tuple(homology_config["coefficient_fields"]),
                maxdim=int(homology_config["maxdim"]),
                persistence_threshold_fraction=float(homology_config["persistence_threshold_fraction"]),
            )
            site_record["persistent_homology"] = summary.to_dict(include_diagrams=False)
            diagrams_by_site[site] = summary.to_dict(include_diagrams=True)
        record["by_site"][site] = site_record

    if diagrams_by_site:
        diagram_path = run_directory / "persistence_diagrams" / f"step_{step:06d}.json"
        diagram_path.parent.mkdir(parents=True, exist_ok=True)
        diagram_path.write_text(json.dumps(diagrams_by_site))
        record["persistence_diagrams_path"] = str(diagram_path.relative_to(run_directory))
    npz_arrays = representations.to_npz_dict()
    if datasets.sequence_format != "dense":
        # Sparse-observation format (pre-registration 07 DRAFT): also the current-location representations at direction
        # positions (src/analysis/board_map_forcing_metrics.py), with the same RSA point estimates, saved alongside.
        locations = extract_current_location_representations(
            model, datasets.validation_sequences, datasets.validation_current_square_tokens, datasets.square_labels,
            board_size, sites=sites,
        )
        record["location_occurrence_count_min"] = int(locations.occurrence_counts.min())
        record["location_by_site"] = {
            site: {"rsa_model_selection": rsa_model_selection_matrix(locations.representations_by_site[site], board_size, candidates)}
            for site in sites
        }
        npz_arrays.update({f"location_site::{site}": values for site, values in locations.representations_by_site.items()})
        npz_arrays["location_occurrence_counts"] = locations.occurrence_counts
    if geometry_config.get("save_node_representations", True):
        representation_path = run_directory / "node_representations" / f"step_{step:06d}.npz"
        representation_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(representation_path, **npz_arrays)
        record["node_representations_path"] = str(representation_path.relative_to(run_directory))
    return record


def main(argv: list[str] | None = None, on_checkpoint: Callable[[int], None] | None = None) -> dict:
    """Run one (topology, seed). ``argv`` defaults to sys.argv[1:]. ``on_checkpoint(step)`` (optional) is called after
    every checkpoint's weights + evaluation record and after every checkpoint's geometry record are written, e.g. to
    commit a Modal Volume (modal_apps/run_board_campaign_on_modal.py). Returns the run summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true", help="tiny run (<2 min CPU); output dir gets _SMOKE_TEST")
    parser.add_argument("--topology", type=str, default=None, help="default: first entry of data.topologies")
    parser.add_argument("--seed", type=int, default=None, help="default: first entry of data.seeds")
    parser.add_argument(
        "--metric", type=str, default=None,
        help="distance-supervised configs only: uniform | curved (default: the metric of the first listed board of --topology)",
    )
    parser.add_argument(
        "--arm", type=str, default=None,
        help="distance-supervised configs only: leak_free | all_pairs (default: first entry of distance_supervision.arms)",
    )
    parser.add_argument(
        "--seam-share", type=str, default=None,
        help="seam exposure configs only: uniform | seam_biased_w8 (default: the first listed cell of --topology)",
    )
    parser.add_argument(
        "--hold-out-level", type=str, default=None,
        help="seam exposure configs only: 4 | 2 | 1 | 0 | control (default: the first level of the (topology, seam share) cell)",
    )
    parser.add_argument("--device", type=str, default=None, help="override training.device (auto|cpu|mps|cuda)")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--skip-training", action="store_true", help="reuse checkpoints already in the run directory")
    parser.add_argument(
        "--allow-unregistered-run", action="store_true",
        help="permit a non-smoke run of a config with preregistered: false (exploration only; never for results)",
    )
    parser.add_argument(
        "--allow-dirty-tree", action="store_true",
        help="permit a non-smoke run from a working tree with uncommitted changes (recorded in run_summary.json)",
    )
    parser.add_argument(
        "--recorded-git-state", type=str, default=None,
        help="JSON {git_commit, git_dirty, git_status_porcelain} recorded by a launcher, for containers without git "
             "(modal_apps/run_board_campaign_on_modal.py); replaces reading git here, and is recorded as such",
    )
    parser.add_argument(
        "--skip-geometry", action="store_true",
        help="behaviour only: train and evaluate, but extract no representations and compute no geometry "
             "(pre-registration 07 validity check)",
    )
    args = parser.parse_args(argv)

    started = time.time()
    if args.recorded_git_state is not None:
        recorded = json.loads(args.recorded_git_state)
        git_state = {key: recorded[key] for key in ("git_commit", "git_dirty", "git_status_porcelain")}
    else:
        git_state = read_git_state(REPO_ROOT)  # read before writing any output
    config = yaml.safe_load(args.config.read_text())
    if args.smoke_test:
        registered_num_held_out_edges = config["data"]["num_held_out_edges"]
        config = deep_update(config, SMOKE_TEST_OVERRIDES)
        if config.get("seam_exposure") is not None:
            # the hold-out levels are defined on the 8-edge pre-registration 07 set, so the generic override (4) is undone
            config["data"]["num_held_out_edges"] = registered_num_held_out_edges
    elif not config.get("preregistered", False) and not args.allow_unregistered_run:
        sys.exit(
            f"{args.config} is not pre-registered (preregistered: false). Run with --smoke-test for a pipeline "
            "check, or pre-register the experiment first."
        )
    if not args.smoke_test and git_state["git_dirty"] and not args.allow_dirty_tree:
        sys.exit(
            "The working tree has uncommitted changes; a non-smoke run must start from a clean commit so its "
            "results can be traced to the frozen pre-registration (or pass --allow-dirty-tree, which is recorded)."
        )
    if args.device is not None:
        config["training"]["device"] = args.device

    data_config, model_config, geometry_config = config["data"], config["model"], config["geometry"]
    topology = args.topology or data_config["topologies"][0]
    seed = int(args.seed if args.seed is not None else data_config["seeds"][0])
    board_size = int(data_config["board_size"])
    experiment_name = config["experiment_name"]
    if args.smoke_test and SMOKE_TEST_SUFFIX not in experiment_name:
        experiment_name += SMOKE_TEST_SUFFIX
    # Distance supervision (optional section; absent in pre-registrations 02 and 07, whose runs are unchanged).
    distance_config = config.get("distance_supervision")
    # Seam exposure (optional section; absent in pre-registrations 02, 07 and 14, whose runs are unchanged).
    seam_exposure_config = config.get("seam_exposure")
    metric = arm = seam_share = hold_out_level = seam_exposure_condition = None
    if distance_config is not None and seam_exposure_config is not None:
        sys.exit(f"{args.config} has both a distance_supervision and a seam_exposure section; they cannot be combined.")
    if seam_exposure_config is None and (args.seam_share is not None or args.hold_out_level is not None):
        sys.exit(f"--seam-share / --hold-out-level need a config with a seam_exposure section ({args.config} has none).")
    if distance_config is None and (args.metric is not None or args.arm is not None):
        sys.exit(f"--metric / --arm need a config with a distance_supervision section ({args.config} has none).")
    if seam_exposure_config is not None:
        cells = list_seam_exposure_cells(config)
        if args.topology is None:
            topology = cells[0][0]
        shares_of_topology = [cell_share for cell_topology, cell_share, _level in cells if cell_topology == topology]
        seam_share = args.seam_share or (shares_of_topology[0] if shares_of_topology else None)
        levels_of_cell = [level for cell_topology, cell_share, level in cells if (cell_topology, cell_share) == (topology, seam_share)]
        try:
            hold_out_level = normalize_hold_out_level(args.hold_out_level) if args.hold_out_level is not None else (
                levels_of_cell[0] if levels_of_cell else None)
        except ValueError as error:
            sys.exit(f"--hold-out-level: {error}")
        if (topology, seam_share, hold_out_level) not in cells:
            sys.exit(f"cell ({topology}, {seam_share}, {hold_out_level}) is not in seam_exposure.cells of {args.config}: {cells}")
        seam_exposure_condition = build_seam_exposure_condition(seam_exposure_config, seam_share, hold_out_level)
        run_name = seam_exposure_run_name(topology, seam_share, hold_out_level, seed)
    elif distance_config is None:
        run_name = f"{topology}_seed{seed}"
    else:
        boards = all_boards(config)
        if args.topology is None:
            topology = boards[0][0]
        metrics_of_topology = [board_metric for board_topology, board_metric in boards if board_topology == topology]
        metric = args.metric or (metrics_of_topology[0] if metrics_of_topology else None)
        arm = args.arm or distance_config["arms"][0]
        if (topology, metric) not in boards:
            sys.exit(f"board ({topology}, {metric}) is not in distance_supervision.stages of {args.config}: {boards}")
        if arm not in distance_config["arms"]:
            sys.exit(f"arm {arm!r} is not in distance_supervision.arms of {args.config}: {distance_config['arms']}")
        if distance_config["model_initialisation"] not in DISTANCE_MODEL_INITIALISATION_CHOICES:
            sys.exit(f"distance_supervision.model_initialisation must be one of {DISTANCE_MODEL_INITIALISATION_CHOICES}.")
        run_name = distance_supervision_run_name(topology, metric, arm, seed)
    run_directory = args.results_root / experiment_name / run_name
    run_directory.mkdir(parents=True, exist_ok=True)
    device = resolve_device(config["training"]["device"])
    run_seeds = derive_run_seeds(seed)
    computed_sites = (
        board_residual_stream_site_names(int(model_config["n_layers"]))
        if geometry_config.get("sites", "all") == "all"
        else list(geometry_config["sites"])
    )
    primary_site = geometry_config.get("primary_site")
    if primary_site is not None and primary_site not in computed_sites:
        sys.exit(f"geometry.primary_site {primary_site!r} is not among the computed sites {computed_sites}.")
    condition = "" if distance_config is None else f" metric={metric} arm={arm}"
    if seam_exposure_config is not None:
        condition = f" seam_share={seam_share} hold_out_level={hold_out_level}"
    print(f"[board-walk] {topology}{condition} seed={seed} device={device} -> {run_directory}", flush=True)

    sequence_format_options = {}  # empty for pre-registration 02 configs (dense format, no sequence_format key)
    if data_config.get("sequence_format", "dense") != "dense":
        sequence_format_options = dict(
            sequence_format=data_config["sequence_format"],
            observation_probability=float(data_config["observation_probability"]),
            mid_path_num_moves_after_held_out_move=int(data_config.get("mid_path_num_moves_after_held_out_move", 1)),
        )
    seam_exposure_options = {} if seam_exposure_condition is None else {"seam_exposure": seam_exposure_condition}
    datasets = build_board_walk_datasets(
        topology=topology,
        board_size=board_size,
        num_train_walks=int(data_config["num_train_walks"]),
        walk_length_in_moves=int(data_config["walk_length_in_moves"]),
        num_held_out_edges=int(data_config["num_held_out_edges"]),
        num_test_walks_per_held_out_directed_edge=int(data_config["num_test_walks_per_held_out_directed_edge"]),
        num_validation_walks=int(data_config["num_validation_walks"]),
        seed=seed,
        seam_edge_fraction=float(data_config["seam_edge_fraction"]),
        **sequence_format_options,
        **seam_exposure_options,
    )
    if distance_config is not None:  # the walk arrays above are kept as they are; queries and distances are added
        datasets = attach_distance_supervision_to_board_walk_datasets(
            datasets, topology, seed, metric, arm,
            bin_width=float(distance_config["bin_width"]),
            num_bins=int(distance_config["num_bins"]),
            num_queries_per_step=int(distance_config["num_queries_per_step"]),
            query_loss_weight=float(distance_config["query_loss_weight"]),
            ordinary_held_out_fraction=float(distance_config["ordinary_held_out_fraction"]),
            tolerance=float(distance_config["held_out_dependence_tolerance"]),
        )
    (run_directory / "dataset_metadata.json").write_text(json.dumps(datasets.metadata, indent=2))

    architecture = BoardWalkTransformerArchitecture(
        vocab_size=datasets.vocabulary.vocab_size,
        n_ctx=datasets.train_sequences.shape[1],
        n_layers=int(model_config["n_layers"]),
        d_model=int(model_config["d_model"]),
        n_heads=int(model_config["n_heads"]),
        d_mlp=int(model_config["d_mlp"]),
    )
    training_config = build_training_config(config["training"], run_seeds["batch_order"], device)
    checkpoint_steps = build_checkpoint_schedule(
        training_config.num_steps, training_config.log_spaced_checkpoint_steps, training_config.linear_checkpoint_interval
    )

    training_runtime = None
    if not args.skip_training:
        if distance_config is None or distance_config["model_initialisation"] == "fresh_with_extended_vocabulary":
            model = build_board_walk_transformer_from_architecture(architecture, seed=run_seeds["model_init"], device=device)
        else:  # the walk-only model's initial weights for this seed + newly drawn rows for the appended tokens
            model = build_board_walk_transformer_with_appended_tokens(
                architecture,
                walk_vocab_size=datasets.distance_supervision.vocabulary.walk_vocabulary.vocab_size,
                seed=run_seeds["model_init"],
                appended_token_seed=datasets.distance_supervision.seeds["appended_token_initialisation"],
                device=device,
            )
        training_result = train_board_walk_transformer(
            model, architecture, datasets, training_config, run_directory, on_checkpoint=on_checkpoint
        )
        training_runtime = training_result.runtime_seconds
        print(f"[board-walk] trained {training_config.num_steps} steps in {training_runtime:.1f} s", flush=True)
        del model

    homology_steps = set(int(step) for step in geometry_config["persistent_homology"].get("checkpoint_steps", []))
    homology_steps.add(checkpoint_steps[-1])
    geometry_runtime = None
    if not args.skip_geometry:
        geometry_path = run_directory / "geometry_metrics.jsonl"
        geometry_path.write_text("")
        geometry_started = time.time()
        for step in checkpoint_steps:
            model, loaded_step = load_board_walk_checkpoint(checkpoint_path_for_step(run_directory / "checkpoints", step), device=device)
            assert loaded_step == step
            record = analyze_checkpoint_geometry(
                model, datasets, geometry_config, board_size, step, step in homology_steps, run_directory
            )
            with geometry_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            if on_checkpoint is not None:
                on_checkpoint(step)
        geometry_runtime = time.time() - geometry_started
        print(f"[board-walk] geometry for {len(checkpoint_steps)} checkpoints in {geometry_runtime:.1f} s", flush=True)

    held_out_records = datasets.metadata["held_out_directed_edges"]
    summary = {
        "experiment_name": experiment_name,
        "smoke_test": args.smoke_test,
        "preregistered": bool(config.get("preregistered", False)),
        "preregistration_status": config.get("preregistration_status"),
        "allow_dirty_tree": bool(args.allow_dirty_tree),
        "allow_unregistered_run": bool(args.allow_unregistered_run),
        "primary_site": primary_site,
        "topology": topology,
        "seed": seed,
        "run_seeds": run_seeds,
        "device": device,
        "torch_version": torch.__version__,
        **git_state,
        "config_path": str(args.config),
        "resolved_config": config,
        "architecture": architecture.to_dict(),
        "num_trainable_parameters": count_trainable_parameters(
            build_board_walk_transformer_from_architecture(architecture, seed=0, device="cpu")
        ),
        "training_config": asdict(training_config),
        "checkpoint_steps": checkpoint_steps,
        "persistent_homology_steps": sorted(homology_steps),
        "num_train_walks": int(datasets.train_sequences.shape[0]),
        "num_validation_walks": int(datasets.validation_sequences.shape[0]),
        "num_test_walks": int(datasets.test_sequences.shape[0]),
        "num_held_out_directed_edges": len(held_out_records),
        "num_held_out_seam_directed_edges": sum(record["is_seam_crossing"] for record in held_out_records),
        "training_runtime_seconds": training_runtime,
        "geometry_runtime_seconds": geometry_runtime,
        "total_runtime_seconds": time.time() - started,
        "files": {
            "dataset_metadata": "dataset_metadata.json",
            "training_log": "training_log.jsonl",
            "evaluation_records": "evaluation_records.jsonl",
            "geometry_metrics": "geometry_metrics.jsonl",
            "checkpoints": "checkpoints/",
        },
    }
    if datasets.distance_supervision is not None:  # keys added only when used
        supervision = datasets.distance_supervision
        summary.update(
            run_name=run_name,
            metric=metric,
            arm=arm,
            edge_length_profile=supervision.edge_lengths.profile,
            distance_supervision={
                "seeds": supervision.seeds,
                "vocabulary": supervision.vocabulary.to_dict(),
                "num_queries_per_step": supervision.num_queries_per_step,
                "query_loss_weight": supervision.query_loss_weight,
                "num_trained_ordered_pairs": int(supervision.trained_query_sequences.shape[0]),
                "num_unordered_pairs_by_class": supervision.metadata["num_unordered_pairs_by_class"],
                "model_initialisation": distance_config["model_initialisation"],
                "paired_walk_only_experiment": distance_config.get("paired_walk_only_experiment"),
            },
        )
        summary["files"]["distance_predictions"] = "distance_predictions/"
    if seam_exposure_condition is not None:  # keys added only when used
        seam_metadata = datasets.metadata["seam_exposure"]
        summary.update(
            run_name=run_name,
            seam_share=seam_share,
            hold_out_level=hold_out_level,
            num_training_distribution_validation_walks=int(datasets.training_distribution_validation_sequences.shape[0]),
            seam_exposure={
                key: seam_metadata[key]
                for key in ("seam_share_condition", "left_right_seam_crossing_weight",
                            "realised_left_right_seam_share", "reversal_share_of_left_right_seam_crossings",
                            "edge_column_visit_share", "traversals_per_trained_edge", "hold_out_level",
                            "level_2_is_mirror_pair", "held_out_left_right_seam_edges",
                            "held_out_top_bottom_seam_edges", "held_out_non_seam_edges", "trained_left_right_seam_edges",
                            "base_experiment", "held_out_set_identical_to_base", "seeds")
            },
        )
    if args.recorded_git_state is not None:  # keys added only when used, so pre-registration 02 summaries are unchanged
        summary["git_state_source"] = "recorded by the launcher (--recorded-git-state)"
    if args.skip_geometry:
        summary["geometry_skipped"] = True
        summary["files"].pop("geometry_metrics")
    (run_directory / "run_summary.json").write_text(json.dumps(summary, indent=2))
    note = " (SMOKE TEST: not a result)" if args.smoke_test else ""
    print(f"[board-walk] done in {summary['total_runtime_seconds']:.1f} s{note}; summary: {run_directory / 'run_summary.json'}")
    return summary


if __name__ == "__main__":
    main()
