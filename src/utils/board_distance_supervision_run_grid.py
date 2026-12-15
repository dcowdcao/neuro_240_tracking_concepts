"""The run grid of the distance-supervised board experiment: which (topology, metric, arm, seed) runs a config
describes, how its stages select them, and each run's directory name.

Shared by scripts/run_board_walk_experiment.py, modal_apps/run_board_distance_supervision_on_modal.py and
scripts/download_board_distance_supervision_from_modal_volume.py, so the three always agree. Standard library only.

Config section (configs/board_distance_supervision_8x8.yaml):
    distance_supervision:
      arms: [leak_free, all_pairs]
      stages:
        stage_1_uniform_boards: [[flat_grid, uniform], ...]     # (topology, metric)
        stage_2_curved_boards:  [[cylinder, curved], ...]
Run directory: <topology>__<metric>__<arm>__seed<k>, e.g. klein_bottle__curved__leak_free__seed0.
"""

from __future__ import annotations

STAGE_NAMES_BY_NUMBER: dict[int, str] = {1: "stage_1_uniform_boards", 2: "stage_2_curved_boards"}


def distance_supervision_run_name(topology: str, metric: str, arm: str, seed: int) -> str:
    return f"{topology}__{metric}__{arm}__seed{int(seed)}"


def stage_name(stage: int | str) -> str:
    """1 / 2 / "1" / "2" / a full stage name -> the stage's name in the config."""
    if isinstance(stage, str) and stage in STAGE_NAMES_BY_NUMBER.values():
        return stage
    try:
        return STAGE_NAMES_BY_NUMBER[int(stage)]
    except (KeyError, ValueError):
        raise ValueError(f"stage must be one of {sorted(STAGE_NAMES_BY_NUMBER)} or {sorted(STAGE_NAMES_BY_NUMBER.values())}, got {stage!r}") from None


def boards_of_stage(config: dict, stage: int | str) -> list[tuple[str, str]]:
    """The (topology, metric) boards of one stage, in config order."""
    return [(str(topology), str(metric)) for topology, metric in config["distance_supervision"]["stages"][stage_name(stage)]]


def all_boards(config: dict) -> list[tuple[str, str]]:
    """Every (topology, metric) board of the config: stage 1 first, then stage 2."""
    return [board for number in sorted(STAGE_NAMES_BY_NUMBER) for board in boards_of_stage(config, number)]


def list_distance_supervision_runs(config: dict, stage: int | str | None = None) -> list[dict]:
    """One dict per run (topology, metric, arm, seed, stage, run_name), ordered by seed, then board, then arm.

    ``stage`` None = both stages (stage 1's runs first).
    """
    stages = sorted(STAGE_NAMES_BY_NUMBER) if stage is None else [stage]
    runs = []
    for one_stage in stages:
        for seed in config["data"]["seeds"]:
            for topology, metric in boards_of_stage(config, one_stage):
                for arm in config["distance_supervision"]["arms"]:
                    runs.append({
                        "topology": topology, "metric": metric, "arm": str(arm), "seed": int(seed),
                        "stage": stage_name(one_stage),
                        "run_name": distance_supervision_run_name(topology, metric, str(arm), int(seed)),
                    })
    return runs
