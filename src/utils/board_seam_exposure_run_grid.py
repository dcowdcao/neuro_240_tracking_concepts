"""The run grid of the seam exposure board experiment: which (topology, seam share, hold-out level, seed) runs a
config describes, each run's directory name, and which cells of the design are existing walks-only runs.

Shared by scripts/run_board_walk_experiment.py, modal_apps/run_board_seam_exposure_on_modal.py and
scripts/download_board_seam_exposure_from_modal_volume.py, so the three always agree. Standard library only.

Config section (configs/board_seam_exposure_8x8.yaml):
    seam_exposure:
      seam_share_conditions:                                         # name -> weight w of a left-right seam crossing
        uniform: {left_right_seam_crossing_weight: null}             #   (null = the unmodified uniform generator)
        seam_biased_w8: {left_right_seam_crossing_weight: 8.0}
      cells:                                                         # one entry per (topology, seam share)
        - {topology: mobius, seam_share: uniform, hold_out_levels: [2, 1, 0]}
        - {topology: cylinder, seam_share: seam_biased_w8, hold_out_levels: [control]}
      reused_walks_only_cells:                                       # cells that are runs of base_experiment
        - {topology: mobius, seam_share: uniform, hold_out_level: 4}
Run directory: <topology>__<seam share>__heldout<k>__seed<s> for a hold-out level k, and
<topology>__<seam share>__control__seed<s> for the controls, e.g. klein_bottle__seam_biased_w8__heldout2__seed1,
cylinder__seam_biased_w8__control__seed0.
"""

from __future__ import annotations

CONTROL_HOLD_OUT_LEVEL = "control"


def normalize_hold_out_level(level: int | str) -> int | str:
    """4 / "4" -> 4; "control" -> "control"."""
    if isinstance(level, str) and level.strip() == CONTROL_HOLD_OUT_LEVEL:
        return CONTROL_HOLD_OUT_LEVEL
    if isinstance(level, bool):
        raise ValueError(f"hold-out level must be a non-negative integer or 'control', got {level!r}")
    try:
        number = int(level)
    except (TypeError, ValueError):
        raise ValueError(f"hold-out level must be a non-negative integer or 'control', got {level!r}") from None
    if number < 0 or str(level).strip() != str(number):
        raise ValueError(f"hold-out level must be a non-negative integer or 'control', got {level!r}")
    return number


def hold_out_level_label(level: int | str) -> str:
    """4 -> "heldout4"; "control" -> "control" (the third part of a run name)."""
    level = normalize_hold_out_level(level)
    return CONTROL_HOLD_OUT_LEVEL if level == CONTROL_HOLD_OUT_LEVEL else f"heldout{level}"


def seam_exposure_run_name(topology: str, seam_share: str, hold_out_level: int | str, seed: int) -> str:
    return f"{topology}__{seam_share}__{hold_out_level_label(hold_out_level)}__seed{int(seed)}"


def list_seam_exposure_cells(config: dict) -> list[tuple[str, str, int | str]]:
    """Every (topology, seam share, hold-out level) cell that is RUN, in config order."""
    section = config["seam_exposure"]
    cells = []
    for entry in section["cells"]:
        if entry["seam_share"] not in section["seam_share_conditions"]:
            raise ValueError(f"seam share {entry['seam_share']!r} is not in seam_exposure.seam_share_conditions")
        for level in entry["hold_out_levels"]:
            cells.append((str(entry["topology"]), str(entry["seam_share"]), normalize_hold_out_level(level)))
    if len(set(cells)) != len(cells):
        raise ValueError("seam_exposure.cells lists a (topology, seam share, hold-out level) cell twice")
    return cells


def list_seam_exposure_runs(config: dict) -> list[dict]:
    """One dict per run (topology, seam_share, hold_out_level, seed, run_name), ordered by seed, then cell."""
    return [
        {"topology": topology, "seam_share": seam_share, "hold_out_level": level, "seed": int(seed),
         "run_name": seam_exposure_run_name(topology, seam_share, level, int(seed))}
        for seed in config["data"]["seeds"]
        for topology, seam_share, level in list_seam_exposure_cells(config)
    ]


def list_reused_walks_only_runs(config: dict) -> list[dict]:
    """The cells of the design that are NOT rerun: existing runs of ``seam_exposure.base_experiment`` (walks only).

    One dict per (cell, seed): topology, seam_share, hold_out_level, seed, experiment_name and run_name (that
    experiment's own run directory name, <topology>_seed<s>).
    """
    section = config["seam_exposure"]
    return [
        {"topology": str(entry["topology"]), "seam_share": str(entry["seam_share"]),
         "hold_out_level": normalize_hold_out_level(entry["hold_out_level"]), "seed": int(seed),
         "experiment_name": str(section["base_experiment"]), "run_name": f"{entry['topology']}_seed{int(seed)}"}
        for seed in config["data"]["seeds"]
        for entry in section.get("reused_walks_only_cells", [])
    ]
