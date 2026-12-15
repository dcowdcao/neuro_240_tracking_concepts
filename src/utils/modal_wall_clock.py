"""Wall-clock estimate of a Modal launch under a container limit (standard library only; used by the launchers).

The Modal account allows at most 10 GPUs at once ACCOUNT-WIDE (COMPUTE_LEDGER.md header); each launcher caps itself
below that (max_containers = 8). Runs start in launch order, each as soon as a container frees (greedy list scheduling).
"""

from __future__ import annotations

import heapq

ACCOUNT_GPU_LIMIT = 10


def estimated_wall_clock_minutes(runs: list[dict], max_containers: int, worst_case: bool = False) -> float:
    """runs: dicts with `expected_minutes` and `worst_case_minutes`."""
    if not runs:
        return 0.0
    if not 1 <= max_containers <= ACCOUNT_GPU_LIMIT:
        raise ValueError(f"max_containers must be 1..{ACCOUNT_GPU_LIMIT} (the account-wide GPU limit)")
    slots = [0.0] * min(max_containers, len(runs))
    heapq.heapify(slots)
    finish = 0.0
    for run in runs:
        start = heapq.heappop(slots)
        end = start + float(run["worst_case_minutes"] if worst_case else run["expected_minutes"])
        finish = max(finish, end)
        heapq.heappush(slots, end)
    return finish
