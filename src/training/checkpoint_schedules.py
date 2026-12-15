"""Dense checkpoint schedules shared by the pre-registration 04 trainer and the gate (pre-registration 09).

A schedule is a list of (segment end, spacing) pairs: checkpoints every `spacing` steps up to `end`, then the next
segment; `end = None` means "up to num_steps". Step 0 and num_steps are always included.
"""

from __future__ import annotations

DENSE_CHECKPOINT_SEGMENTS: tuple[tuple[int | None, int], ...] = ((200, 10), (500, 25), (None, 100))  # pre-reg 04 draft


def dense_checkpoint_steps(num_steps: int, segments=DENSE_CHECKPOINT_SEGMENTS) -> list[int]:
    """[0, ..., num_steps] following `segments`, always including 0 and num_steps."""
    steps, start = {0}, 0
    for end, spacing in segments:
        stop = num_steps if end is None else min(end, num_steps)
        steps.update(range(start + spacing, stop + 1, spacing))
        start = stop
        if stop >= num_steps:
            break
    steps.add(num_steps)
    return sorted(s for s in steps if s <= num_steps)


def segments_from_config(segments) -> tuple[tuple[int | None, int], ...]:
    """JSON/YAML lists ([[200, 10], [None, 50]]) -> the tuple form."""
    return tuple((None if end is None else int(end), int(spacing)) for end, spacing in segments)
