"""Wait for the runs of a --spawn-only gate launch to finish and record their status in the launch record.

Reads results/gate_runs_launch_records/<timestamp>.json (function_call_ids), polls each Modal FunctionCall every
--poll-seconds, prints one status line per poll, and writes each run's final status (completed / failed / skipped)
plus timing back into the launch record under "results". It never prints or records metric values: the container's
return value carries only timing and paths (modal_apps/run_gate_on_modal.py), so a status check cannot bias anything.

  .venv/bin/python scripts/wait_for_spawned_gate_runs.py results/gate_runs_launch_records/20261207T034026Z.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path

TIMING_KEYS = ("run_name", "status", "wall_clock_seconds", "total_seconds", "final_step", "stop_reason",
               "geometry_metrics_status", "geometry_metrics_error", "gpu_name", "output_dir_on_volume")


def poll_once(calls: dict, finished: dict) -> None:
    import modal

    for run_name, call_id in calls.items():
        if run_name in finished:
            continue
        try:
            result = modal.FunctionCall.from_id(call_id).get(timeout=0)
        except TimeoutError:
            continue
        except Exception as error:  # noqa: BLE001 -- the run failed in its container
            finished[run_name] = {"run_name": run_name, "status": "failed", "error": f"{type(error).__name__}: {error}"}
            continue
        finished[run_name] = {key: result.get(key) for key in TIMING_KEYS if key in result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("launch_record", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--max-hours", type=float, default=3.0)
    args = parser.parse_args()

    record = json.loads(args.launch_record.read_text())
    calls = record["function_call_ids"]
    finished: dict = {}
    deadline = time.time() + args.max_hours * 3600
    while len(finished) < len(calls) and time.time() < deadline:
        poll_once(calls, finished)
        counts: dict = {}
        for result in finished.values():
            counts[result["status"]] = counts.get(result["status"], 0) + 1
        now = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"{now}  {len(finished)}/{len(calls)} finished {counts}", flush=True)
        if len(finished) < len(calls):
            time.sleep(args.poll_seconds)

    record["results"] = [finished.get(name, {"run_name": name, "status": "unknown (wait timed out)"}) for name in calls]
    record["status"] = "finished" if len(finished) == len(calls) else "partly finished"
    record["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    args.launch_record.write_text(json.dumps(record, indent=2))
    for result in record["results"]:
        wall = result.get("wall_clock_seconds")
        print(f"  {result['run_name']}: {result['status']}" + (f", {wall / 60:.2f} min" if wall else "")
              + (f" ({result['error']})" if result.get("error") else ""))


if __name__ == "__main__":
    main()
