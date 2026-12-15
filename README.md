# Tracking Concepts in Neural Networks

Experiments, analysis tools, and saved results for tracking concept geometry during neural-network training and
fine-tuning. By David Cao and Sophie Chen.

## Summary

We track how GPT-2 small's internal representations of concepts change as the model is fine-tuned, with LoRA or with
full fine-tuning, reading the residual stream at layer 7.

- **Calendar.** We fine-tune on a calendar in which April and August trade places. The two months move about halfway
  into each other's places on GPT-2's month circle (trade fraction 0.47-0.57 with LoRA, 0.38-0.44 with full
  fine-tuning), and no run completes the swap.
- **Mod 13.** Training on addition mod 13 bends GPT-2's number line toward a ring, but the ring does not close.
- **Boards.** We fine-tune on random walks over 8 x 8 boards glued into a flat grid, cylinder, Möbius strip, torus and
  Klein bottle. GPT-2 builds maps of the flat grid, cylinder and torus, but not of the two non-orientable boards, and
  it never predicts a held-out move across their flipped edge.
- **SAEs and BSFs.** A public GPT-2 SAE splits the month circle into one-month latents, our smaller SAE into runs of
  neighboring months, and our block-sparse featurizer (BSF) gives most of the year to a single block.

Most experiments were pre-registered. The plans and their recorded freeze dates are in
[`docs/preregistration/`](docs/preregistration/), and each decision report is in `results/<experiment>_decision/`.
This repository is a standalone snapshot: historical commit hashes, branch names and freeze-tag names in the
experiment records refer to the original runs; their Git history and tags are not included here.

## Setup

Python 3.11 on macOS (Apple silicon, MPS) or Linux (CUDA). We use [uv](https://github.com/astral-sh/uv) with a virtual
environment in `.venv/`.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

The upstream BSF and sae-manifold code is not committed. Clone it into `third_party/` at the pinned commits listed in
[`third_party/README.md`](third_party/README.md), then install BSF:

```bash
uv pip install --python .venv/bin/python --no-deps -e third_party/block-sparse-featurizer
```

Run the tests and every script from the repository root:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/<name>.py --help
```

GPU runs used A100s on [Modal](https://modal.com). The launchers are in `modal_apps/` and need a Modal account. Every
launch and its cost is logged in [`project_logs/COMPUTE_LEDGER.md`](project_logs/COMPUTE_LEDGER.md).

## Visualizations

| Visualization | Figure file | Script | Inputs |
|---|---|---|---|
| 1. Calendar swap | `figures/exploratory/gpt2_calendar_swap_finetuned_own_pca_and_trade_fraction_L7_seed0.pdf` | `scripts/exploratory/plot_gpt2_finetuning_pca_before_after_calendar_mod13_boards.py` | `results/gate_decision/decision.json` (in git); `results/gate_geometry_cache/<run>/geometry_step<N>.npz` for the 24 April-August runs (not in git) |
| 2. Mod 13 | `figures/exploratory/gpt2_mod13_number_arc_pca_L7_seed0.pdf` | same script | `data/modular_arithmetic_runs/main__*/geometry_step<N>.npz` (not in git) |
| 3. Board gluing | `figures/summary/board_gluing_diagrams.pdf` | `scripts/figures/make_figure_board_gluing_diagrams.py` | none: drawn from the move rules in `src/data/board_topologies.py` |
| 4. Boards on GPT-2 | `figures/exploratory/gpt2_boards_square_map_3d_L7_step3000_seed0.pdf` | same script as figures 1 and 2 | `data/board_lora_runs/lean__<board>__{lora16,full}__seed0/geometry_step03000.npz` (not in git); `results/board_lora_decision/decision.json` (in git) |
| 5. SAE and BSF units | `figures/exploratory/gpt2_concept_manifold_unit_ownership_L7.pdf` | `scripts/exploratory/plot_unit_ownership_of_gpt2_concept_manifolds.py` | step-0 activations of `seeds__T-lora16__april_august__seed0` and `main__mod13__full__seed0` (not in git); our SAE and BSF weights in `results/featurizers_gpt2/featurizer_states/` (not in git); the public SAE `gpt2-small-res-jb`, downloaded by SAELens |

Each figure is saved as PDF and PNG. Figures 1, 2 and 4 come from one script, which draws all of its figures in one
run and needs all their inputs. The unit-ownership script also writes its numbers to
`results/exploratory/unit_ownership_of_gpt2_concept_manifolds.json`.

Files marked "not in git" are activations (`.npz`) and featurizer weights (`.pt`) that are too large for GitHub. They
are on our Modal Volume `neuro240-results`, and each run's small logs in `data/` list them
(`data/gate_runs/LARGE_FILES_ON_MODAL_VOLUME.md`, `download_manifest.json`). To rebuild them, rerun the experiment:
`modal_apps/run_gate_on_modal.py` (calendar), `modal_apps/run_modular_arithmetic_on_modal.py` (mod 13),
`modal_apps/run_board_lora_on_modal.py` (boards) and `scripts/train_featurizers_on_gpt2.py` (SAE and BSF). The run
grids are in `configs/`.

## Main experiments

| Experiment | Pre-registration | Run grid | Main results |
|---|---|---|---|
| Calendar swap on GPT-2 | 01, 09 (dense checkpoints) | `configs/gate_run_grid.yaml` | `results/gate_decision/`, `results/gate_dense_timing_decision/`, `data/gate_runs/` |
| Mod 13 on GPT-2 | 04 | `configs/modular_arithmetic_run_grid.yaml` | `results/modular_arithmetic_decision/`, `data/modular_arithmetic_runs/` |
| Glued boards on GPT-2 | 10 (07 for the from-scratch models) | `configs/board_lora_run_grid.yaml` | `results/board_lora_decision/`, `data/board_lora_runs/` |
| SAEs and BSFs on GPT-2 | 03, 08 | set in `src/featurizers/` | `results/sae_vs_bsf_decision/`, `results/featurizer_improvements_decision/` |

Additional folders in `results/` contain board models trained from scratch
(pre-registrations 02, 14, 15), Pythia-160m across pretraining (05, 06), dense featurizer checkpoints (11),
training-time interventions (12), the mod-13 rerun (13) and month-token activation patching (16).

## Codespace map

| Path | Contents |
|---|---|
| `src/data/` | Dataset generators: calendar prompts and counterfactual statements, mod-13 facts, board topologies and random walks |
| `src/models/` | Loading GPT-2 (through TransformerLens) and Pythia checkpoints, residual-stream hooks, board-square tokens |
| `src/training/` | Fine-tuning loops (calendar, mod 13, board walks), the from-scratch board transformer, checkpoint schedules |
| `src/featurizers/` | Our BatchTopK SAE and BSF, activation caching, the public-SAE wrapper, Modal launch plans |
| `src/analysis/` | Geometry metrics (circles, RSA, swap), pre-registered decision rules, PCA/MDS/UMAP pictures and videos |
| `src/interventions/` | Training-time interventions (pre-registration 12) |
| `src/utils/` | Run grids and settings, the Modal budget guard, run provenance (commit hash in every output) |
| `scripts/` | Command-line entry points, named by what they do: `run_`, `train_`, `download_`, `summarize_`, `decide_`, `plot_`, `check_` |
| `scripts/exploratory/` | Exploratory analyses and visualizations |
| `scripts/figures/` | Shared plotting style, summary visualizations and board gluing diagrams |
| `modal_apps/` | Modal launchers, one per experiment |
| `configs/` | Run grids (YAML), one per experiment |
| `tests/` | pytest suite |
| `data/` | Small per-run logs synced from the Modal Volume: config, behavior and geometry metrics at every checkpoint |
| `results/` | Analysis outputs, one folder per experiment; `*_decision/` holds each pre-registered decision and `*_launch_records/` each Modal launch |
| `figures/exploratory/` | Exploratory visualizations |
| `figures/summary/` | Summary visualizations and board gluing diagrams |
| `figures/training_time_interventions/` | Intervention visualizations |
| `docs/preregistration/` | The pre-registrations, one file each |
| `docs/findings/` | One short write-up per finding |
| `docs/METRICS_GLOSSARY.md` | Plain-language definition of every metric |
| `docs/literature_check.md` | Research background and source checks |
| `docs/AUDIT_RESPONSES.md` | Our responses to the external audit of pre-registration 01 |
| `third_party/` | Pinned upstream repositories (only the README is committed) |
| `project_logs/PROGRESS.md` | Dated log of what ran and what it found |
| `project_logs/DESIGN_CHANGES.md` | Experimental design changes and their costs |
| `project_logs/COMPUTE_LEDGER.md` | Every Modal run and its cost (read by `src/utils/modal_budget_guard.py`) |

## Acknowledgments

We were generously provided with $250 in compute from AIST to use on safety and interpretability research.
