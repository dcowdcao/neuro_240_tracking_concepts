"""Train BatchTopK SAEs and Vanilla BSFs on GPT-2 L7 activations and measure concept-manifold capture
(pre-registration 03, docs/preregistration/03_sae_vs_bsf_concept_manifolds.md).

Stages (run in this order; each refuses to run out of order):
  sweep       base GPT-2: fit SAE (k = 3 l) and BSF (l active blocks) for every l in --active-blocks on
              --num-train-tokens OpenWebText tokens; write held-out FVU / dead fraction; apply the
              pre-registered sparsity rule -> sparsity_selection.json. NO manifold metric is computed.
  seeds       base GPT-2, selected l only: the extra featurizer seeds (--seeds 1 2).
  manifold    base GPT-2, selected l: months / days capture, geometry preservation, plane alignment, for the
              featurizer seeds --seed and --seeds (refuses if any of those fits is missing).
  checkpoint  one gate checkpoint dir (checkpoint_weights/step<NNNNN>/), or the unmodified base model with
              --base-model-link (a link of the G6 null chain): one warm-started fit per --warm-start-from state
              (one state per featurizer kind) on the first --checkpoint-train-tokens training tokens, then
              reconstruction + manifold metrics (unless --skip-manifold-metrics).
  checkpoint-metrics
              manifold metrics of the saved checkpoint fits <--checkpoint-label>__<kind> (both kinds), with the
              model at --checkpoint-dir / --base-model-link: for fits made with --skip-manifold-metrics (e.g. on
              a GPU), whose CPU-heavy metrics run later in a CPU container or on a laptop.
  featurizer-space-geometry
              section 4.5 inputs for the featurizer-space swap metrics: for each --fit-labels fit (its model at
              --checkpoint-dir, or the unmodified base model with --base-model-link), the concept-prompt
              activations (the 24 Step-0 templates) reconstructed from the units of each capture support stored in
              manifold_metrics/<label>.json -> featurizer_space_geometry/<label>.npz. Nothing is recomputed: the
              supports are read from the metrics file (never printed) and the reconstruction is the metrics code's.

Every fit of a stage starts from the same seeded batch order: an in-memory activation tensor is shared, and a
streaming source is created afresh for every fit (pre-registration 03 section 2.4; a shared stream would carry
its position from one fit into the next). The sweep and seeds stages reuse a fit whose fits/<label>.json already
exists (resume after an interrupted run) instead of refitting it.

Outputs under --output-dir (default results/featurizers_gpt2/): token_sets.npz, featurizer_states/*.pt
(gitignored), fits/*.json (training curve + held-out reconstruction), manifold_metrics/*.json,
sparsity_selection.json, featurizer_space_geometry/*.npz, run_provenance__<stage>[__<tag>].json,
timings__<stage>[__<tag>].json.

--smoke-test: a pipeline check in results/featurizers_gpt2_SMOKE_TEST/ on the UNMODIFIED base GPT-2 with tiny
dictionaries and token counts (< 2 min on a laptop). It runs every stage; the checkpoint stage uses a LoRA
adapter with B = 0 (i.e. the base model) written into the smoke directory. It prints only timings and paths,
never metric values.

The Modal launcher (modal_apps/run_featurizers_on_modal.py) drives the same stages through
build_argument_parser / apply_smoke_settings / finalize_arguments / run_featurizer_stages.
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

from src.analysis.featurizer_manifold_metrics import (  # noqa: E402
    analyze_featurizer_on_calendar_concept,
    encode_to_unit_codes,
    plateau_check,
    reconstruct_from_unit_codes,
    select_matched_sparsity,
)
from src.featurizers.activation_caching import (  # noqa: E402
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_TEXT_SOURCE_ORDER,
    GPT2_FEATURIZER_SITE,
    Gpt2ActivationStream,
    build_gpt2_token_sets,
    cache_calendar_concept_activations,
    cache_gpt2_residual_activations,
    load_gpt2_for_featurizers,
)
from src.featurizers.training import (  # noqa: E402
    FeaturizerSpec,
    evaluate_reconstruction,
    load_featurizer_from_state,
    matched_featurizer_pair,
    train_featurizer,
)
from src.featurizers.pretrained_sae_reference import (  # noqa: E402
    PRETRAINED_REFERENCE_RELEASE,
    PRETRAINED_REFERENCE_REPRESENTATION_SPACE,
    PRETRAINED_REFERENCE_SAE_ID,
    load_pretrained_sae_reference,
)
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402

KINDS = ("batchtopk_sae", "vanilla_bsf")
STAGES = ("sweep", "seeds", "manifold", "checkpoint", "checkpoint-metrics", "featurizer-space-geometry")
SMOKE_STAGES = ("sweep", "manifold", "checkpoint")
STAGES_NEEDING_TOKENS = ("sweep", "seeds", "checkpoint")  # the others read no text and cache no held-out set
CHECKPOINT_STAGES = ("checkpoint", "checkpoint-metrics")
GEOMETRY_STAGE = "featurizer-space-geometry"
GEOMETRY_DIR = "featurizer_space_geometry"  # read by src/analysis/sae_vs_bsf_preregistered_decision.py
GEOMETRY_CONCEPTS = ("months", "days_of_week")
GEOMETRY_METHODS = ("statistical", "geometric")
SMOKE_SETTINGS = dict(
    num_train_tokens=12_700, num_heldout_tokens=3_175, active_blocks=[2], num_blocks=32, num_sae_latents=96,
    batch_size=512, steps=None, num_permutations_c1=20, num_bootstrap_c2=20, num_permutations_c3=5,
    random_baseline_seeds=1, checkpoint_train_tokens=6_350, max_units=16, skip_pretrained_reference=True,
)


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    return name


def state_path(output_dir: Path, label: str) -> Path:
    return output_dir / "featurizer_states" / f"{label}.pt"


def fit_record_path(output_dir: Path, label: str) -> Path:
    return output_dir / "fits" / f"{label}.json"


def fit_label(kind: str, active_blocks: int, seed: int, prefix: str = "base") -> str:
    return f"{prefix}__{kind}__l{active_blocks}__seed{seed}"


# Decision 10 at freeze: every featurizer output is labelled by representation space.
REPRESENTATION_SPACE_BY_KIND = {"batchtopk_sae": "sae_batchtopk", "vanilla_bsf": "bsf_vanilla"}


def representation_space_of_label(label: str) -> str | None:
    if label == PRETRAINED_REFERENCE_REPRESENTATION_SPACE:
        return PRETRAINED_REFERENCE_REPRESENTATION_SPACE
    matches = [space for kind, space in REPRESENTATION_SPACE_BY_KIND.items() if f"__{kind}" in label or label.startswith(kind)]
    return matches[0] if len(matches) == 1 else None


def write_json(path: Path, payload) -> None:
    if isinstance(payload, dict) and "label" in payload and "representation_space" not in payload:
        space = representation_space_of_label(str(payload["label"]))
        if space is not None:
            payload = {"representation_space": space, **payload}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float))


def notify_output_written(args) -> None:
    """Call args.on_output_written (if set, e.g. a Modal Volume commit) after a saved output."""
    callback = getattr(args, "on_output_written", None)
    if callback is not None:
        callback()


def load_or_build_token_sets(args, tokenizer) -> dict:
    path = args.output_dir / "token_sets.npz"
    if path.exists():
        payload = np.load(path, allow_pickle=False)
        meta = json.loads(str(payload["metadata"]))
        return {"train": payload["train"], "heldout": payload["heldout"], **meta}
    started = time.time()
    token_sets = build_gpt2_token_sets(tokenizer, args.num_train_tokens, args.num_heldout_tokens, args.context_length,
                                       tuple(args.text_source_order))
    meta = {key: token_sets[key] for key in ("source_used", "source_errors", "context_length", "bos_position_excluded")}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, train=token_sets["train"], heldout=token_sets["heldout"], metadata=json.dumps(meta))
    notify_output_written(args)
    print(f"[featurizers-gpt2] token sets from {meta['source_used']} in {time.time() - started:.1f} s -> {path}", flush=True)
    return token_sets


def training_activation_sources(args, model, train_sequences: np.ndarray, seed: int):
    """A callable returning the activation source of ONE fit: the same in-memory [N, d] tensor every time (if it
    fits under --max-in-memory-gb), else a FRESH streaming source, so every fit starts from the same seeded order."""
    num_activations = train_sequences.shape[0] * (train_sequences.shape[1] - 1)
    if num_activations * model.cfg.d_model * 4 / 1e9 <= args.max_in_memory_gb:
        cached = cache_gpt2_residual_activations(model, train_sequences, args.site, output_device=args.device)
        return lambda: cached
    return lambda: Gpt2ActivationStream(model, train_sequences, seed=seed, site=args.site)


def steps_for(args, num_tokens: int) -> int:
    return args.steps if args.steps else max(1, num_tokens // args.batch_size)


def fit_one(args, activations, heldout, spec, seed, warm_start_state=None, num_tokens=None):
    steps = steps_for(args, num_tokens if num_tokens is not None else args.num_train_tokens)
    result = train_featurizer(
        activations, spec.kind, spec.num_units, spec.active_units, steps, args.lr, seed, warm_start_state,
        block_size=args.block_size, batch_size=args.batch_size, device=args.device, heldout_activations=heldout,
        log_every=max(1, steps // 50), eval_every=max(1, steps // 10),
    )
    reconstruction = evaluate_reconstruction(result.featurizer, result.normalizer, heldout)
    return result, reconstruction


def save_fit(args, label: str, result, reconstruction: dict, extra: dict) -> None:
    path = state_path(args.output_dir, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result.state(), path)
    write_json(fit_record_path(args.output_dir, label), {  # written last: its presence marks a complete fit
        "label": label, "spec": result.spec.to_dict(), "settings": result.settings, "steps_trained": result.steps_trained,
        "tokens_seen": result.tokens_seen, "runtime_seconds": result.runtime_seconds,
        "heldout_reconstruction": reconstruction, "plateau_check": plateau_check(result.training_curve),
        "training_curve": result.training_curve, **extra,
    })
    notify_output_written(args)


def completed_fit_reconstruction(args, label: str) -> dict | None:
    """The held-out reconstruction of an already saved fit (state + fits JSON), or None if it is not complete."""
    record = fit_record_path(args.output_dir, label)
    if record.exists() and state_path(args.output_dir, label).exists():
        return json.loads(record.read_text())["heldout_reconstruction"]
    return None


def fit_base_model(args, sources, heldout, spec, seed: int, label: str, token_sets: dict) -> tuple[dict, str]:
    """Fit (or reuse the completed fit of) one base-model featurizer; returns (held-out reconstruction, status)."""
    reconstruction = completed_fit_reconstruction(args, label)
    if reconstruction is not None:
        return reconstruction, "reused the saved fit"
    result, reconstruction = fit_one(args, sources(), heldout, spec, seed)
    save_fit(args, label, result, reconstruction, {"model": "base", "text_source": token_sets["source_used"]})
    return reconstruction, f"{result.steps_trained} steps"


def stage_sweep(args, model, token_sets, heldout) -> None:
    sources = training_activation_sources(args, model, token_sets["train"], args.seed)
    by_level = {}
    for level in args.active_blocks:
        specs = matched_featurizer_pair(model.cfg.d_model, args.num_blocks, level, args.block_size, args.num_sae_latents)
        by_level[level] = {}
        for kind in KINDS:
            started = time.time()
            reconstruction, status = fit_base_model(args, sources, heldout, specs[kind], args.seed,
                                                    fit_label(kind, level, args.seed), token_sets)
            by_level[level][kind] = reconstruction
            print(f"[featurizers-gpt2] sweep {kind} l={level}: {status} in {time.time() - started:.1f} s", flush=True)
    selection = select_matched_sparsity(by_level, args.max_fvu, args.max_dead_fraction)
    selection["seed"] = args.seed
    write_json(args.output_dir / "sparsity_selection.json", selection)
    notify_output_written(args)
    print(f"[featurizers-gpt2] sparsity selection written -> {args.output_dir / 'sparsity_selection.json'}", flush=True)


def read_selection(args) -> int:
    path = args.output_dir / "sparsity_selection.json"
    if not path.exists():
        sys.exit(f"{path} is missing: run --stage sweep first (sparsity is selected before any manifold metric).")
    return int(json.loads(path.read_text())["selected_active_blocks"])


def stage_seeds(args, model, token_sets, heldout) -> None:
    level = read_selection(args)
    specs = matched_featurizer_pair(model.cfg.d_model, args.num_blocks, level, args.block_size, args.num_sae_latents)
    for seed in args.seeds:
        sources = training_activation_sources(args, model, token_sets["train"], seed)
        for kind in KINDS:
            started = time.time()
            _, status = fit_base_model(args, sources, heldout, specs[kind], seed, fit_label(kind, level, seed), token_sets)
            print(f"[featurizers-gpt2] seed {seed} {kind} l={level}: {status} in {time.time() - started:.1f} s", flush=True)


def manifold_metrics_for(args, featurizer, normalizer, concept_activations: dict) -> dict:
    return {
        concept: analyze_featurizer_on_calendar_concept(
            featurizer, normalizer, values, max_units=args.max_units, num_permutations_c1=args.num_permutations_c1,
            num_bootstrap_c2=args.num_bootstrap_c2, num_permutations_c3=args.num_permutations_c3,
            num_random_baseline_seeds=args.random_baseline_seeds, seed=0,
        )
        for concept, values in concept_activations.items()
    }


def refuse_missing_states(args, labels: list[str], needed_stage: str) -> None:
    missing = [label for label in labels if not state_path(args.output_dir, label).exists()]
    if missing:
        sys.exit(f"featurizer state(s) missing in {args.output_dir / 'featurizer_states'}: {missing} "
                 f"(run {needed_stage} first).")


def stage_manifold(args, model) -> None:
    level = read_selection(args)
    labels = [fit_label(kind, level, seed) for seed in [args.seed, *args.seeds] for kind in KINDS]
    refuse_missing_states(args, labels, "--stage sweep and --stage seeds")
    concept_activations = cache_calendar_concept_activations(model, args.site)
    for label in labels:
        started = time.time()
        featurizer, normalizer, _ = load_featurizer_from_state(torch.load(state_path(args.output_dir, label), weights_only=False), args.device)
        write_json(args.output_dir / "manifold_metrics" / f"{label}.json",
                   {"label": label, "model": "base", **manifold_metrics_for(args, featurizer, normalizer, concept_activations)})
        notify_output_written(args)
        print(f"[featurizers-gpt2] manifold metrics {label}: {time.time() - started:.1f} s", flush=True)
    if not getattr(args, "skip_pretrained_reference", False):  # decision 9 at freeze: base model only
        started = time.time()
        featurizer, normalizer = load_pretrained_sae_reference(args.device)
        write_json(args.output_dir / "manifold_metrics" / f"{PRETRAINED_REFERENCE_REPRESENTATION_SPACE}.json",
                   {"label": PRETRAINED_REFERENCE_REPRESENTATION_SPACE, "model": "base",
                    "release": PRETRAINED_REFERENCE_RELEASE, "sae_id": PRETRAINED_REFERENCE_SAE_ID,
                    **manifold_metrics_for(args, featurizer, normalizer, concept_activations)})
        notify_output_written(args)
        print(f"[featurizers-gpt2] manifold metrics {PRETRAINED_REFERENCE_REPRESENTATION_SPACE}: "
              f"{time.time() - started:.1f} s", flush=True)


def validate_checkpoint_arguments(args, stage: str) -> None:
    if args.base_model_link and args.checkpoint_dir is not None:
        sys.exit("--base-model-link (the unmodified base model) and --checkpoint-dir exclude each other")
    if not args.base_model_link and args.checkpoint_dir is None:
        sys.exit(f"--stage {stage} needs --checkpoint-dir (or --base-model-link for a null-chain link)")
    if args.base_model_link and not args.checkpoint_label:
        sys.exit("--base-model-link needs --checkpoint-label")
    if stage == "checkpoint" and not args.warm_start_from:
        sys.exit("--stage checkpoint needs --warm-start-from (one featurizer state per kind)")


def checkpoint_label_prefix(args) -> str:
    """Checkpoint fits are saved as <prefix>__<kind>; the default prefix is <gate run>__step<NNNNN>."""
    if args.checkpoint_label:
        return args.checkpoint_label
    return f"{Path(args.checkpoint_dir).parent.parent.name}__{Path(args.checkpoint_dir).name}"


def checkpoint_model_description(args) -> str:
    return "base" if args.base_model_link else str(args.checkpoint_dir)


def stage_checkpoint(args, model, token_sets, heldout) -> None:
    validate_checkpoint_arguments(args, "checkpoint")
    warm_starts = [(Path(path), torch.load(path, weights_only=False)) for path in args.warm_start_from]
    kinds = [state["spec"]["kind"] for _, state in warm_starts]
    if len(set(kinds)) != len(kinds):
        sys.exit(f"--warm-start-from takes one state per featurizer kind, got kinds {kinds}")
    per_sequence = token_sets["train"].shape[1] - 1
    train_sequences = token_sets["train"][: -(-args.checkpoint_train_tokens // per_sequence)]  # the FIRST tokens, always
    sources = training_activation_sources(args, model, train_sequences, args.seed)
    prefix = checkpoint_label_prefix(args)
    concept_activations = None if args.skip_manifold_metrics else cache_calendar_concept_activations(model, args.site)
    for path, warm_start in warm_starts:
        spec = FeaturizerSpec(**warm_start["spec"])
        started = time.time()
        result, reconstruction = fit_one(args, sources(), heldout, spec, args.seed, warm_start, args.checkpoint_train_tokens)
        label = f"{prefix}__{spec.kind}"
        save_fit(args, label, result, reconstruction, {"model": checkpoint_model_description(args), "warm_start_from": str(path)})
        if concept_activations is not None:
            write_json(args.output_dir / "manifold_metrics" / f"{label}.json",
                       {"label": label, "model": checkpoint_model_description(args),
                        **manifold_metrics_for(args, result.featurizer, result.normalizer, concept_activations)})
            notify_output_written(args)
        print(f"[featurizers-gpt2] checkpoint fit{'' if concept_activations is None else ' + metrics'} {label}: "
              f"{time.time() - started:.1f} s", flush=True)


def stage_checkpoint_metrics(args, model) -> None:
    validate_checkpoint_arguments(args, "checkpoint-metrics")
    labels = [f"{checkpoint_label_prefix(args)}__{kind}" for kind in KINDS]
    refuse_missing_states(args, labels, "--stage checkpoint")
    concept_activations = cache_calendar_concept_activations(model, args.site)
    for label in labels:
        started = time.time()
        featurizer, normalizer, _ = load_featurizer_from_state(torch.load(state_path(args.output_dir, label), weights_only=False), args.device)
        write_json(args.output_dir / "manifold_metrics" / f"{label}.json",
                   {"label": label, "model": checkpoint_model_description(args),
                    **manifold_metrics_for(args, featurizer, normalizer, concept_activations)})
        notify_output_written(args)
        print(f"[featurizers-gpt2] checkpoint metrics {label}: {time.time() - started:.1f} s", flush=True)


def capture_support_units(capture: dict) -> list[int]:
    """UnitSupport.support_at_threshold of a stored capture: the units up to the threshold crossing, or every selected
    unit if it was never crossed (the support whose restricted reconstruction the metrics tested)."""
    selected = [int(unit) for unit in capture["selected_units"]]
    count = capture.get("units_to_threshold")
    return selected[: int(count)] if count is not None else selected


def featurizer_space_geometry_arrays(featurizer, normalizer, concept_activations: dict, metrics_record: dict) -> dict:
    """{<concept>__<method>: [P, T, d] float32} restricted reconstructions (the same encode + reconstruct as
    analyze_featurizer_on_calendar_concept), plus support_units__<concept>__<method> and, for an empty support (the
    metrics skipped that restricted test), empty_support__<concept>__<method> = True."""
    arrays = {}
    for concept in GEOMETRY_CONCEPTS:
        values = np.asarray(concept_activations[concept])
        num_values, num_templates, dimension = values.shape
        codes = encode_to_unit_codes(featurizer, normalizer, values.reshape(num_values * num_templates, dimension))
        for method in GEOMETRY_METHODS:
            units = capture_support_units(metrics_record[concept]["capture"][method])
            if any(unit < 0 or unit >= featurizer.num_units for unit in units):
                raise ValueError(f"{concept} {method} support has units outside the featurizer's {featurizer.num_units}")
            reconstruction = reconstruct_from_unit_codes(featurizer, normalizer, codes, units)  # [] -> bias only
            arrays[f"{concept}__{method}"] = reconstruction.reshape(num_values, num_templates, dimension).astype(np.float32)
            arrays[f"support_units__{concept}__{method}"] = np.asarray(units, dtype=np.int64)
            if not units:
                arrays[f"empty_support__{concept}__{method}"] = np.asarray(True)
    return arrays


def validate_geometry_arguments(args) -> None:
    if not args.fit_labels:
        sys.exit(f"--stage {GEOMETRY_STAGE} needs --fit-labels")
    if args.base_model_link == (args.checkpoint_dir is not None):
        sys.exit(f"--stage {GEOMETRY_STAGE} needs exactly one of --checkpoint-dir and --base-model-link")


def stage_featurizer_space_geometry(args, model) -> None:
    validate_geometry_arguments(args)
    labels = list(args.fit_labels)
    refuse_missing_states(args, labels, "the fits")
    missing_metrics = [label for label in labels if not (args.output_dir / "manifold_metrics" / f"{label}.json").exists()]
    if missing_metrics:
        sys.exit(f"manifold_metrics missing for {missing_metrics}: the supports come from the metrics jobs (run them first)")
    concept_activations = cache_calendar_concept_activations(model, args.site)
    for label in labels:
        started = time.time()
        featurizer, normalizer, _ = load_featurizer_from_state(torch.load(state_path(args.output_dir, label), weights_only=False), args.device)
        metrics_record = json.loads((args.output_dir / "manifold_metrics" / f"{label}.json").read_text())
        arrays = featurizer_space_geometry_arrays(featurizer, normalizer, concept_activations, metrics_record)
        path = args.output_dir / GEOMETRY_DIR / f"{label}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")  # a file handle: np.savez would append .npz to a path
        with open(partial, "wb") as handle:
            np.savez(handle, label=np.asarray(label), model=np.asarray(checkpoint_model_description(args)),
                     representation_space=np.asarray(representation_space_of_label(label) or "unknown"), **arrays)
        partial.replace(path)
        notify_output_written(args)
        print(f"[featurizers-gpt2] featurizer-space geometry {label}: {time.time() - started:.1f} s -> {path}", flush=True)


def write_smoke_checkpoint(directory: Path) -> Path:
    """A LoRA adapter with B = 0 on base GPT-2 (functionally the UNMODIFIED base model), saved like the gate does."""
    from peft import get_peft_model

    from src.models.load_gpt2_into_transformer_lens import build_gpt2_lora_config, load_base_gpt2_hf_model

    checkpoint = directory / "smoke_run" / "checkpoint_weights" / "step00100"
    if not (checkpoint / "adapter_config.json").exists():
        peft_model = get_peft_model(load_base_gpt2_hf_model(), build_gpt2_lora_config(rank=4))
        peft_model.save_pretrained(checkpoint)
    return checkpoint


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=STAGES, default="sweep")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="gate checkpoint_weights/step<NNNNN>/ (checkpoint stages)")
    parser.add_argument("--base-model-link", action="store_true",
                        help="checkpoint stages on the UNMODIFIED base model (a G6 null-chain link; needs --checkpoint-label)")
    parser.add_argument("--checkpoint-label", type=str, default=None,
                        help="checkpoint stages: fits are <label>__<kind> (default <gate run>__step<NNNNN>)")
    parser.add_argument("--warm-start-from", type=Path, nargs="+", default=None,
                        help="featurizer state .pt, one per kind (stage checkpoint)")
    parser.add_argument("--fit-labels", nargs="+", default=None,
                        help=f"stage {GEOMETRY_STAGE}: the fits whose restricted reconstructions to write (one model)")
    parser.add_argument("--skip-manifold-metrics", action="store_true",
                        help="stage checkpoint: fit only (metrics later with --stage checkpoint-metrics)")
    parser.add_argument("--run-record-tag", type=str, default=None,
                        help="suffix of the run_provenance__ / timings__ files (parallel or repeated runs of a stage)")
    parser.add_argument("--site", default=GPT2_FEATURIZER_SITE)
    parser.add_argument("--num-train-tokens", type=int, default=30_000_000)
    parser.add_argument("--checkpoint-train-tokens", type=int, default=5_000_000)
    parser.add_argument("--num-heldout-tokens", type=int, default=1_000_000)
    parser.add_argument("--context-length", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--text-source-order", nargs="+", default=list(DEFAULT_TEXT_SOURCE_ORDER))
    parser.add_argument("--active-blocks", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--num-blocks", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--num-sae-latents", type=int, default=6144)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=None, help="default: tokens // batch size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="*", default=[1, 2], help="extra featurizer seeds (stages seeds, manifold)")
    parser.add_argument("--max-fvu", type=float, default=0.20)
    parser.add_argument("--max-dead-fraction", type=float, default=0.10)
    parser.add_argument("--max-units", type=int, default=64)
    parser.add_argument("--skip-pretrained-reference", action="store_true",
                        help="stage manifold: skip the gpt2-small-res-jb reference (decision 9); smoke tests skip it")
    parser.add_argument("--num-permutations-c1", type=int, default=10_000)
    parser.add_argument("--num-bootstrap-c2", type=int, default=2_000)
    parser.add_argument("--num-permutations-c3", type=int, default=1_000)
    parser.add_argument("--random-baseline-seeds", type=int, default=5)
    parser.add_argument("--max-in-memory-gb", type=float, default=8.0)
    parser.add_argument("--device", default="auto")
    return parser


def apply_smoke_settings(args) -> None:
    for key, value in SMOKE_SETTINGS.items():
        setattr(args, key, value)


def finalize_arguments(args) -> None:
    """Resolve the device and the output directory (created)."""
    args.device = resolve_device(args.device)
    default_dir = REPO_ROOT / "results" / ("featurizers_gpt2_SMOKE_TEST" if args.smoke_test else "featurizers_gpt2")
    args.output_dir = Path(args.output_dir) if args.output_dir else default_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)


def record_suffix(args, stages) -> str:
    tag = f"__{args.run_record_tag}" if args.run_record_tag else ""
    return f"{'+'.join(stages)}{tag}{'__smoke' if args.smoke_test else ''}"


def run_featurizer_stages(args, provenance: dict, stages) -> dict:
    """Run `stages` in order with finalized `args`. The provenance is recorded here, not collected (a Modal
    container has no git checkout, so the launcher passes the local one in). Returns timings and the text source."""
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; choose from {STAGES}")
    started = time.time()
    suffix = record_suffix(args, stages)
    write_json(args.output_dir / f"run_provenance__{suffix}.json",
               {"provenance": provenance,
                "arguments": {k: str(v) for k, v in vars(args).items() if k != "on_output_written"}})
    token_sets, timings = None, {}
    for stage in stages:
        stage_started = time.time()
        if stage in STAGES_NEEDING_TOKENS and token_sets is None:
            from transformers import GPT2TokenizerFast

            token_sets = load_or_build_token_sets(args, GPT2TokenizerFast.from_pretrained("gpt2"))
        if stage == "checkpoint" and args.smoke_test and args.checkpoint_dir is None and not args.base_model_link:
            args.checkpoint_dir = write_smoke_checkpoint(args.output_dir)
            args.warm_start_from = [state_path(args.output_dir, fit_label(kind, args.active_blocks[0], args.seed)) for kind in KINDS]
        if stage in CHECKPOINT_STAGES:
            validate_checkpoint_arguments(args, stage)
        if stage == GEOMETRY_STAGE:
            validate_geometry_arguments(args)
        model_directory = args.checkpoint_dir if stage in (*CHECKPOINT_STAGES, GEOMETRY_STAGE) and not args.base_model_link else None
        model = load_gpt2_for_featurizers(model_directory, device=args.device)
        heldout = cache_gpt2_residual_activations(model, token_sets["heldout"], args.site) if stage in STAGES_NEEDING_TOKENS else None
        {"sweep": lambda: stage_sweep(args, model, token_sets, heldout),
         "seeds": lambda: stage_seeds(args, model, token_sets, heldout),
         "manifold": lambda: stage_manifold(args, model),
         "checkpoint": lambda: stage_checkpoint(args, model, token_sets, heldout),
         "checkpoint-metrics": lambda: stage_checkpoint_metrics(args, model),
         GEOMETRY_STAGE: lambda: stage_featurizer_space_geometry(args, model)}[stage]()
        timings[stage] = time.time() - stage_started
        del model, heldout
    timings["total"] = time.time() - started
    text_source = token_sets["source_used"] if token_sets is not None else None
    write_json(args.output_dir / f"timings__{suffix}.json",
               {"timings_seconds": timings, "device": args.device, "text_source": text_source})
    notify_output_written(args)
    print(f"[featurizers-gpt2] done in {timings['total']:.1f} s ({args.device}); timings: "
          + ", ".join(f"{k}={v:.1f}s" for k, v in timings.items()), flush=True)
    return {"timings_seconds": timings, "text_source": text_source}


def main() -> None:
    args = build_argument_parser().parse_args()
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    if args.smoke_test:
        apply_smoke_settings(args)
        args.seeds = []
    finalize_arguments(args)
    run_featurizer_stages(args, provenance, SMOKE_STAGES if args.smoke_test else (args.stage,))


if __name__ == "__main__":
    main()
