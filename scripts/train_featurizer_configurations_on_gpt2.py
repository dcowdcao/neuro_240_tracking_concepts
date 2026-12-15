"""Pre-registration 08 (featurizer training improvements; docs/preregistration/08_featurizer_training_improvements.md):
fit, measure and swap-test the featurizer configurations of src/featurizers/prereg08_plan.py on GPT-2 L7.

The recipe is pre-registration 03's (the defaults of scripts/train_featurizers_on_gpt2.py: Adam lr 3e-4, batch 4,096,
warm-up 5%, cosine to 0.1, AuxK 1/32, normaliser, featurizer seed 0, 24 Step-0 templates, the single loading path);
only the factors of pre-registration 08 change: kind (BatchTopK / Matryoshka SAE, Vanilla BSF), block size, active
dimensions, training data (owt / cal5) and training tokens (30M / 100M). Pre-registration 03 G1 fits that match a
configuration exactly are read from --prereg03-dir and never refitted.

Stages:
  tokens     (stage 2) the 100M-token OpenWebText file token_sets__owt_100m.npz: the same held-out set and the same
             stream continued; refuses unless its held-out set and first 236,221 training sequences equal
             pre-registration 03's token file
  fit        --config-ids: new base-model fits -> featurizer_states/<label>.pt, fits/<label>.json
  metrics    --config-ids: base-model manifold metrics with the greedy limit at 256 units, plus the detector
             selectivity readout -> manifold_metrics/<label>.json
  link-fits  --config-ids, --checkpoint-dir, --gate-run, --step: one warm-started link per configuration from its base
             fit to that gate checkpoint, first 5M tokens of the configuration's own training set, activations cached
             once per data variant in device memory, held-out FVU at the end -> featurizer_states/, fits/
  swap       --config-ids, --checkpoint-dir, --gate-run, --step: months capture of each link (256 units), its restricted
             (statistical / geometric S90) and full reconstructions, and S_feat, per-month fractions, order flip and
             R in the configuration's fixed base plane (pre-registration 03 section 4.5) -> swap_metrics/<label>.json
Prints timings and paths only, never a metric value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import scripts.train_featurizers_on_gpt2 as prereg03_script  # noqa: E402
from src.analysis.featurizer_manifold_metrics import (  # noqa: E402
    calendar_capture_supports,
    encode_to_unit_codes,
    reconstruct_from_unit_codes,
    unit_value_selectivity,
)
from src.data.calendar_enrichment_sentences import enrich_training_sequences  # noqa: E402
from src.featurizers import prereg08_plan as plan  # noqa: E402
from src.featurizers.activation_caching import (  # noqa: E402
    build_gpt2_token_sets,
    cache_calendar_concept_activations,
    cache_gpt2_residual_activations,
    load_gpt2_for_featurizers,
)
from src.featurizers.training import evaluate_reconstruction, load_featurizer_from_state, train_featurizer  # noqa: E402

STAGES = ("tokens", "fit", "metrics", "link-fits", "swap")
REPRESENTATION_SPACE = {"batchtopk_sae": "sae_batchtopk", "matryoshka_batchtopk_sae": "sae_matryoshka_batchtopk",
                        "vanilla_bsf": "bsf_vanilla"}
SWAP_DIR = "swap_metrics"
GEOMETRY_DIR = "featurizer_space_geometry"  # pre-registration 11: each link's restricted months reconstructions
SMOKE_SETTINGS = dict(num_train_tokens=12_700, num_heldout_tokens=3_175, batch_size=512, checkpoint_train_tokens=6_350,
                      num_permutations_c1=20, num_bootstrap_c2=20, num_permutations_c3=5, random_baseline_seeds=1,
                      max_units=16, stage2_train_tokens=25_400)


def build_argument_parser() -> argparse.ArgumentParser:
    """The pre-registration 03 parser (its recipe defaults) plus the pre-registration 08 arguments."""
    parser = prereg03_script.build_argument_parser()
    parser.description = __doc__
    for action in parser._actions:
        if action.dest == "stage":
            action.choices, action.default = STAGES, "fit"
        if action.dest == "max_units":
            action.default = plan.MAX_UNITS
    parser.add_argument("--config-ids", nargs="+", default=None)
    parser.add_argument("--prereg03-dir", type=Path, default=REPO_ROOT / "results" / "featurizers_gpt2",
                        help="pre-registration 03 outputs: token_sets.npz and the reused G1 fits")
    parser.add_argument("--gate-run", type=str, default=None)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--stage2-train-tokens", type=int, default=plan.STAGE2_TRAIN_TOKENS)
    parser.add_argument("--base-metrics-dir", type=Path, default=None,
                        help="swap: where manifold_metrics/<config label>.json of the base fits live (default: the output "
                             "dir; pre-registration 11 reads pre-registration 08's)")
    parser.add_argument("--save-featurizer-space-geometry", action="store_true",
                        help="swap: also write featurizer_space_geometry/<link label>.npz, the link's restricted months "
                             "reconstructions [12, 24, 768] and supports (pre-registration 11: explorer, local circle tests)")
    parser.add_argument("--record-prefix", default="prereg08",
                        help="prefix of the run_provenance__ / timings__ files (pre-registration 11 jobs: prereg11)")
    return parser


def finalize_arguments(args) -> None:
    if args.smoke_test:
        for key, value in SMOKE_SETTINGS.items():
            setattr(args, key, value)
    if args.output_dir is None:
        args.output_dir = REPO_ROOT / "results" / (plan.SMOKE_OUTPUT_DIR if args.smoke_test else plan.OUTPUT_DIR)
    prereg03_script.finalize_arguments(args)


def configs_of(args) -> list:
    if not args.config_ids:
        sys.exit(f"--stage {args.stage} needs --config-ids")
    known = plan.config_by_id(args.smoke_test)
    unknown = [cid for cid in args.config_ids if cid not in known]
    if unknown:
        sys.exit(f"unknown configuration(s) {unknown}")
    return [known[cid] for cid in args.config_ids]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float))


def config_state_path(args, config) -> Path:
    """Reused pre-registration 03 G1 fits are read in place; every other fit lives in the output dir."""
    if config.reuse_label is not None and not args.smoke_test:
        return prereg03_script.state_path(Path(args.prereg03_dir), config.reuse_label)
    return prereg03_script.state_path(args.output_dir, config.label)


def config_fit_record_path(args, config) -> Path:
    if config.reuse_label is not None and not args.smoke_test:
        return prereg03_script.fit_record_path(Path(args.prereg03_dir), config.reuse_label)
    return prereg03_script.fit_record_path(args.output_dir, config.label)


# ----------------------------------------------------------------------------------------- training data

def _token_file(args, train_tokens: int) -> Path:
    if train_tokens == plan.BASE_TRAIN_TOKENS or args.smoke_test and train_tokens == args.num_train_tokens:
        return Path(args.prereg03_dir if not args.smoke_test else args.output_dir) / "token_sets.npz"
    return args.output_dir / plan.STAGE2_TOKEN_FILE


def _load_token_file(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"{path} is missing (pre-registration 03 token file, or --stage tokens for 100M)")
    payload = np.load(path, allow_pickle=False)
    return {"train": payload["train"], "heldout": payload["heldout"], **json.loads(str(payload["metadata"]))}


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def training_data(args, config, tokenizer, cache: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """(train sequences, held-out sequences, data record) of a configuration: its token file, enriched for cal5."""
    tokens = config.train_tokens if not args.smoke_test else (args.stage2_train_tokens if config.train_tokens != plan.BASE_TRAIN_TOKENS
                                                              else args.num_train_tokens)
    key = (tokens, config.data)
    if key not in cache:
        if args.smoke_test and not _token_file(args, tokens).exists():
            prereg03_script.load_or_build_token_sets(args, tokenizer)  # smoke: a tiny OpenWebText file in the output dir
        token_sets = _load_token_file(_token_file(args, tokens))
        train, record = token_sets["train"], {"token_file": str(_token_file(args, tokens)), "text_source": token_sets["source_used"]}
        if config.data == "cal5":
            train, enrichment = enrich_training_sequences(train, tokenizer)
            record["calendar_enrichment"] = enrichment
        record["train_sha256"], record["num_train_sequences"] = _array_sha256(train), int(train.shape[0])
        cache[key] = (train, token_sets["heldout"], record)
    return cache[key]


def stage_tokens(args, tokenizer) -> None:
    """The 100M-token file: the same OpenWebText stream continued (checked against pre-registration 03's file)."""
    path = args.output_dir / plan.STAGE2_TOKEN_FILE
    if path.exists():
        print(f"[prereg08] {path} exists: kept", flush=True)
        return
    started = time.time()
    reference = _load_token_file(Path(args.prereg03_dir if not args.smoke_test else args.output_dir) / "token_sets.npz")
    token_sets = build_gpt2_token_sets(tokenizer, args.stage2_train_tokens, args.num_heldout_tokens, args.context_length,
                                       tuple(args.text_source_order))
    problems = []
    if not np.array_equal(token_sets["heldout"], reference["heldout"]):
        problems.append("held-out set differs")
    if not np.array_equal(token_sets["train"][: reference["train"].shape[0]], reference["train"]):
        problems.append("its first training sequences differ from the 30M file")
    if token_sets["source_used"] != reference["source_used"]:
        problems.append(f"text source {token_sets['source_used']} != {reference['source_used']}")
    if problems:
        sys.exit("Refusing to write the 100M token file: " + "; ".join(problems))
    meta = {key: token_sets[key] for key in ("source_used", "source_errors", "context_length", "bos_position_excluded")}
    meta["extends"] = "pre-registration 03 token_sets.npz (identical held-out set and first training sequences)"
    with open(path.with_name(path.name + ".partial"), "wb") as handle:
        np.savez(handle, train=token_sets["train"], heldout=token_sets["heldout"], metadata=json.dumps(meta))
    path.with_name(path.name + ".partial").replace(path)
    prereg03_script.notify_output_written(args)
    print(f"[prereg08] 100M-token file in {time.time() - started:.1f} s -> {path}", flush=True)


# ----------------------------------------------------------------------------------------- fits

def _train(args, sources, config, heldout, steps: int, warm_start=None, link: bool = False):
    result = train_featurizer(sources(), config.kind, config.num_units, config.active_units, steps, args.lr, plan.FEATURIZER_SEED,
                              warm_start, block_size=config.unit_size, batch_size=args.batch_size, device=args.device,
                              heldout_activations=heldout, log_every=max(1, steps // 50),
                              eval_every=None if link else max(1, steps // 10), matryoshka_widths=config.matryoshka_widths)
    return result, evaluate_reconstruction(result.featurizer, result.normalizer, heldout)


def _fit_extra(config, data_record: dict, **more) -> dict:
    return {"preregistration": "08", "configuration": config.to_dict(), "representation_space": REPRESENTATION_SPACE[config.kind],
            "model": "base", "data": data_record, **more}


def stage_fit(args, model, tokenizer) -> None:
    configs = configs_of(args)
    reused = [c.config_id for c in configs if c.reuse_label is not None and not args.smoke_test]
    if reused:
        sys.exit(f"{reused} are pre-registration 03 G1 fits: reused, never refitted")
    cache, heldout_cache = {}, {}
    for config in configs:
        if prereg03_script.completed_fit_reconstruction(args, config.label) is not None:
            print(f"[prereg08] fit {config.label}: reused the saved fit", flush=True)
            continue
        started = time.time()
        train, heldout_sequences, record = training_data(args, config, tokenizer, cache)
        if id(heldout_sequences) not in heldout_cache:
            heldout_cache[id(heldout_sequences)] = cache_gpt2_residual_activations(model, heldout_sequences, args.site)
        heldout = heldout_cache[id(heldout_sequences)]
        sources = prereg03_script.training_activation_sources(args, model, train, plan.FEATURIZER_SEED)
        steps = int(train.shape[0] * (train.shape[1] - 1)) // args.batch_size if args.smoke_test else config.train_tokens // args.batch_size
        result, reconstruction = _train(args, sources, config, heldout, steps)
        prereg03_script.save_fit(args, config.label, result, reconstruction, _fit_extra(config, record))
        print(f"[prereg08] fit {config.label}: {steps} steps in {time.time() - started:.1f} s", flush=True)


def _preallocated_cache(model, sequences: np.ndarray, site: str, device: str, batch_size: int = 64) -> torch.Tensor:
    """cache_gpt2_residual_activations into one preallocated device tensor (no 2x peak from torch.cat)."""
    per_sequence = sequences.shape[1] - 1
    out = torch.empty((sequences.shape[0] * per_sequence, model.cfg.d_model), dtype=torch.float32, device=device)
    for start in range(0, len(sequences), batch_size):
        chunk = cache_gpt2_residual_activations(model, sequences[start : start + batch_size], site, batch_size, output_device=device)
        out[start * per_sequence : start * per_sequence + chunk.shape[0]] = chunk
    return out


def _require_checkpoint(args) -> None:
    if not args.gate_run or args.step is None or (args.checkpoint_dir is None) == (not args.base_model_link):
        sys.exit(f"--stage {args.stage} needs --gate-run, --step and exactly one of --checkpoint-dir / --base-model-link")


def stage_link_fits(args, model, tokenizer) -> None:
    _require_checkpoint(args)
    configs = configs_of(args)
    cache = {}
    heldout = None
    for data in plan.DATA_VARIANTS:
        group = [c for c in configs if c.data == data
                 and prereg03_script.completed_fit_reconstruction(args, plan.link_label(c, args.gate_run, args.step)) is None]
        if not group:
            continue
        train, heldout_sequences, record = training_data(args, group[0], tokenizer, cache)
        if heldout is None:
            heldout = cache_gpt2_residual_activations(model, heldout_sequences, args.site)
        per_sequence = train.shape[1] - 1
        first = train[: -(-args.checkpoint_train_tokens // per_sequence)]  # the FIRST tokens of the configuration's own set
        cached = _preallocated_cache(model, first, args.site, args.device)
        steps = args.checkpoint_train_tokens // args.batch_size
        for config in group:
            started = time.time()
            label = plan.link_label(config, args.gate_run, args.step)
            warm_start = torch.load(config_state_path(args, config), weights_only=False)
            result, reconstruction = _train(args, lambda: cached, config, heldout, steps, warm_start, link=True)
            prereg03_script.save_fit(args, label, result, reconstruction, _fit_extra(
                config, record, model=str(args.checkpoint_dir or "base"), gate_run=args.gate_run, step=args.step,
                warm_start_from=str(config_state_path(args, config)), link="one warm-start link, first 5M tokens, in memory"))
            print(f"[prereg08] link {label}: {steps} steps in {time.time() - started:.1f} s", flush=True)
        del cached


# ----------------------------------------------------------------------------------------- metrics and swap readout

def stage_metrics(args, model) -> None:
    configs = configs_of(args)
    missing = [c.label for c in configs if not config_state_path(args, c).exists()]
    if missing:
        sys.exit(f"base fit state(s) missing for {missing}: run --stage fit first")
    concepts = cache_calendar_concept_activations(model, args.site)
    for config in configs:
        started = time.time()
        if (args.output_dir / "manifold_metrics" / f"{config.label}.json").exists():
            # resume (2026-11-30, after P08_metrics__bsf3 hit its timeout with 4 of 5 configurations written): metrics
            # are a deterministic function of the fit state, so a configuration already written is kept, not recomputed
            print(f"[prereg08] metrics {config.label}: already on the volume, kept (resume)", flush=True)
            continue
        featurizer, normalizer, _ = load_featurizer_from_state(torch.load(config_state_path(args, config), weights_only=False), args.device)
        payload = prereg03_script.manifold_metrics_for(args, featurizer, normalizer, concepts)
        selectivity = {}
        for concept, values in concepts.items():  # the supports just computed (stored in payload), not recomputed
            codes = encode_to_unit_codes(featurizer, normalizer, values.reshape(-1, values.shape[-1]))
            for method in ("statistical", "geometric"):
                capture = payload[concept]["capture"][method]
                selectivity[f"{concept}|{method}"] = {
                    "first_P_units": unit_value_selectivity(codes, values.shape[0], [int(u) for u in capture["selected_units"][: values.shape[0]]]),
                    "S90_units": unit_value_selectivity(codes, values.shape[0], prereg03_script.capture_support_units(capture))}
        write_json(args.output_dir / "manifold_metrics" / f"{config.label}.json", {
            "label": config.label, "representation_space": REPRESENTATION_SPACE[config.kind], "model": "base",
            "configuration": config.to_dict(), "max_units": args.max_units, "state": str(config_state_path(args, config)),
            "fit_record": str(config_fit_record_path(args, config)), **payload, "detector_selectivity": selectivity})
        prereg03_script.notify_output_written(args)
        print(f"[prereg08] metrics {config.label}: {time.time() - started:.1f} s", flush=True)


def swap_readout(base_featurizer, base_normalizer, base_months: np.ndarray, base_metrics: dict, link_featurizer, link_normalizer,
                 link_months: np.ndarray, max_units: int, pair=plan.SWAP_PAIR, reconstructions_out: dict | None = None) -> dict:
    """Section 4.5 of pre-registration 03 for one link: the base plane from the BASE fit's restricted reconstruction
    (its stored S90), the link's own months capture (S90 at the checkpoint), and S, per-month fractions, flip, R.
    reconstructions_out (a dict, optional): receives months__<method> [P, T, d] float32 link reconstructions and
    support_units__months__<method> for the statistical and geometric supports."""
    from src.analysis.sae_vs_bsf_preregistered_decision import (
        build_featurizer_space_base_plane,
        featurizer_space_swap_metrics,
    )

    num_values, num_templates, dimension = base_months.shape
    base_codes = encode_to_unit_codes(base_featurizer, base_normalizer, base_months.reshape(-1, dimension))
    link_codes, geometric, statistical = calendar_capture_supports(link_featurizer, link_normalizer, link_months, max_units)
    out = {}
    for method, link_support in (("statistical", statistical), ("geometric", geometric), ("full_reconstruction", None)):
        base_units = None if link_support is None else prereg03_script.capture_support_units(base_metrics["months"]["capture"][method])
        link_units = None if link_support is None else link_support.support_at_threshold
        if link_support is not None and (not base_units or not link_units):
            out[method] = {"status": "empty support"}
            continue
        base_reconstruction = reconstruct_from_unit_codes(base_featurizer, base_normalizer, base_codes, base_units).reshape(num_values, num_templates, dimension)
        link_reconstruction = reconstruct_from_unit_codes(link_featurizer, link_normalizer, link_codes, link_units).reshape(num_values, num_templates, dimension)
        if reconstructions_out is not None and link_units is not None:
            reconstructions_out[f"months__{method}"] = np.asarray(link_reconstruction, dtype=np.float32)
            reconstructions_out[f"support_units__months__{method}"] = np.asarray([int(u) for u in link_units], dtype=np.int64)
        try:
            plane = build_featurizer_space_base_plane(base_reconstruction)
        except (np.linalg.LinAlgError, ValueError) as error:
            out[method] = {"status": f"base plane not computable: {type(error).__name__}"}
            continue
        swap = featurizer_space_swap_metrics(plane, link_reconstruction, pair)
        out[method] = {**swap, "base_plane_alpha": plane.alpha,
                       "link_support_units": None if link_units is None else [int(u) for u in link_units],
                       "link_capture_plateau": None if link_support is None else (max(link_support.variance_curve) if link_support.variance_curve else None),
                       "link_units_to_threshold": None if link_support is None else link_support.units_to_threshold}
    return out


def stage_swap(args, model) -> None:
    _require_checkpoint(args)
    configs = configs_of(args)
    labels = {c.config_id: plan.link_label(c, args.gate_run, args.step) for c in configs}
    missing = [labels[c.config_id] for c in configs if not prereg03_script.state_path(args.output_dir, labels[c.config_id]).exists()]
    base_metrics_dir = Path(args.base_metrics_dir) if args.base_metrics_dir else args.output_dir
    missing += [c.label for c in configs if not (base_metrics_dir / "manifold_metrics" / f"{c.label}.json").exists()]
    if missing:
        sys.exit(f"missing link fits / base metrics: {missing} (run --stage link-fits and --stage metrics first)")
    base_model = load_gpt2_for_featurizers(None, device=args.device)
    base_months = cache_calendar_concept_activations(base_model, args.site)["months"]
    del base_model
    link_months = cache_calendar_concept_activations(model, args.site)["months"]
    for config in configs:
        started = time.time()
        base_featurizer, base_normalizer, _ = load_featurizer_from_state(torch.load(config_state_path(args, config), weights_only=False), args.device)
        link_featurizer, link_normalizer, _ = load_featurizer_from_state(
            torch.load(prereg03_script.state_path(args.output_dir, labels[config.config_id]), weights_only=False), args.device)
        base_metrics = json.loads((base_metrics_dir / "manifold_metrics" / f"{config.label}.json").read_text())
        arrays = {} if args.save_featurizer_space_geometry else None
        readout = swap_readout(base_featurizer, base_normalizer, base_months, base_metrics, link_featurizer, link_normalizer,
                               link_months, args.max_units, reconstructions_out=arrays)
        if arrays is not None:
            path = args.output_dir / GEOMETRY_DIR / f"{labels[config.config_id]}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".partial")  # a file handle: np.savez would append .npz to a path
            with open(partial, "wb") as handle:
                np.savez(handle, label=np.asarray(labels[config.config_id]), representation_space=np.asarray(REPRESENTATION_SPACE[config.kind]),
                         gate_run=np.asarray(args.gate_run), step=np.asarray(args.step), **arrays)
            partial.replace(path)
        write_json(args.output_dir / SWAP_DIR / f"{labels[config.config_id]}.json", {
            "label": labels[config.config_id], "representation_space": REPRESENTATION_SPACE[config.kind],
            "configuration": config.to_dict(), "gate_run": args.gate_run, "step": args.step, "arm": plan.SWAP_ARM,
            "swapped_pair": list(plan.SWAP_PAIR), "model": str(args.checkpoint_dir or "base"), "months": readout})
        prereg03_script.notify_output_written(args)
        print(f"[prereg08] swap readout {labels[config.config_id]}: {time.time() - started:.1f} s", flush=True)


# ----------------------------------------------------------------------------------------- entry points

def run_prereg08_stage(args, provenance: dict, stage: str) -> dict:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; choose from {STAGES}")
    started = time.time()
    tag = f"{stage}{'__' + args.run_record_tag if args.run_record_tag else ''}{'__smoke' if args.smoke_test else ''}"
    write_json(args.output_dir / f"run_provenance__{args.record_prefix}__{tag}.json",
               {"provenance": provenance, "arguments": {k: str(v) for k, v in vars(args).items() if k != "on_output_written"}})
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    if stage == "tokens":
        stage_tokens(args, tokenizer)
    else:
        model_directory = args.checkpoint_dir if stage in ("link-fits", "swap") else None
        model = load_gpt2_for_featurizers(model_directory, device=args.device)
        {"fit": lambda: stage_fit(args, model, tokenizer), "metrics": lambda: stage_metrics(args, model),
         "link-fits": lambda: stage_link_fits(args, model, tokenizer), "swap": lambda: stage_swap(args, model)}[stage]()
    seconds = time.time() - started
    write_json(args.output_dir / f"timings__{args.record_prefix}__{tag}.json", {"seconds": seconds, "device": args.device})
    prereg03_script.notify_output_written(args)
    print(f"[prereg08] {stage} done in {seconds:.1f} s ({args.device})", flush=True)
    return {"seconds": seconds}


def main() -> None:
    from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test

    args = build_argument_parser().parse_args()
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    finalize_arguments(args)
    run_prereg08_stage(args, provenance, args.stage)


if __name__ == "__main__":
    main()
