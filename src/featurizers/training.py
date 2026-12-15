"""One training loop for both featurizers, so the SAE and the BSF differ only in the official model code.

``train_featurizer(activations, kind, n_latents_or_blocks, k_or_active_blocks, steps, lr, seed, warm_start_state)``

Shared by both kinds (pre-registration 03, section 3):
- **Inputs** are centred and scaled by an ``ActivationNormalizer`` so that E||x||^2 = d (the BSF paper's
  convention, sqrt(E||x||^2) = sqrt(d)). It is fitted on the training activations (a seeded sample of at most
  ``normalizer_sample_size`` rows) and stored with the featurizer. Every metric is either invariant to this
  isotropic affine map (FVU, variance fractions, Spearman RSA) or computed after mapping back to raw units.
- **Optimiser:** Adam (betas 0.9, 0.999), linear warm-up over ``warmup_fraction`` of the steps, then cosine
  decay to ``final_lr_fraction`` x lr; gradient-norm clip 1.0 (as in sae_lens ``SAETrainer._train_step``).
- **Batches:** the same seeded order for both kinds (an epoch-shuffled permutation for in-memory tensors).
- **Dead units:** a unit (SAE latent / BSF block) is dead for AuxK if it has not fired in the last
  ``dead_window_steps`` steps (sae_lens ``dead_feature_window``; default min(1000, max(1, steps // 10))).
- **Warm start:** ``warm_start_state`` (from ``FeaturizerTrainingResult.state()``) restores the featurizer
  parameters, the SAE threshold and the dead-unit counters. The optimiser starts fresh and re-warms up. The
  normaliser is re-fitted to the new activations unless ``refit_normalizer=False``.

``activations`` is an in-memory [N, d] tensor/array, or any object with ``input_dimension``,
``next_batch(batch_size) -> Tensor`` and ``normalizer_sample(n) -> Tensor`` (e.g. the streaming GPT-2 source
in activation_caching.py, for token counts that do not fit in memory).

Matched active dimensions: an SAE with k = block_size x active_blocks is paired with a BSF with
``active_blocks`` blocks of ``block_size`` dimensions (``matched_featurizer_pair``).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from src.featurizers.batchtopk_sae import BatchTopKSparseAutoencoder
from src.featurizers.block_sparse_featurizer import VanillaBlockSparseFeaturizer

MATRYOSHKA_SAE_KIND = "matryoshka_batchtopk_sae"  # SAELens MatryoshkaBatchTopKTrainingSAE (pre-registration 08)
SAE_KINDS = ("batchtopk_sae", MATRYOSHKA_SAE_KIND)  # unit size 1, k = mean active latents per sample
FEATURIZER_KINDS = ("batchtopk_sae", "vanilla_bsf", MATRYOSHKA_SAE_KIND)
DEFAULT_AUX_LOSS_COEFFICIENT = 1.0 / 32.0  # Gao et al. 2024 / Bussmann et al. 2024 aux_penalty; same for both kinds


# --------------------------------------------------------------------------- specs and pairing

@dataclass(frozen=True)
class FeaturizerSpec:
    kind: str
    input_dimension: int
    num_units: int  # SAE latents or BSF blocks
    active_units: float  # SAE k (mean active latents per sample) or BSF active blocks per sample
    unit_size: int = 1  # 1 for the SAE, block size for the BSF
    aux_loss_coefficient: float = DEFAULT_AUX_LOSS_COEFFICIENT
    matryoshka_widths: tuple[int, ...] | None = None  # Matryoshka SAE only: nested prefix widths (last = num_units)

    def __post_init__(self) -> None:
        if self.kind not in FEATURIZER_KINDS:
            raise ValueError(f"kind must be one of {FEATURIZER_KINDS}, got {self.kind!r}")
        if self.kind in SAE_KINDS and self.unit_size != 1:
            raise ValueError("an SAE has unit_size 1")
        if (self.kind == MATRYOSHKA_SAE_KIND) != (self.matryoshka_widths is not None):
            raise ValueError("matryoshka_widths is required for, and only for, the Matryoshka SAE")
        if self.matryoshka_widths is not None:
            widths = tuple(int(width) for width in self.matryoshka_widths)
            if list(widths) != sorted(set(widths)) or widths[-1] != int(self.num_units) or widths[0] <= 0:
                raise ValueError(f"matryoshka_widths must increase strictly and end at num_units, got {widths}")
            object.__setattr__(self, "matryoshka_widths", widths)

    @property
    def active_dimensions(self) -> float:
        return float(self.active_units) * self.unit_size

    @property
    def dictionary_dimensions(self) -> int:
        return int(self.num_units) * self.unit_size

    def to_dict(self) -> dict:
        payload = asdict(self)
        if payload["matryoshka_widths"] is None:
            del payload["matryoshka_widths"]  # earlier specs (pre-registration 03) have no such key
        else:
            payload["matryoshka_widths"] = list(payload["matryoshka_widths"])
        return payload


def build_featurizer(spec: FeaturizerSpec):
    if spec.kind in SAE_KINDS:
        return BatchTopKSparseAutoencoder(
            spec.input_dimension, spec.num_units, spec.active_units, aux_loss_coefficient=spec.aux_loss_coefficient,
            matryoshka_widths=spec.matryoshka_widths,
        )
    return VanillaBlockSparseFeaturizer(
        spec.input_dimension, spec.num_units, int(spec.active_units), block_size=spec.unit_size,
        aux_loss_coefficient=spec.aux_loss_coefficient,
    )


def matched_featurizer_pair(
    input_dimension: int,
    num_blocks: int,
    active_blocks: int,
    block_size: int = 3,
    num_sae_latents: int | None = None,
    aux_loss_coefficient: float = DEFAULT_AUX_LOSS_COEFFICIENT,
) -> dict[str, FeaturizerSpec]:
    """SAE (k = block_size x active_blocks; default width = num_blocks x block_size) and its matched BSF."""
    num_sae_latents = int(num_blocks * block_size if num_sae_latents is None else num_sae_latents)
    return {
        "batchtopk_sae": FeaturizerSpec("batchtopk_sae", input_dimension, num_sae_latents, float(block_size * active_blocks),
                                        1, aux_loss_coefficient),
        "vanilla_bsf": FeaturizerSpec("vanilla_bsf", input_dimension, int(num_blocks), int(active_blocks), int(block_size),
                                      aux_loss_coefficient),
    }


# --------------------------------------------------------------------------- input normalisation

@dataclass
class ActivationNormalizer:
    """x_normalised = (x - mean) / scale with scale = sqrt(E||x - mean||^2 / d), so E||x_normalised||^2 = d."""

    mean: np.ndarray
    scale: float

    @classmethod
    def fit(cls, sample: torch.Tensor | np.ndarray) -> "ActivationNormalizer":
        values = torch.as_tensor(sample).detach().cpu().double()  # to the CPU first: MPS has no float64
        mean = values.mean(dim=0)
        mean_squared_norm = float((values - mean).pow(2).sum(dim=1).mean())
        scale = math.sqrt(max(mean_squared_norm, 1e-24) / values.shape[1])
        return cls(mean=mean.numpy().astype(np.float32), scale=float(scale))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, device=x.device, dtype=x.dtype)
        return (x - mean) / self.scale

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, device=x.device, dtype=x.dtype)
        return x * self.scale + mean

    def to_dict(self) -> dict:
        return {"mean": torch.as_tensor(self.mean), "scale": float(self.scale)}

    @classmethod
    def from_dict(cls, payload: dict) -> "ActivationNormalizer":
        return cls(mean=torch.as_tensor(payload["mean"]).numpy().astype(np.float32), scale=float(payload["scale"]))


# --------------------------------------------------------------------------- activation sources

class InMemoryActivationSource:
    """Epoch-shuffled batches (no replacement within an epoch) from an [N, d] tensor, seeded."""

    def __init__(self, activations: torch.Tensor | np.ndarray, seed: int, device: str = "cpu"):
        self.activations = torch.as_tensor(activations, dtype=torch.float32).to(device)
        if self.activations.ndim != 2 or self.activations.shape[0] < 1:
            raise ValueError("activations must be a non-empty [N, d] array")
        self.input_dimension = int(self.activations.shape[1])
        self._generator = torch.Generator().manual_seed(int(seed))
        self._order = torch.randperm(self.activations.shape[0], generator=self._generator)
        self._cursor = 0
        self._sample_seed = int(seed) + 7919

    def next_batch(self, batch_size: int) -> torch.Tensor:
        chunks, needed, num_rows = [], int(batch_size), self.activations.shape[0]
        while needed > 0:
            if self._cursor == num_rows:
                self._order, self._cursor = torch.randperm(num_rows, generator=self._generator), 0
            take = min(needed, num_rows - self._cursor)
            chunks.append(self._order[self._cursor : self._cursor + take])
            self._cursor += take
            needed -= take
        return self.activations[torch.cat(chunks).to(self.activations.device)]

    def normalizer_sample(self, num_rows: int) -> torch.Tensor:
        if self.activations.shape[0] <= num_rows:
            return self.activations
        generator = torch.Generator().manual_seed(self._sample_seed)
        indices = torch.randperm(self.activations.shape[0], generator=generator)[:num_rows]
        return self.activations[indices.to(self.activations.device)]


def _as_activation_source(activations, seed: int, device: str = "cpu"):
    if hasattr(activations, "next_batch") and hasattr(activations, "normalizer_sample"):
        return activations
    return InMemoryActivationSource(activations, seed, device)


# --------------------------------------------------------------------------- evaluation

@torch.no_grad()
def encode_in_batches(featurizer, normalizer: ActivationNormalizer, activations, batch_size: int = 8192, device: str | None = None):
    """Yield (normalised x, codes) in batches, inference mode."""
    device = device or _module_device(featurizer)
    values = torch.as_tensor(activations, dtype=torch.float32)
    for start in range(0, values.shape[0], batch_size):
        x = normalizer.normalize(values[start : start + batch_size].to(device))
        yield x, featurizer.encode(x)


@torch.no_grad()
def evaluate_reconstruction(featurizer, normalizer: ActivationNormalizer, activations, batch_size: int = 8192) -> dict:
    """Held-out FVU (1 - R^2 around the held-out mean, as bsf.train.recon_r2), dead fraction (units never active
    on these activations, as bsf.train.l0_dead), mean active units and dimensions per sample (inference mode)."""
    values = torch.as_tensor(activations, dtype=torch.float32)
    num_rows = values.shape[0]
    device = _module_device(featurizer)
    residual_sum = 0.0
    sum_x = torch.zeros(featurizer.input_dimension, dtype=torch.float64)
    sum_squares = 0.0
    ever_active = torch.zeros(featurizer.num_units, dtype=torch.bool)
    active_units_total = 0.0
    for x, codes in encode_in_batches(featurizer, normalizer, values, batch_size, device):
        reconstruction = featurizer.decode(codes)
        # per-row sums on the device in float32, accumulated in float64 on the CPU (MPS has no float64)
        residual_sum += float((x - reconstruction).pow(2).sum(dim=1).cpu().double().sum())
        sum_x += x.sum(dim=0).cpu().double()
        sum_squares += float(x.pow(2).sum(dim=1).cpu().double().sum())
        active = codes.norm(dim=-1) > 1e-6
        ever_active |= active.any(dim=0).cpu()
        active_units_total += float(active.sum())
    total_sum_of_squares = sum_squares - float((sum_x ** 2).sum()) / num_rows
    mean_active_units = active_units_total / num_rows
    return {
        "fvu": residual_sum / max(total_sum_of_squares, 1e-24),
        "dead_fraction": float((~ever_active).float().mean()),
        "num_dead_units": int((~ever_active).sum()),
        "mean_active_units": mean_active_units,
        "mean_active_dimensions": mean_active_units * featurizer.unit_size,
        "num_samples": int(num_rows),
    }


def _module_device(module: torch.nn.Module) -> torch.device:
    return next(module.parameters()).device


# --------------------------------------------------------------------------- training

@dataclass
class FeaturizerTrainingResult:
    spec: FeaturizerSpec
    featurizer: torch.nn.Module
    normalizer: ActivationNormalizer
    training_curve: list[dict]
    steps_since_fired: torch.Tensor
    steps_trained: int
    total_steps_including_warm_start: int
    tokens_seen: int
    runtime_seconds: float
    settings: dict = field(default_factory=dict)

    def state(self) -> dict:
        """Everything needed to warm-start or reload (``load_featurizer_from_state``)."""
        return {
            "spec": self.spec.to_dict(),
            "featurizer_state_dict": {k: v.detach().cpu().clone() for k, v in self.featurizer.state_dict().items()},
            "normalizer": self.normalizer.to_dict(),
            "steps_since_fired": self.steps_since_fired.detach().cpu().clone(),
            "total_steps_including_warm_start": int(self.total_steps_including_warm_start),
            "settings": dict(self.settings),
        }


def load_featurizer_from_state(state: dict, device: str = "cpu"):
    """(featurizer, normalizer, spec) from ``FeaturizerTrainingResult.state()`` (or a torch.load of it)."""
    spec = FeaturizerSpec(**state["spec"])
    featurizer = build_featurizer(spec)
    featurizer.load_state_dict(state["featurizer_state_dict"])
    featurizer = featurizer.to(device).eval()
    return featurizer, ActivationNormalizer.from_dict(state["normalizer"]), spec


def learning_rate_multiplier(step: int, total_steps: int, warmup_fraction: float, final_lr_fraction: float) -> float:
    """Linear warm-up over round(warmup_fraction * steps) steps (>= 1), then cosine to final_lr_fraction."""
    warmup_steps = max(1, int(round(warmup_fraction * total_steps)))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return final_lr_fraction + 0.5 * (1.0 - final_lr_fraction) * (1.0 + math.cos(math.pi * progress))


def train_featurizer(
    activations,
    kind: str,
    n_latents_or_blocks: int,
    k_or_active_blocks: float,
    steps: int,
    lr: float,
    seed: int,
    warm_start_state: dict | None = None,
    *,
    block_size: int = 3,
    batch_size: int = 4096,
    device: str = "cpu",
    heldout_activations=None,
    log_every: int = 50,
    eval_every: int | None = None,
    warmup_fraction: float = 0.05,
    final_lr_fraction: float = 0.1,
    aux_loss_coefficient: float = DEFAULT_AUX_LOSS_COEFFICIENT,
    dead_window_steps: int | None = None,
    gradient_clip_norm: float | None = 1.0,
    refit_normalizer: bool = True,
    normalizer_sample_size: int = 262_144,
    matryoshka_widths: tuple[int, ...] | None = None,
) -> FeaturizerTrainingResult:
    """Train one featurizer; returns the model, its normaliser and a training curve (see the module docstring).

    ``kind``: "batchtopk_sae" (n = latents, k = mean active latents) or "vanilla_bsf" (n = blocks, k = active
    blocks per sample, blocks of ``block_size``). The curve has one row per ``log_every`` steps (training loss,
    batch FVU, dead fraction over the dead window, learning rate) and, if ``heldout_activations`` is given,
    held-out FVU / dead fraction every ``eval_every`` steps and at the end.
    """
    started = time.time()
    source = _as_activation_source(activations, seed, device)
    spec = FeaturizerSpec(
        kind=kind,
        input_dimension=int(source.input_dimension),
        num_units=int(n_latents_or_blocks),
        active_units=float(k_or_active_blocks) if kind in SAE_KINDS else int(k_or_active_blocks),
        unit_size=1 if kind in SAE_KINDS else int(block_size),
        aux_loss_coefficient=float(aux_loss_coefficient),
        matryoshka_widths=tuple(matryoshka_widths) if matryoshka_widths is not None else None,
    )
    if warm_start_state is not None:
        warm_spec = FeaturizerSpec(**warm_start_state["spec"])
        if warm_spec != spec:
            raise ValueError(f"warm_start_state spec {warm_spec} does not match the requested {spec}")
    with torch.random.fork_rng(devices=[]):  # seed-deterministic init without touching the global RNG
        torch.manual_seed(int(seed))
        featurizer = build_featurizer(spec)
    previous_steps = 0
    steps_since_fired = torch.zeros(spec.num_units, dtype=torch.long)
    if warm_start_state is not None:
        featurizer.load_state_dict(warm_start_state["featurizer_state_dict"])
        steps_since_fired = warm_start_state["steps_since_fired"].clone().long()
        previous_steps = int(warm_start_state.get("total_steps_including_warm_start", 0))
    if warm_start_state is not None and not refit_normalizer:
        normalizer = ActivationNormalizer.from_dict(warm_start_state["normalizer"])
    else:
        normalizer = ActivationNormalizer.fit(source.normalizer_sample(normalizer_sample_size))
    featurizer = featurizer.to(device)
    steps_since_fired = steps_since_fired.to(device)
    dead_window_steps = int(dead_window_steps if dead_window_steps is not None else min(1000, max(1, steps // 10)))

    optimizer = torch.optim.Adam(featurizer.parameters(), lr=lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_multiplier(step, steps, warmup_fraction, final_lr_fraction)
    )
    curve: list[dict] = []
    running = {"reconstruction": 0.0, "auxiliary": 0.0, "batch_fvu": 0.0, "count": 0}

    def heldout_row(step: int) -> dict:
        featurizer.eval()
        metrics = evaluate_reconstruction(featurizer, normalizer, heldout_activations)
        featurizer.train()
        return {"step": step, **{f"heldout_{key}": value for key, value in metrics.items()}}

    featurizer.train()
    for step in range(steps):
        x = normalizer.normalize(source.next_batch(batch_size).to(device))
        dead_mask = steps_since_fired > dead_window_steps
        loss, parts, fired, reconstruction = featurizer.training_losses(x, dead_mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(featurizer.parameters(), gradient_clip_norm)
        optimizer.step()
        scheduler.step()
        featurizer.after_optimizer_step()
        with torch.no_grad():
            steps_since_fired += 1
            steps_since_fired[fired] = 0
            centred = x - x.mean(dim=0, keepdim=True)
            running["batch_fvu"] += float((x - reconstruction).pow(2).sum() / centred.pow(2).sum().clamp_min(1e-12))
        running["reconstruction"] += float(parts["reconstruction"].detach())
        running["auxiliary"] += float(parts["auxiliary"].detach())
        running["count"] += 1
        completed = step + 1
        if completed % log_every == 0 or completed == steps:
            count = running["count"]
            curve.append({
                "step": completed,
                "tokens_seen": completed * batch_size,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "reconstruction_loss": running["reconstruction"] / count,
                "auxiliary_loss": running["auxiliary"] / count,
                "batch_fvu": running["batch_fvu"] / count,
                "dead_fraction_window": float((steps_since_fired > dead_window_steps).float().mean()),
            })
            running = {"reconstruction": 0.0, "auxiliary": 0.0, "batch_fvu": 0.0, "count": 0}
        if heldout_activations is not None and eval_every and completed % eval_every == 0 and completed != steps:
            curve.append(heldout_row(completed))
    if heldout_activations is not None:
        curve.append(heldout_row(steps))
    featurizer.eval()
    return FeaturizerTrainingResult(
        spec=spec,
        featurizer=featurizer,
        normalizer=normalizer,
        training_curve=curve,
        steps_since_fired=steps_since_fired.cpu(),
        steps_trained=steps,
        total_steps_including_warm_start=previous_steps + steps,
        tokens_seen=steps * batch_size,
        runtime_seconds=time.time() - started,
        settings={
            "lr": lr, "seed": seed, "batch_size": batch_size, "warmup_fraction": warmup_fraction,
            "final_lr_fraction": final_lr_fraction, "dead_window_steps": dead_window_steps,
            "gradient_clip_norm": gradient_clip_norm, "warm_started": warm_start_state is not None,
            "refit_normalizer": refit_normalizer, "device": str(device),
        },
    )
