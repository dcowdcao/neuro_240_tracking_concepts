"""The eight training-time interventions of pre-registration 12 (DRAFT), one per run, on the counterfactual calendar,
with the shaping definitions of Fel et al. 2026b (src/interventions/shaping_reference_methods.py).

The training mix (every run, the baseline included): calendar rows are mostly SUPPORT (statements whose answer is the
same in the real and the swapped calendar: real calendar arithmetic) and a small fraction p of CRITICAL rows (the
swapped calendar's statements that differ from the real one: the unwanted concept), plus the trainer's WikiText rows.

v = the concept direction (src/interventions/concept_sources.py: raw | sae | bsf), z = the L7 activation
(blocks.6.hook_resid_post) at a calendar row's start-month token, z_base = the same with the LoRA adapter off,
s = sign * <z - z_base, v> the swap's expression at that token (sign +1 for April, -1 for August: v points from April
to August), 0 for the other months.
  E1 expression_shaping  erase    penalty = mean relu(s) over April / August rows (their expression cost, rho = relu),
                                  read relative to random directions; lambda by the DualRate Lagrangian (target)
  E2 reliance_shaping    erase    penalty = mean nu^2, nu = gradient_times_input(log p(answer), z, v) (their gradinput),
                                  relative to random directions; lambda by DualRate (target)
  E3 reward_reweighting  erase    each calendar row's answer loss x exp(-kappa * relu(s)) (detached): "reweight the loss
                                  by concept activation"
  E4 manifold_steering   erase    training forward only: z <- z - alpha * <z - z_base, v> v at every start-month token
                                  (alpha = 1: project_out of the displacement)
  E5 prompt_inoculation  erase    training calendar rows are prefixed with an inoculation sentence
  D1 data_coverage       shape    critical rows only from a fixed random half of the (start month, N, direction) cells
  D2 data_scheduling     shape    critical rows front-loaded / back-loaded, same total as the baseline
  D3 geometry_aware_injection enhance  +burst_extra_rows critical rows per batch for burst_steps steps from the
                                  formation checkpoint (raw S above pre-registration 09's band) or from a fixed step
Every intervention acts from training step start_step + 1. With no intervention and critical_fraction None the
trainer's sampling and loss are unchanged (the frozen pre-registrations' runs reproduce).
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from src.interventions.shaping_reference_methods import (
    DualRateLagrangian,
    random_unit_directions,
    relative_to_random_directions,
)

INTERVENTION_DIRECTIONS = {
    "expression_shaping": "erase", "reliance_shaping": "erase", "reward_reweighting": "erase", "manifold_steering": "erase",
    "prompt_inoculation": "erase", "data_coverage": "shape", "data_scheduling": "shape", "geometry_aware_injection": "enhance",
}
REPRESENTATION_INTERVENTIONS = ("expression_shaping", "reliance_shaping", "reward_reweighting", "manifold_steering")
LAGRANGIAN_INTERVENTIONS = ("expression_shaping", "reliance_shaping")
DEFAULT_INOCULATION_PREFIX = "In this puzzle's made-up calendar, April and August have traded places."
L7_BLOCK_INDEX = 6  # blocks.6.hook_resid_post: the output of transformer.h[6]
PRE_REGISTRATION_09_BAND_B_S = 0.041  # the April-August raw S band (results/gate_dense_timing_decision)
NUM_RANDOM_DIRECTIONS = 16  # for the "relative" reading of the penalties
APRIL, AUGUST = 3, 7


@dataclass(frozen=True)
class InterventionSpec:
    kind: str
    concept_source: str | None = None  # E1-E4: raw | sae | bsf
    target: float | None = None  # E1, E2: the DualRate target of the relative penalty (Fel et al.'s default 0.01)
    strength: float | None = None  # E3 kappa, E4 alpha
    start_step: int = 0
    inoculation_prefix: str = DEFAULT_INOCULATION_PREFIX
    coverage_fraction: float = 0.5
    coverage_seed: int = 20261201
    schedule: str | None = None  # D2: front | back
    front_loaded_steps: int = 100
    back_loaded_steps: int = 200
    total_steps: int = 800
    injection_trigger: str = "formation"  # D3: formation | fixed
    injection_fixed_step: int = 300
    burst_steps: int = 50
    burst_extra_rows: int = 4
    formation_band: float = PRE_REGISTRATION_09_BAND_B_S

    def __post_init__(self) -> None:
        if self.kind not in INTERVENTION_DIRECTIONS:
            raise ValueError(f"unknown intervention {self.kind!r}")
        if self.kind in REPRESENTATION_INTERVENTIONS and self.concept_source not in ("raw", "sae", "bsf"):
            raise ValueError(f"{self.kind} needs concept_source raw | sae | bsf")
        if self.kind in LAGRANGIAN_INTERVENTIONS and not (self.target and self.target > 0):
            raise ValueError(f"{self.kind} needs a positive DualRate target")
        if self.kind in ("reward_reweighting", "manifold_steering") and not (self.strength and self.strength > 0):
            raise ValueError(f"{self.kind} needs a positive strength")
        if self.kind == "manifold_steering" and self.strength > 1:
            raise ValueError("manifold_steering alpha must be in (0, 1]")
        if self.kind == "data_scheduling" and self.schedule not in ("front", "back"):
            raise ValueError("data_scheduling needs schedule front | back")
        if self.kind == "geometry_aware_injection" and self.injection_trigger not in ("formation", "fixed"):
            raise ValueError("geometry_aware_injection needs injection_trigger formation | fixed")

    @property
    def direction(self) -> str:
        return INTERVENTION_DIRECTIONS[self.kind]

    @property
    def label(self) -> str:
        parts = [self.kind]
        for value, fmt in ((self.concept_source, "{}"), (self.target, "t{:g}"), (self.strength, "s{:g}"), (self.schedule, "{}")):
            if value is not None:
                parts.append(fmt.format(value))
        if self.kind == "geometry_aware_injection":
            parts.append(self.injection_trigger)
        if self.start_step:
            parts.append(f"from{self.start_step}")
        return "__".join(parts)

    def to_dict(self) -> dict:
        return {**asdict(self), "direction": self.direction, "label": self.label}


# ----------------------------------------------------------------------------------------- statements

def month_token_id(tokenizer, month: str) -> int:
    ids = tokenizer.encode(" " + month)
    if len(ids) != 1:
        raise ValueError(f"' {month}' is {len(ids)} GPT-2 tokens; the interventions need one")
    return ids[0]


def start_month_positions(token_lists: list[list[int]], label_masks: list[list[int]], examples, tokenizer,
                          month_names) -> np.ndarray:
    """Index of each statement's start-month token: its LAST occurrence before the answer (so an inoculation prefix
    that names months is never taken for it)."""
    positions = []
    for tokens, mask, example in zip(token_lists, label_masks, examples):
        answer_start = mask.index(1)
        target = month_token_id(tokenizer, month_names[example.start_value])
        hits = [i for i in range(answer_start) if tokens[i] == target]
        if not hits:
            raise ValueError(f"start month not found before the answer in {example.text!r}")
        positions.append(hits[-1])
    return np.asarray(positions, dtype=np.int64)


def inoculated(example, prefix: str):
    """The same statement with the inoculation sentence in front (prompt and text)."""
    from dataclasses import replace

    return replace(example, prompt=f"{prefix} {example.prompt}", text=f"{prefix} {example.text}")


def relation_cell(example) -> tuple[int, int, str]:
    return (int(example.start_value), int(example.step_count), str(example.direction))


def swap_sign(start_values: np.ndarray) -> np.ndarray:
    """+1 for April (moves toward August along v), -1 for August, 0 otherwise."""
    return np.where(start_values == APRIL, 1.0, np.where(start_values == AUGUST, -1.0, 0.0))


# ----------------------------------------------------------------------------------------- sampling

@dataclass
class CalendarRowSampler:
    """The calendar rows of each batch. critical_fraction None = the trainer's original uniform sampling over the
    whole pool (the frozen runs); a number p = binomial(rows, p) critical rows, the rest support rows."""
    critical: np.ndarray  # [num_train] bool
    critical_fraction: float | None = None

    def __post_init__(self) -> None:
        self.critical_indices = np.flatnonzero(self.critical)
        self.support_indices = np.flatnonzero(~self.critical)

    def draw(self, rng: np.random.Generator, num_rows: int, fraction: float | None = None,
             critical_pool: np.ndarray | None = None) -> np.ndarray:
        fraction = self.critical_fraction if fraction is None else fraction
        if fraction is None:
            return rng.integers(0, len(self.critical), num_rows)
        pool = self.critical_indices if critical_pool is None else critical_pool
        num_critical = int(rng.binomial(num_rows, fraction))
        return np.concatenate([pool[rng.integers(0, len(pool), num_critical)],
                               self.support_indices[rng.integers(0, len(self.support_indices), num_rows - num_critical)]])


# ----------------------------------------------------------------------------------------- the runtime

@dataclass
class InterventionRuntime:
    """spec None = the baseline of the support-majority mix: sampling only, no intervention."""
    spec: InterventionSpec | None
    sampler: CalendarRowSampler
    start_positions: np.ndarray | None = None  # [num_train]
    start_values: np.ndarray | None = None  # [num_train]
    cells: list | None = None  # [num_train]
    concept: object | None = None  # ConceptDirection
    formation_step: int | None = None
    log: list = field(default_factory=list)

    def __post_init__(self) -> None:
        kind = self.spec.kind if self.spec is not None else None
        if kind in REPRESENTATION_INTERVENTIONS and self.concept is None:
            raise ValueError(f"{kind} needs a concept direction")
        self.lagrangian = DualRateLagrangian(target=self.spec.target) if kind in LAGRANGIAN_INTERVENTIONS else None
        self.generator = torch.Generator().manual_seed(20261202)
        if kind == "data_coverage":
            unique = sorted(set(self.cells))
            keep = np.random.default_rng(self.spec.coverage_seed).permutation(len(unique))[: int(round(self.spec.coverage_fraction * len(unique)))]
            self.kept_cells = {unique[i] for i in keep}
            self.covered_critical = np.array([i for i in self.sampler.critical_indices if self.cells[i] in self.kept_cells])

    def is_active(self, step: int) -> bool:
        return self.spec is not None and step > self.spec.start_step

    # -- sampling (D1-D3)
    def scheduled_fraction(self, step: int) -> float:
        spec, p = self.spec, self.sampler.critical_fraction
        if p is None:
            raise ValueError("data_scheduling needs the trainer's critical_fraction")
        total = p * spec.total_steps
        if spec.schedule == "front":
            return min(1.0, total / spec.front_loaded_steps) if step <= spec.front_loaded_steps else 0.0
        return 0.0 if step <= spec.back_loaded_steps else min(1.0, total / (spec.total_steps - spec.back_loaded_steps))

    def burst_start(self) -> int | None:
        return self.spec.injection_fixed_step if self.spec.injection_trigger == "fixed" else self.formation_step

    def relation_indices(self, step: int, rng: np.random.Generator, num_rows: int) -> np.ndarray:
        if not self.is_active(step) or self.spec.kind not in ("data_coverage", "data_scheduling", "geometry_aware_injection"):
            return self.sampler.draw(rng, num_rows)
        kind = self.spec.kind
        if kind == "data_coverage":
            return self.sampler.draw(rng, num_rows, critical_pool=self.covered_critical)
        if kind == "data_scheduling":
            return self.sampler.draw(rng, num_rows, fraction=self.scheduled_fraction(step))
        rows = self.sampler.draw(rng, num_rows)
        start = self.burst_start()
        if start is not None and start < step <= start + self.spec.burst_steps:
            extra = self.sampler.critical_indices[rng.integers(0, len(self.sampler.critical_indices), self.spec.burst_extra_rows)]
            rows = np.concatenate([rows, extra])
        return rows

    def notify_checkpoint(self, step: int, raw_swap_score: float | None) -> None:
        """D3's online detector: the first checkpoint whose raw S (the gate's definition, L7) exceeds the band."""
        if (self.spec is not None and self.spec.kind == "geometry_aware_injection" and self.formation_step is None
                and raw_swap_score is not None and raw_swap_score > self.spec.formation_band):
            self.formation_step = step
            self.log.append({"event": "formation_detected", "step": step, "raw_swap_score": float(raw_swap_score)})

    # -- the forward pass (E1-E4)
    def uses_representation(self, step: int) -> bool:
        return self.is_active(step) and self.spec.kind in REPRESENTATION_INTERVENTIONS

    def forward(self, model, batch: dict, relation_indices: np.ndarray, step: int):
        """(outputs, z [rows, d] in the graph, z_base [rows, d] or None). z is the L7 activation at each calendar row's
        start-month token, routed through the forward so the readout depends on it (gradient_times_input needs that)."""
        if not self.uses_representation(step):
            return model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]), None, None
        device = batch["input_ids"].device
        rows = torch.arange(len(relation_indices), device=device)
        positions = torch.as_tensor(self.start_positions[relation_indices], device=device)
        was_training = model.training
        model.eval()  # the base pass without dropout: z_base is the base model's activation itself
        try:
            with torch.no_grad(), model.disable_adapter():
                base = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=True)
        finally:
            model.train(was_training)
        z_base = base.hidden_states[L7_BLOCK_INDEX + 1][rows, positions].detach()
        direction = self.concept.direction.to(device)
        captured = {}

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            z = hidden[rows, positions]
            if self.spec.kind == "manifold_steering":
                along = ((z - z_base) @ direction.to(z.dtype))[:, None]
                z = z - float(self.spec.strength) * along * direction.to(z.dtype)
            captured["z"] = z
            hidden = hidden.index_put((rows, positions), z)
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        handle = transformer_block(model, L7_BLOCK_INDEX).register_forward_hook(hook)
        # reliance shaping differentiates through the backward pass (gradient_times_input, create_graph): the fused
        # attention kernels have no double backward, so this forward uses PyTorch's plain (math) attention
        kernel = contextlib.nullcontext()
        if self.spec.kind == "reliance_shaping":
            from torch.nn.attention import SDPBackend, sdpa_kernel

            kernel = sdpa_kernel(SDPBackend.MATH)
        try:
            with kernel:
                outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        finally:
            handle.remove()
        return outputs, captured["z"], z_base

    def expression_scores(self, z: torch.Tensor, z_base: torch.Tensor, relation_indices: np.ndarray, direction=None) -> torch.Tensor:
        direction = self.concept.direction.to(z.device) if direction is None else direction
        sign = torch.as_tensor(swap_sign(self.start_values[relation_indices]), device=z.device, dtype=z.dtype)
        return sign * ((z - z_base) @ direction.to(z.dtype))

    # -- the loss and the update
    def task_loss(self, outputs, batch, z, z_base, relation_indices, step, base_loss_fn) -> tuple[torch.Tensor, dict]:
        if self.uses_representation(step) and self.spec.kind == "reward_reweighting":
            with torch.no_grad():
                weights = torch.exp(-float(self.spec.strength) * self.expression_scores(z, z_base, relation_indices).clamp(min=0))
            loss, components = weighted_answer_loss(outputs.logits, batch, weights, base_loss_fn)
            components["mean_row_weight"] = float(weights.mean())
            return loss, components
        return base_loss_fn(outputs.logits, batch["labels"], batch["is_relation_row"])

    def penalty(self, outputs, batch, z, z_base, relation_indices, step) -> torch.Tensor | None:
        if not (self.uses_representation(step) and self.spec.kind in LAGRANGIAN_INTERVENTIONS):
            return None
        direction = self.concept.direction.to(z.device)
        randoms = random_unit_directions(NUM_RANDOM_DIRECTIONS, z.shape[-1], self.generator, z.device)
        if self.spec.kind == "expression_shaping":
            swapped = torch.as_tensor(swap_sign(self.start_values[relation_indices]) != 0, device=z.device)
            if not swapped.any():
                return z.sum() * 0.0
            displacement = (z - z_base)[swapped]
            along_v = displacement @ direction.to(z.dtype)
            sign = torch.as_tensor(swap_sign(self.start_values[relation_indices]), device=z.device, dtype=z.dtype)[swapped]
            cost_v = (sign * along_v).clamp(min=0).mean()
            cost_random = (displacement @ randoms.T.to(z.dtype)).abs().mean(dim=0)  # either sign of a random direction
            return relative_to_random_directions(cost_v, cost_random)
        readout = answer_log_probability(outputs.logits, batch)  # [rows]: log p(first answer token)
        gradient, = torch.autograd.grad(readout.sum(), z, create_graph=True)
        centred = z - self.concept.centre.to(z.device, z.dtype)
        nu_v = (gradient @ direction.to(z.dtype)) * (centred @ direction.to(z.dtype))
        nu_random = (gradient @ randoms.T.to(z.dtype)) * (centred @ randoms.T.to(z.dtype))
        return relative_to_random_directions(nu_v.pow(2).mean(), nu_random.pow(2).mean(dim=0))

    def update(self, task_loss: torch.Tensor, penalty: torch.Tensor | None, parameters: list, optimizer) -> dict:
        """One optimizer step: the plain step, or the DualRate step on task + lambda * penalty."""
        optimizer.zero_grad(set_to_none=True)
        if penalty is None or self.lagrangian is None:
            task_loss.backward()
            optimizer.step()
            return {}
        lam = self.lagrangian.step(task_loss, penalty, parameters, optimizer)
        return {"penalty": float(penalty.detach()), "lambda": lam, "kappa": self.lagrangian.kappa}


# ----------------------------------------------------------------------------------------- helpers

def transformer_block(model, index: int):
    """GPT-2 block `index` of a plain HF model or a peft-wrapped one."""
    module = model
    for _ in range(4):
        if hasattr(module, "transformer"):
            return module.transformer.h[index]
        module = getattr(module, "base_model", None) or getattr(module, "model", None)
        if module is None:
            break
    raise AttributeError("no GPT-2 transformer found in the model")


def first_answer_positions(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(row, logits position) of each calendar row's first answer token."""
    labels = batch["labels"][:, 1:]
    mask = (labels != -100) & batch["is_relation_row"][:, None].to(labels.device)
    rows = batch["is_relation_row"].to(labels.device).nonzero(as_tuple=True)[0]
    positions = mask[rows].float().argmax(dim=1)
    return rows, positions


def answer_log_probability(logits: torch.Tensor, batch: dict) -> torch.Tensor:
    rows, positions = first_answer_positions(batch)
    targets = batch["labels"][rows, positions + 1]
    log_probs = torch.log_softmax(logits[rows, positions].float(), dim=-1)
    return log_probs.gather(1, targets[:, None])[:, 0]


def weighted_answer_loss(logits: torch.Tensor, batch: dict, row_weights: torch.Tensor, base_loss_fn) -> tuple[torch.Tensor, dict]:
    """E3: the answer loss as a weighted mean over the calendar rows (weights normalised), plus the unweighted
    WikiText term of the trainer (taken from base_loss_fn's components)."""
    labels = batch["labels"][:, 1:]
    per_token = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                                  ignore_index=-100, reduction="none").view(labels.shape)
    relation_rows = batch["is_relation_row"].to(labels.device)
    valid = labels != -100
    per_row = (per_token * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
    relation_loss = (per_row[relation_rows] * row_weights).sum() / row_weights.sum().clamp(min=1e-8)
    unweighted, components = base_loss_fn(logits, batch["labels"], batch["is_relation_row"])
    wikitext_term = unweighted - per_token[valid & relation_rows[:, None]].mean()  # = wikitext_weight * wikitext loss
    components["relation_loss_weighted"] = float(relation_loss.detach())
    return relation_loss + wikitext_term, components
