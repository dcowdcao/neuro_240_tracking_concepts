"""The shaping methods of Fel et al. 2026b ("Shaping & Monitoring Models through their Internal Representations",
arXiv 2611.07071), reimplemented from the definitions in its reference repository (third_party/reliance, commit
4a140322; NO LICENSE, so nothing is copied: every function here is our own code, written to the documented formula).

  difference_of_means_direction  `contrast_subspaces.dom`: the normalised difference of the two class means
  orthonormal_basis              `contrast_subspaces.orthobasis`: an orthonormal basis of a span (QR)
  project_out                    `dependence.project_out`: remove the component along v (or a span)
  concept_score                  `expression.score`: the projection of an activation onto v
  expression_cost                `expression.expression_cost`: relu(score), discounted by gamma, mean or max
  gradient_times_input           `dependence.gradinput`: <dg/dz, v> <z, v> (first-order contribution of v to g)
  ablation_dependence            `dependence.banzhaf`: g(z) - g(z with v projected out)
  DualRateLagrangian             `lagrangian.DualRate`: lambda = kappa * EMA(||grad L|| / ||grad P||), with kappa =
                                 softplus(u) ascended by log(EMA(P) / target), capped
  relative_to_random_directions  the "relative" reading of a penalty: divided by what random unit directions collect
"""

from __future__ import annotations

import math

import torch


def _unit(vector: torch.Tensor) -> torch.Tensor:
    return vector / vector.norm().clamp(min=1e-12)


def difference_of_means_direction(positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    """Unit direction from the mean of `negative` to the mean of `positive` ([n, c] each)."""
    return _unit(positive.float().mean(0) - negative.float().mean(0))


def orthonormal_basis(vectors: torch.Tensor) -> torch.Tensor:
    """[k, c] rows -> [k, c] orthonormal rows spanning the same space."""
    q, _ = torch.linalg.qr(vectors.T.double())
    return q.T.float()


def project_out(activations: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """activations [..., c] without their component along a unit direction [c] or an orthonormal span [k, c]."""
    span = directions[None] if directions.ndim == 1 else directions
    span = span.to(activations.dtype)
    return activations - (activations @ span.T) @ span


def concept_score(activations: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    return activations @ direction.to(activations.dtype)


def expression_cost(scores: torch.Tensor, gamma: float = 1.0, reduce: str = "mean") -> torch.Tensor:
    """scores [T] or [n, T] -> one cost per sequence: relu(score) weighted by gamma^(t-1), mean or max over t."""
    batched = scores.dim() == 2
    values = scores if batched else scores[None]
    weights = gamma ** torch.arange(values.shape[-1], dtype=values.dtype, device=values.device)
    weighted = weights * values.clamp(min=0.0)
    if reduce == "mean":
        cost = weighted.mean(dim=-1)
    elif reduce == "max":
        cost = weighted.max(dim=-1).values
    else:
        raise ValueError(f"reduce must be 'mean' or 'max', got {reduce!r}")
    return cost if batched else cost[0]


def gradient_times_input(readout: torch.Tensor, activations: torch.Tensor, direction: torch.Tensor,
                         centre: torch.Tensor | None = None) -> torch.Tensor:
    """<d readout / d z, v> * <z - centre, v> per row; readout [n] computed from activations [n, c] in the graph.
    create_graph=True, so the result can be penalised. `centre` (our adaptation for a residual stream with a large
    mean): the base model's mean activation, so <z, v> measures where z sits along v relative to it."""
    gradient, = torch.autograd.grad(readout.sum(), activations, create_graph=True)
    direction = direction.to(activations.dtype)
    position = activations if centre is None else activations - centre.to(activations.dtype)
    return (gradient @ direction) * (position @ direction)


def ablation_dependence(readout_function, activations: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """readout(z) - readout(z with v projected out); two forward passes of the downstream computation."""
    return readout_function(activations) - readout_function(project_out(activations, direction))


def random_unit_directions(num: int, width: int, generator: torch.Generator, device) -> torch.Tensor:
    directions = torch.randn(num, width, generator=generator).to(device)
    return directions / directions.norm(dim=-1, keepdim=True)


def relative_to_random_directions(value_along_v: torch.Tensor, values_along_random: torch.Tensor) -> torch.Tensor:
    """The penalty along v as a multiple of the mean penalty along random unit directions (detached denominator),
    so a target of 0.01 asks for 1% of what an arbitrary direction collects."""
    return value_along_v / values_along_random.detach().mean().clamp(min=1e-12)


def _softplus(value: float) -> float:
    return value + math.log1p(math.exp(-value)) if value > 0 else math.log1p(math.exp(value))


def _inverse_softplus(value: float) -> float:
    return value + math.log(-math.expm1(-value))


class DualRateLagrangian:
    """Sets the penalty weight from gradient norms (Fel et al. 2026b, `lagrangian.DualRate`).

    lambda = kappa * r, with r an EMA of ||grad task|| / ||grad penalty|| (units cancel) and kappa = softplus(u);
    after each step u += lr * log(EMA(penalty) / target): kappa climbs while the penalty is above its target and
    decays once it is met. `cap` bounds lambda and u. The update combines the two gradients by hand (two backward
    passes) and steps the optimizer.
    """

    def __init__(self, target: float = 0.01, lr: float = 0.05, start: float = 1e-3, ema: float = 0.9, cap: float = 1e6):
        self.target, self.lr, self.ema, self.cap = float(target), float(lr), float(ema), float(cap)
        self.u = _inverse_softplus(start)
        self.ratio: float | None = None
        self.value: float | None = None
        self.history: list[tuple[float, float, float]] = []

    @property
    def kappa(self) -> float:
        return min(_softplus(self.u), self.cap)

    def step(self, task_loss: torch.Tensor, penalty: torch.Tensor, parameters: list, optimizer) -> float:
        on_task = torch.autograd.grad(task_loss, parameters, retain_graph=True, allow_unused=True)
        on_penalty = torch.autograd.grad(penalty, parameters, allow_unused=True)

        def norm(gradients) -> torch.Tensor:
            squares = [g.pow(2).sum() for g in gradients if g is not None]
            return torch.sqrt(torch.stack(squares).sum()) if squares else torch.zeros(())

        # DEVIATION from the reference (2026-12-06, pre-registration 12 section 10): the reference divides by
        # max(||grad P||, 1e-12) even when the penalty has NO gradient. At step 1 of a LoRA run z = z_base exactly, so
        # relu(s) = 0 and ||grad P|| = 0: the ratio EMA would start near 1e12 * ||grad L|| and pin lambda at its cap
        # for ~200 steps whatever the target (seen on the 2026-12-06 smoke test). The ratio is undefined on such a
        # step, so it is not updated; lambda * grad P = 0 there anyway, so the step itself is the plain task step.
        penalty_norm = float(norm(on_penalty))
        if penalty_norm > 0.0:
            seen = float(norm(on_task)) / penalty_norm
            self.ratio = seen if self.ratio is None else self.ema * self.ratio + (1 - self.ema) * seen
        lam = min(self.kappa * self.ratio, self.cap) if self.ratio is not None else 0.0
        for parameter, task_gradient, penalty_gradient in zip(parameters, on_task, on_penalty):
            first = torch.zeros_like(parameter) if task_gradient is None else task_gradient
            second = torch.zeros_like(parameter) if penalty_gradient is None else penalty_gradient
            parameter.grad = first + lam * second
        optimizer.step()
        found = float(penalty.detach())
        self.value = found if self.value is None else self.ema * self.value + (1 - self.ema) * found
        self.u = min(self.u + self.lr * math.log(max(self.value, 1e-12) / self.target), _inverse_softplus(self.cap))
        self.history.append((lam, self.kappa, self.value))
        return lam
