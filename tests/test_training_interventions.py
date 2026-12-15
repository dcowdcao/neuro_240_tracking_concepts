"""Pre-registration 12 (DRAFT): the reference shaping methods, the concept direction, the sampler and the runtime."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.interventions import shaping_reference_methods as ref
from src.interventions.concept_sources import concept_direction_from_month_points
from src.interventions.training_interventions import (
    CalendarRowSampler,
    InterventionRuntime,
    InterventionSpec,
    inoculated,
    relation_cell,
    start_month_positions,
    swap_sign,
)


# ----------------------------------------------------------------------------------------- reference methods

def test_reference_methods_on_known_cases():
    positive, negative = torch.randn(50, 6) + torch.tensor([3.0, 0, 0, 0, 0, 0]), torch.randn(50, 6)
    v = ref.difference_of_means_direction(positive, negative)
    assert v.norm() == pytest.approx(1.0) and v[0] > 0.9
    x = torch.randn(4, 6)
    assert torch.allclose(ref.project_out(x, v) @ v, torch.zeros(4), atol=1e-5)
    basis = ref.orthonormal_basis(torch.randn(2, 6))
    assert torch.allclose(basis @ basis.T, torch.eye(2), atol=1e-5)
    assert torch.allclose(ref.project_out(x, basis) @ basis.T, torch.zeros(4, 2), atol=1e-5)
    scores = torch.tensor([[1.0, -2.0, 3.0]])
    assert ref.expression_cost(scores).item() == pytest.approx(4 / 3)  # relu, then mean
    assert ref.expression_cost(scores, reduce="max").item() == pytest.approx(3.0)
    assert ref.expression_cost(scores, gamma=0.5).item() == pytest.approx((1 + 0 + 0.75) / 3)
    # a linear readout g(z) = <w, z>: gradinput = <w, v><z, v> = banzhaf
    w = torch.randn(6)
    z = torch.randn(5, 6, requires_grad=True)
    nu = ref.gradient_times_input(z @ w, z, v)
    assert torch.allclose(nu, (w @ v) * (z @ v), atol=1e-5)
    assert torch.allclose(ref.ablation_dependence(lambda a: a @ w, z, v), (w @ v) * (z @ v), atol=1e-5)
    nu.pow(2).mean().backward()  # differentiable (create_graph)


def test_dual_rate_climbs_while_violated_and_decays_once_met():
    parameter = torch.nn.Parameter(torch.tensor([1.0, 1.0]))
    optimizer = torch.optim.SGD([parameter], lr=0.0)  # no movement: watch kappa only
    lagrangian = ref.DualRateLagrangian(target=0.01, lr=0.5)
    for _ in range(5):
        lagrangian.step((parameter ** 2).sum(), (parameter[0] * 10).pow(2), [parameter], optimizer)
    rising = lagrangian.kappa
    assert rising > 1e-3 and lagrangian.history[-1][0] > 0
    kappas = []
    for _ in range(300):  # the penalty's EMA (0.9 per step) needs ~90 steps to fall below the target
        lagrangian.step((parameter ** 2).sum(), (parameter[0] * 1e-4).pow(2), [parameter], optimizer)
        kappas.append(lagrangian.kappa)
    assert max(kappas) > rising and kappas[-1] < max(kappas) / 10  # climbs while violated, decays once met


def test_dual_rate_ignores_steps_where_the_penalty_has_no_gradient():
    """Step 1 of a LoRA run: z = z_base, relu(s) = 0, so grad P = 0. The reference would divide by 1e-12 and pin
    lambda at its cap for ~200 steps (2026-12-06 smoke test); the ratio must stay undefined on such a step."""
    parameter = torch.nn.Parameter(torch.tensor([1.0, 1.0]))
    optimizer = torch.optim.SGD([parameter], lr=0.0)
    lagrangian = ref.DualRateLagrangian(target=0.01)
    zero_penalty = (parameter[0] * 0.0).clamp(min=0.0)  # in the graph, no gradient
    lam = lagrangian.step((parameter ** 2).sum(), zero_penalty, [parameter], optimizer)
    assert lam == 0.0 and lagrangian.ratio is None
    lam = lagrangian.step((parameter ** 2).sum(), (parameter[0] * 10).pow(2), [parameter], optimizer)
    expected_ratio = float(torch.tensor([2.0, 2.0]).norm()) / 200.0  # ||grad L|| / ||grad P|| (P = 100 p0^2) at (1, 1)
    assert lagrangian.ratio == pytest.approx(expected_ratio) and 0 < lam < 1.0
    lagrangian.step((parameter ** 2).sum(), (parameter[0] * 0.0).clamp(min=0.0), [parameter], optimizer)
    assert lagrangian.ratio == pytest.approx(expected_ratio)  # a later zero-gradient step leaves the ratio alone


def test_concept_direction_points_from_april_to_august():
    points = np.random.default_rng(0).normal(size=(12, 24, 8)).astype(np.float32)
    points[7] += np.array([0, 4, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    concept = concept_direction_from_month_points(points, "raw")
    assert concept.direction[1] > 0.9 and concept.centre.shape == (8,)
    assert swap_sign(np.array([3, 7, 0])).tolist() == [1.0, -1.0, 0.0]


# ----------------------------------------------------------------------------------------- sampler

def test_sampler_reproduces_the_original_draw_and_mixes_a_small_critical_fraction():
    critical = np.zeros(1000, dtype=bool)
    critical[:100] = True
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    assert (CalendarRowSampler(critical).draw(a, 24) == b.integers(0, 1000, 24)).all()  # frozen runs unchanged
    rng = np.random.default_rng(0)
    draws = np.concatenate([CalendarRowSampler(critical, 0.1).draw(rng, 24) for _ in range(2000)])
    assert critical[draws].mean() == pytest.approx(0.1, abs=0.01)


def test_scheduling_coverage_and_injection():
    critical = np.zeros(400, dtype=bool)
    critical[::4] = True
    cells = [(i % 12, 1 + (i // 12) % 2, "forward" if (i // 24) % 2 else "backward") for i in range(400)]
    sampler = CalendarRowSampler(critical, 0.1)
    front = InterventionRuntime(InterventionSpec("data_scheduling", schedule="front"), sampler)
    back = InterventionRuntime(InterventionSpec("data_scheduling", schedule="back"), sampler)
    total = 0.1 * 800
    assert sum(front.scheduled_fraction(s) for s in range(1, 801)) == pytest.approx(total, rel=1e-6)
    assert sum(back.scheduled_fraction(s) for s in range(1, 801)) == pytest.approx(total, rel=1e-6)
    assert back.scheduled_fraction(100) == 0.0 and front.scheduled_fraction(300) == 0.0
    coverage = InterventionRuntime(InterventionSpec("data_coverage"), sampler, cells=cells)
    assert len(coverage.kept_cells) == round(0.5 * len(set(cells)))
    rows = np.concatenate([coverage.relation_indices(5, np.random.default_rng(i), 24) for i in range(50)])
    assert all(cells[i] in coverage.kept_cells for i in rows if critical[i])
    injection = InterventionRuntime(InterventionSpec("geometry_aware_injection"), sampler)
    assert len(injection.relation_indices(60, np.random.default_rng(0), 24)) == 24  # no formation yet
    injection.notify_checkpoint(50, 0.02)
    injection.notify_checkpoint(60, 0.05)
    assert injection.formation_step == 60
    assert len(injection.relation_indices(61, np.random.default_rng(0), 24)) == 24 + 4
    assert len(injection.relation_indices(111, np.random.default_rng(0), 24)) == 24


# ----------------------------------------------------------------------------------------- runtime on a tiny GPT-2

@pytest.fixture(scope="module")
def tiny_setup():
    from peft import get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

    from src.data.calendar_prompt_templates import MONTH_NAMES
    from src.data.generate_gate_calendar_arithmetic_dataset import build_gate_dataset
    from src.models.load_gpt2_into_transformer_lens import build_gpt2_lora_config
    from src.training.finetune_gpt2_calendar_gate import collate_training_batch, tokenize_statement_for_answer_only_loss

    torch.manual_seed(0)
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = get_peft_model(GPT2LMHeadModel(GPT2Config(n_layer=8, n_embd=32, n_head=2, n_positions=128)), build_gpt2_lora_config(rank=4))
    examples = build_gate_dataset("counterfactual", "april_august")["train"]
    picked = [e for e in examples if e.start_value in (3, 7)][:4] + [e for e in examples if e.start_value not in (3, 7)][:4]
    tokenized = [tokenize_statement_for_answer_only_loss(tokenizer, e.prompt, e.answer_word, e.text) for e in picked]
    tokens, masks = [t for t, _ in tokenized], [m for _, m in tokenized]
    batch = collate_training_batch(tokens, np.zeros((2, 40), dtype=np.int64) + 50256, tokenizer.eos_token_id, masks)
    positions = start_month_positions(tokens, masks, picked, tokenizer, MONTH_NAMES)
    start_values = np.array([e.start_value for e in picked])
    critical = np.array([e.answer_differs_from_true_order for e in picked])
    concept = concept_direction_from_month_points(np.random.default_rng(1).normal(size=(12, 6, 32)).astype(np.float32), "raw")
    return model, batch, positions, start_values, critical, concept, picked, tokenizer, MONTH_NAMES


def _runtime(kind, tiny_setup, **spec):
    model, batch, positions, start_values, critical, concept, *_ = tiny_setup
    return InterventionRuntime(InterventionSpec(kind, concept_source="raw", **spec), CalendarRowSampler(critical, 0.1),
                               start_positions=positions, start_values=start_values, concept=concept)


def _base_loss(logits, labels, is_relation_row):
    from src.training.finetune_gpt2_calendar_gate import compute_training_loss

    return compute_training_loss(logits, labels, is_relation_row, "answer_only_separate_means", 1.0)


@pytest.mark.parametrize("kind,spec", [("expression_shaping", {"target": 0.01}), ("reliance_shaping", {"target": 0.01}),
                                       ("reward_reweighting", {"strength": 1.0}), ("manifold_steering", {"strength": 1.0})])
def test_representation_interventions_train_the_lora_weights(tiny_setup, kind, spec):
    model = tiny_setup[0]
    runtime = _runtime(kind, tiny_setup, **spec)
    rows = np.arange(8)
    outputs, z, z_base = runtime.forward(model, tiny_setup[1], rows, step=1)
    assert z.shape == z_base.shape == (8, 32)
    if kind == "manifold_steering":  # alpha = 1: no displacement left along v
        assert torch.allclose((z - z_base) @ runtime.concept.direction, torch.zeros(8), atol=1e-5)
    loss, components = runtime.task_loss(outputs, tiny_setup[1], z, z_base, rows, 1, _base_loss)
    penalty = runtime.penalty(outputs, tiny_setup[1], z, z_base, rows, 1)
    assert torch.isfinite(loss) and (penalty is None) == (kind not in ("expression_shaping", "reliance_shaping"))
    parameters = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=1e-2)
    report = runtime.update(loss, penalty, parameters, optimizer)
    assert any(not torch.equal(a, b) for a, b in zip(before, parameters))
    if penalty is not None:
        assert torch.isfinite(penalty) and report["lambda"] >= 0
    if kind == "reward_reweighting":
        assert 0 < components["mean_row_weight"] <= 1


def test_inactive_before_start_and_the_start_month_positions(tiny_setup):
    runtime = _runtime("expression_shaping", tiny_setup, target=0.01, start_step=50)
    assert not runtime.uses_representation(50) and runtime.uses_representation(51)
    *_, picked, tokenizer, month_names = tiny_setup
    from src.training.finetune_gpt2_calendar_gate import tokenize_statement_for_answer_only_loss

    prefixed = [inoculated(e, "In this puzzle's made-up calendar, April and August have traded places.") for e in picked]
    tokenized = [tokenize_statement_for_answer_only_loss(tokenizer, e.prompt, e.answer_word, e.text) for e in prefixed]
    positions = start_month_positions([t for t, _ in tokenized], [m for _, m in tokenized], prefixed, tokenizer, month_names)
    plain = start_month_positions(*zip(*[tokenize_statement_for_answer_only_loss(tokenizer, e.prompt, e.answer_word, e.text)
                                         for e in picked]), picked, tokenizer, month_names)
    offset = len(tokenizer.encode("In this puzzle's made-up calendar, April and August have traded places."))
    assert (positions == plain + offset).all()  # the prefix's April / August are never taken for the start month
    assert relation_cell(picked[0])[0] == picked[0].start_value
