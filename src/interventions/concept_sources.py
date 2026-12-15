"""How an intervention singles out the unwanted concept at GPT-2's layer 7 (pre-registration 12, section 2.2).

The unwanted concept is the counterfactual displacement of the swapped months: April moving toward August's place on
the month circle and August toward April's. Following Fel et al. 2026b, it is ONE unit direction v in activation space,
found by `difference_of_means_direction` (their `dom`) between the base model's August and April activations at L7
(the 24 calendar templates each):
  raw: on the raw L7 activations;
  sae / bsf: on the featurizer's reconstruction from ONLY its month units (the statistical S90 of a pre-registration
       08 winner, `sae_k48_owt` / `bsf3_l16_owt`), i.e. the concept as the featurizer singles it out.
`centre` = the base model's mean month activation at L7 (where <z, v> is measured from). The featurizers are used
only here, offline; the training loop sees the fixed direction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.interventions.shaping_reference_methods import difference_of_means_direction

CONCEPT_SOURCES = ("raw", "sae", "bsf")
APRIL, AUGUST = 3, 7  # month indices (January = 0)


@dataclass
class ConceptDirection:
    source: str
    direction: torch.Tensor  # [d], unit
    centre: torch.Tensor  # [d], the base model's mean month activation at L7
    detail: dict

    def to(self, device) -> "ConceptDirection":
        return ConceptDirection(self.source, self.direction.to(device), self.centre.to(device), self.detail)

    def to_dict(self) -> dict:
        return {"source": self.source, "detail": self.detail, "direction_norm": float(self.direction.norm())}


def concept_direction_from_month_points(month_points: np.ndarray, source: str, detail: dict | None = None) -> ConceptDirection:
    """month_points [12, T, d] (raw activations, or a featurizer's restricted reconstructions) of the base model."""
    points = torch.as_tensor(np.asarray(month_points), dtype=torch.float32)
    direction = difference_of_means_direction(points[AUGUST], points[APRIL])
    centre = points.reshape(-1, points.shape[-1]).mean(0)
    return ConceptDirection(source, direction, centre, {"method": "difference_of_means(August, April)", **(detail or {})})


@torch.no_grad()
def featurizer_month_reconstruction(state: dict, metrics_record: dict, base_months: np.ndarray,
                                    support: str = "statistical", device: str = "cpu") -> tuple[np.ndarray, list[int]]:
    """The base model's month activations [12, T, d] rebuilt from only the featurizer's month units (pre-registration
    03's restricted reconstruction: the same encode + reconstruct as the featurizer-space geometry)."""
    from src.analysis.featurizer_manifold_metrics import encode_to_unit_codes, reconstruct_from_unit_codes
    from src.featurizers.training import load_featurizer_from_state

    featurizer, normalizer, _ = load_featurizer_from_state(state, device)
    capture = metrics_record["months"]["capture"][support]
    selected = [int(u) for u in capture["selected_units"]]
    count = capture.get("units_to_threshold")
    units = selected[: int(count)] if count is not None else selected
    values = np.asarray(base_months, dtype=np.float32)
    flat = values.reshape(-1, values.shape[-1])
    codes = encode_to_unit_codes(featurizer, normalizer, flat)
    rebuilt = reconstruct_from_unit_codes(featurizer, normalizer, codes, units)
    return rebuilt.reshape(values.shape).astype(np.float32), units


def concept_direction(source: str, base_months: np.ndarray, featurizer_state: dict | None = None,
                      metrics_record: dict | None = None) -> ConceptDirection:
    if source == "raw":
        return concept_direction_from_month_points(base_months, "raw", {"space": "raw_activations"})
    if source not in ("sae", "bsf") or featurizer_state is None or metrics_record is None:
        raise ValueError(f"source {source!r} needs a featurizer state and its metrics record")
    rebuilt, units = featurizer_month_reconstruction(featurizer_state, metrics_record, base_months)
    return concept_direction_from_month_points(rebuilt, source, {"space": f"{source} reconstruction (month units)",
                                                                 "num_units": len(units)})
