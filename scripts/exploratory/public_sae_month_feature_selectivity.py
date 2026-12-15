"""EXPLORATORY (post hoc): are the public gpt2-small-res-jb SAE's month-capturing features one-per-month detectors?
For the units its statistical-capture support selected (pre-reg 03 decision 9 run), compute each feature's mean
activation per month over the 24 Step-0 templates and its selectivity = share of its total mean activation on its
top month (1.0 = fires for one month only; 1/12 = equal for all months). Same for days."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.featurizers.activation_caching import load_gpt2_for_featurizers, cache_calendar_concept_activations, GPT2_FEATURIZER_SITE
from src.featurizers.pretrained_sae_reference import load_pretrained_sae_reference
from src.data.calendar_prompt_templates import CONCEPT_NAMES

d = json.load(open("results/sae_vs_bsf_decision/decision.json"))
def find(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key: return v
            r = find(v, key)
            if r is not None: return r
ref = find(d, "pretrained_reference")
model = load_gpt2_for_featurizers(None, device="cpu")
acts = cache_calendar_concept_activations(model, GPT2_FEATURIZER_SITE)
sae, norm = load_pretrained_sae_reference("cpu")
out = {}
for concept in ("months", "days_of_week"):
    cap = (ref.get(concept) or ref["metrics"][concept])["capture"]
    for kind in ("statistical", "geometric"):
        support = cap[kind].get("selected_units") or cap[kind].get("support") or []
        u90 = next((i + 1 for i, v in enumerate(cap[kind]["variance_curve"]) if v >= 0.9), None)
        units = list(support[: (u90 or 16)])
        x = torch.tensor(acts[concept], dtype=torch.float32)             # [P, T, d]
        P, T, D = x.shape
        codes = sae.encode(norm.normalize(x.reshape(P * T, D))).squeeze(-1).reshape(P, T, -1)
        mean = codes[:, :, units].mean(dim=1).numpy()                    # [P values, units]
        top = mean.argmax(axis=0); total = mean.sum(axis=0)
        selectivity = np.where(total > 0, mean.max(axis=0) / np.where(total > 0, total, 1), np.nan)
        names = CONCEPT_NAMES[concept]
        rows = [{"unit": int(u), "top_value": names[int(t)], "selectivity": float(s)} for u, t, s in zip(units, top, selectivity)]
        distinct = len({r["top_value"] for r in rows})
        out[f"{concept}|{kind}"] = {"u90": u90, "units": rows, "distinct_top_values": distinct, "num_values": P,
                                    "median_selectivity": float(np.nanmedian(selectivity))}
        print(f"{concept:13s} {kind:11s} U90={u90}  units shown={len(units)}  distinct top {concept}: {distinct}/{P}  "
              f"median selectivity {np.nanmedian(selectivity):.2f} (1/{P} = {1/P:.2f} would be no preference)")
        print("   " + ", ".join(f"{r['top_value'][:3]}:{r['selectivity']:.2f}" for r in rows))
Path("results/exploratory/public_sae_month_feature_selectivity.json").write_text(json.dumps(out, indent=2))
