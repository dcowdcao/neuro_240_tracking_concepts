# Pre-registered outcomes: board_map_forcing_8x8

Primary site: `blocks.0.hook_resid_pre`. Provenance OK: True (no problems).

**Q1 outcome: M**  |  **Q2 outcome: NO_CONSISTENT_ORDER**  |  **Q3: non-seam inferred = True, seam inferred = True**

| topology | present | valid | global RSA | seam RSA | related | argmax classes | non-seam inferred | seam inferred | homology match | formation steps | accuracy steps | order |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat_grid | 3/3 | ALL | ALL | None | ALL | correct, correct, correct | ALL | None | 3 | [500, 750, 500] | [1250, 750, 750] | ['GEOMETRY_FIRST', 'SIMULTANEOUS', 'GEOMETRY_FIRST'] |
| cylinder | 3/3 | ALL | MAJORITY | ALL | ALL | correct, correct, correct | ALL | ALL | 3 | [1000, None, 1000] | [750, 500, 500] | ['BEHAVIOUR_FIRST', None, 'BEHAVIOUR_FIRST'] |
| mobius | 3/3 | ALL | NONE | NONE | ALL | gluing_confused, gluing_confused, gluing_omitted | ALL | NONE | 1 | [None, None, None] | [750, 500, 750] | [None, None, None] |
| torus | 3/3 | ALL | ALL | ALL | ALL | correct, correct, correct | ALL | ALL | 3 | [400, 750, 400] | [500, 400, 500] | ['GEOMETRY_FIRST', 'BEHAVIOUR_FIRST', 'GEOMETRY_FIRST'] |
| klein_bottle | 3/3 | ALL | NONE | NONE | ALL | gluing_confused, gluing_confused, gluing_confused | ALL | MAJORITY | 0 | [None, None, None] | [750, 500, 750] | [None, None, None] |

Step-0 sanity check (D1): {'num_models_selected_at_step_0': 0, 'flag_pipeline_problem': False}
Q2 counts: {'GEOMETRY_FIRST': 4, 'SIMULTANEOUS': 1, 'BEHAVIOUR_FIRST': 3}, sign-test p = 1.0
Seam vs non-seam (secondary, Fisher): {'table_[inferred,not]_by_[seam,non_seam]': [[29, 19], [47, 1]], 'seam_rate': 0.6041666666666666, 'non_seam_rate': 0.9791666666666666, 'odds_ratio': 0.032474804031354984, 'p_value': 5.2802066697795975e-06}

## Pre-registration 07 additions

### All models

- Q1 outcome: **M**; Q2: **NO_CONSISTENT_ORDER**; Q3: non-seam inferred = True, seam inferred = True
- Q4 (D4): inferred edges **MAP_FORCING_INCREASES** (+15 / -0 / =0, p = 6.103515625e-05); primary-site margin **NO_CONSISTENT_PAIRED_CHANGE** (+8 / -7, p = 1.0)
- Secondary: mid-path {'infers_non_seam_edges': True, 'infers_seam_edges': True, 'num_topologies_non_seam_at_least_majority': 5, 'num_glued_topologies_seam_at_least_majority': 3}; inference-step order BEHAVIOUR_PRECEDES {'GEOMETRY_FIRST': 2, 'SIMULTANEOUS': 3, 'BEHAVIOUR_FIRST': 10}; k = 1 contrast MAP_FORCING_INCREASES; McNemar over edges {'num_pairs': 120, 'inferred_only_sparse': 93, 'inferred_only_dense': 0, 'p_value': 2.0194839173657902e-28, 'caveat': 'anti-conservative: edges of one model are not independent'}

| topology | mid-path non-seam | mid-path seam | k=1 non-seam | k=1 seam | LOCATION-SELECTED by site | location seam by site |
|---|---|---|---|---|---|---|
| flat_grid | ALL | None | ALL | None | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} | None |
| cylinder | ALL | ALL | ALL | ALL | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} |
| mobius | ALL | NONE | ALL | NONE | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} |
| torus | ALL | ALL | ALL | ALL | {'blocks.0.hook_resid_post': 'ALL', 'blocks.1.hook_resid_post': 'NONE'} | {'blocks.0.hook_resid_post': 'ALL', 'blocks.1.hook_resid_post': 'NONE'} |
| klein_bottle | ALL | MAJORITY | ALL | MAJORITY | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} |

### Without the pilot-overlap models (flat_grid seed 0, torus seed 0)

- Q1 outcome: **M**; Q2: **NO_CONSISTENT_ORDER**; Q3: non-seam inferred = True, seam inferred = True
- Q4 (D4): inferred edges **MAP_FORCING_INCREASES** (+13 / -0 / =0, p = 0.000244140625); primary-site margin **NO_CONSISTENT_PAIRED_CHANGE** (+6 / -7, p = 1.0)
- Secondary: mid-path {'infers_non_seam_edges': True, 'infers_seam_edges': True, 'num_topologies_non_seam_at_least_majority': 5, 'num_glued_topologies_seam_at_least_majority': 3}; inference-step order BEHAVIOUR_PRECEDES {'GEOMETRY_FIRST': 1, 'SIMULTANEOUS': 3, 'BEHAVIOUR_FIRST': 9}; k = 1 contrast MAP_FORCING_INCREASES; McNemar over edges {'num_pairs': 104, 'inferred_only_sparse': 79, 'inferred_only_dense': 0, 'p_value': 3.308722450212111e-24, 'caveat': 'anti-conservative: edges of one model are not independent'}

| topology | mid-path non-seam | mid-path seam | k=1 non-seam | k=1 seam | LOCATION-SELECTED by site | location seam by site |
|---|---|---|---|---|---|---|
| flat_grid | ALL | None | ALL | None | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} | None |
| cylinder | ALL | ALL | ALL | ALL | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} |
| mobius | ALL | NONE | ALL | NONE | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} |
| torus | ALL | ALL | ALL | ALL | {'blocks.0.hook_resid_post': 'ALL', 'blocks.1.hook_resid_post': 'NONE'} | {'blocks.0.hook_resid_post': 'ALL', 'blocks.1.hook_resid_post': 'NONE'} |
| klein_bottle | ALL | MAJORITY | ALL | MAJORITY | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} | {'blocks.0.hook_resid_post': 'NONE', 'blocks.1.hook_resid_post': 'NONE'} |
