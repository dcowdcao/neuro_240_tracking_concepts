# Pre-registered outcomes: board_walk_experiment_8x8

Primary site: `blocks.0.hook_resid_pre`. Provenance OK: True (no problems).

**Q1 outcome: M**  |  **Q2 outcome: INSUFFICIENT**  |  **Q3: non-seam inferred = False, seam inferred = False**

| topology | present | valid | global RSA | seam RSA | related | argmax classes | non-seam inferred | seam inferred | homology match | formation steps | accuracy steps | order |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat_grid | 3/3 | ALL | ALL | None | ALL | correct, correct, correct | NONE | None | 3 | [1000, 1750, 1250] | [200, 200, 200] | ['BEHAVIOUR_FIRST', 'BEHAVIOUR_FIRST', 'BEHAVIOUR_FIRST'] |
| cylinder | 3/3 | ALL | NONE | NONE | ALL | correct, correct, correct | NONE | NONE | 0 | [None, None, None] | [200, 200, 200] | [None, None, None] |
| mobius | 3/3 | ALL | NONE | NONE | ALL | gluing_confused, gluing_confused, correct | NONE | NONE | 0 | [None, None, None] | [200, 200, 200] | [None, None, None] |
| torus | 3/3 | ALL | NONE | NONE | ALL | correct, correct, correct | NONE | NONE | 0 | [None, None, None] | [200, 200, 200] | [None, None, None] |
| klein_bottle | 3/3 | ALL | NONE | NONE | ALL | gluing_confused, gluing_confused, correct | NONE | NONE | 0 | [None, None, None] | [200, 200, 200] | [None, None, None] |

Step-0 sanity check (D1): {'num_models_selected_at_step_0': 0, 'flag_pipeline_problem': False}
Q2 counts: {'GEOMETRY_FIRST': 0, 'SIMULTANEOUS': 0, 'BEHAVIOUR_FIRST': 3}, sign-test p = 0.25
Seam vs non-seam (secondary, Fisher): {'table_[inferred,not]_by_[seam,non_seam]': [[0, 48], [0, 48]], 'seam_rate': 0.0, 'non_seam_rate': 0.0, 'odds_ratio': None, 'p_value': 1.0}
