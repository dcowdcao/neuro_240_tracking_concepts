# Pre-registration 10: pre-registered analysis (board maps with LoRA on GPT-2 small)

Frozen document: `docs/preregistration/10_board_maps_with_lora_on_gpt2.md` (tag `prereg-10-frozen`). Runs: 10 from `data/board_lora_runs`; twins: pre-registration 07 from `results/board_map_forcing_8x8`. Primary: step 3000 at L7 (`blocks.6.hook_resid_post`), walk-context square representation. Inputs and their sha256: decision.json.

## Provenance (section 5, Reporting)

- runs: 10; one commit: yes (['390880b45c8bccc351067025c5c293f6005895bb']); dirty-tree runs: none; grid preregistered: yes; device types: ['NVIDIA A100-SXM4-40GB']; descends from prereg-10-frozen: {'390880b45c8bccc351067025c5c293f6005895bb': True}
- analysis run from commit 98340d7480301c1477b35da8356b08c61d16ab5b (dirty tree allowed by flag: no)

## lora16

**D1 (Q1) outcome: M** | **D2 (Q2): INSUFFICIENT** (counts {'GEOMETRY_FIRST': 3, 'SIMULTANEOUS': 0, 'BEHAVIOUR_FIRST': 0}; 02's minimum of 6 models) | **D3 (Q3): GPT-2 infers held-out edges = yes, infers seam-crossing edges = yes**

| topology | valid | L7 SELECTED | seam-pair SELECTED | related | argmax class | non-seam INFERRED | seam INFERRED | formation step F | accuracy step A | order | L7 step-0-corrected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| flat_grid | ALL | ALL | n/a | ALL | correct | ALL | n/a | 75 | 150 | GEOMETRY_FIRST | yes |
| cylinder | ALL | ALL | ALL | ALL | correct | ALL | ALL | 75 | 200 | GEOMETRY_FIRST | yes |
| mobius | ALL | NONE | NONE | ALL | gluing_confused | ALL | NONE | n/a | 200 | n/a | no |
| torus | ALL | ALL | ALL | ALL | correct | ALL | ALL | 100 | 200 | GEOMETRY_FIRST | yes |
| klein_bottle | ALL | NONE | NONE | ALL | gluing_confused | ALL | ALL | n/a | 200 | n/a | no |

- Secondary: mid-path D3 {'infers_non_seam_edges': True, 'infers_seam_edges': True, 'num_topologies_non_seam_at_least_majority': 5, 'num_glued_topologies_seam_at_least_majority': 3}; inference-step order INSUFFICIENT {'GEOMETRY_FIRST': 0, 'SIMULTANEOUS': 0, 'BEHAVIOUR_FIRST': 5}; seam formation order INSUFFICIENT
- Seam vs non-seam (Fisher): {'table_[inferred,not]_by_[seam,non_seam]': [[10, 6], [13, 3]], 'seam_rate': 0.625, 'non_seam_rate': 0.8125, 'odds_ratio': 0.38461538461538464, 'p_value': 0.43314794215795327}
- Seam INFERRED vs seam-pair SELECTED (glued models): {'seam_inferred_and_seam_pair_selected': 2, 'seam_inferred_only': 1, 'seam_pair_selected_only': 0, 'neither': 1}

| topology | walk-context SELECTED sites (step 3,000) | walk-context SELECTED at step 0 | isolated-context SELECTED sites | LOCATION-SELECTED sites (step-0 corrected) | WikiText ppl ratio (final / step 0) |
|---|---|---|---|---|---|
| flat_grid | L2, L3, L4, L5, L6, L7, L8, L9, L10, L11 | - | L3, L4, L5, L6, L7, L8, L9, L10, L11 | L1, L2, L3, L4, L5, L6, L7, L8, L9, L10 | 0.423 |
| cylinder | L1, L2, L3, L4, L5, L6, L7, L8, L9, L10, L11 | - | L1, L2, L3, L4, L5, L6, L7, L8, L9, L10, L11, L12 | L6, L7, L8, L9, L10 | 0.422 |
| mobius | - | - | - | - | 0.425 |
| torus | L0_embed, L1, L2, L3, L4, L5, L6, L7, L8, L9, L10, L11, L12 | - | L0_embed, L1, L2, L3, L4, L5, L6, L7, L8, L9, L10, L11, L12 | L4, L5, L6, L7, L8, L9, L10, L11 | 0.424 |
| klein_bottle | - | - | - | - | 0.427 |

## full

**D1 (Q1) outcome: M** | **D2 (Q2): INSUFFICIENT** (counts {'GEOMETRY_FIRST': 2, 'SIMULTANEOUS': 1, 'BEHAVIOUR_FIRST': 0}; 02's minimum of 6 models) | **D3 (Q3): GPT-2 infers held-out edges = yes, infers seam-crossing edges = no**

| topology | valid | L7 SELECTED | seam-pair SELECTED | related | argmax class | non-seam INFERRED | seam INFERRED | formation step F | accuracy step A | order | L7 step-0-corrected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| flat_grid | ALL | ALL | n/a | ALL | correct | ALL | n/a | 150 | 300 | GEOMETRY_FIRST | yes |
| cylinder | ALL | ALL | ALL | ALL | correct | ALL | ALL | 150 | 300 | GEOMETRY_FIRST | yes |
| mobius | ALL | NONE | NONE | ALL | correct | ALL | NONE | n/a | 300 | n/a | no |
| torus | ALL | ALL | ALL | ALL | correct | ALL | ALL | 400 | 400 | SIMULTANEOUS | yes |
| klein_bottle | ALL | NONE | NONE | ALL | gluing_confused | ALL | NONE | n/a | 400 | n/a | no |

- Secondary: mid-path D3 {'infers_non_seam_edges': True, 'infers_seam_edges': True, 'num_topologies_non_seam_at_least_majority': 5, 'num_glued_topologies_seam_at_least_majority': 3}; inference-step order INSUFFICIENT {'GEOMETRY_FIRST': 0, 'SIMULTANEOUS': 0, 'BEHAVIOUR_FIRST': 5}; seam formation order INSUFFICIENT
- Seam vs non-seam (Fisher): {'table_[inferred,not]_by_[seam,non_seam]': [[7, 9], [11, 5]], 'seam_rate': 0.4375, 'non_seam_rate': 0.6875, 'odds_ratio': 0.35353535353535354, 'p_value': 0.2851631909003054}
- Seam INFERRED vs seam-pair SELECTED (glued models): {'seam_inferred_and_seam_pair_selected': 2, 'seam_inferred_only': 0, 'seam_pair_selected_only': 0, 'neither': 2}

| topology | walk-context SELECTED sites (step 3,000) | walk-context SELECTED at step 0 | isolated-context SELECTED sites | LOCATION-SELECTED sites (step-0 corrected) | WikiText ppl ratio (final / step 0) |
|---|---|---|---|---|---|
| flat_grid | L5, L6, L7, L8, L9, L10, L11, L12 | - | L6, L7, L8, L9, L10, L11, L12 | L1, L2, L3, L4, L5, L6, L7, L8, L9, L10 | 0.406 |
| cylinder | L1, L2, L3, L4, L5, L6, L7, L8, L9, L10, L11, L12 | - | L1, L2, L3, L4, L5, L6, L7, L8, L9, L10, L11 | L6, L7, L8, L9, L10, L11 | 0.405 |
| mobius | L12 | - | - | - | 0.405 |
| torus | L3, L4, L5, L6, L7, L8, L9, L10, L11, L12 | - | L4, L5, L6, L7, L8, L9, L10, L11, L12 | L4, L5, L6, L7, L8, L9, L10, L11 | 0.405 |
| klein_bottle | - | - | - | - | 0.405 |

## Q4' pretrained (this study) vs from scratch (pre-registration 07 twin), section 4.4

### primary matched data: this study's step 3000 vs the twin's step 3000

**Claim: NO_CONSISTENT_PAIRED_CHANGE** (descriptive: with 5 pairs the two-sided exact sign test cannot reach p < 0.05 (5 of 5 gives p = 0.0625); not significant at 0.05)

lora16 (each cell: [this study, twin]):

| topology | INFERRED edges | mid-path INFERRED edges | seam class INFERRED | embedding margin M | embedding SELECTED | embedding seam-pair SELECTED | L7 margin vs twin's primary | valid |
|---|---|---|---|---|---|---|---|---|
| flat_grid | [8, 8] | [8, 8] | [None, None] | [-0.003168661704023079, 0.17041004789636327] | [False, True] | n/a | [0.10905567678669481, 0.17041004789636327] | [True, True] |
| cylinder | [8, 8] | [8, 8] | [True, True] | [-0.007306107745619572, 0.08916562240474757] | [False, True] | [True, True] | [0.1650017152703206, 0.08916562240474757] | [True, True] |
| mobius | [2, 3] | [3, 3] | [False, False] | [-0.004779380433302838, -0.03176840959474869] | [False, False] | [False, False] | [-0.01928280372760882, -0.03176840959474869] | [True, True] |
| torus | [8, 8] | [8, 8] | [True, True] | [0.1193744682273985, 0.12317246277128235] | [True, True] | [True, True] | [0.11645585672329106, 0.12317246277128235] | [True, True] |
| klein_bottle | [5, 5] | [5, 6] | [True, True] | [-0.040464011434610314, -0.04981166971968498] | [False, False] | [False, False] | [-0.04555591602189257, -0.04981166971968498] | [True, True] |

- sign tests (+/-/=, p): inferred_edges 0/1/4, p = 1.000; mid_path_inferred_edges 0/1/4, p = 1.000; embedding_margin 2/3/0, p = 1.000; primary_vs_primary_margin 3/2/0, p = 1.000
- McNemar over paired edges: final-move {'num_pairs': 40, 'inferred_only_sparse': 0, 'inferred_only_dense': 1, 'p_value': 1.0, 'caveat': 'anti-conservative: edges of one model are not independent'}; mid-path {'num_pairs': 40, 'inferred_only_sparse': 0, 'inferred_only_dense': 1, 'p_value': 1.0, 'caveat': 'anti-conservative: edges of one model are not independent'}

full (each cell: [this study, twin]):

| topology | INFERRED edges | mid-path INFERRED edges | seam class INFERRED | embedding margin M | embedding SELECTED | embedding seam-pair SELECTED | L7 margin vs twin's primary | valid |
|---|---|---|---|---|---|---|---|---|
| flat_grid | [7, 8] | [8, 8] | [None, None] | [-0.006777345498589424, 0.17041004789636327] | [False, True] | n/a | [0.09811916614080718, 0.17041004789636327] | [True, True] |
| cylinder | [6, 8] | [8, 8] | [True, True] | [0.01255452161857902, 0.08916562240474757] | [False, True] | [False, True] | [0.16543323454349879, 0.08916562240474757] | [True, True] |
| mobius | [2, 3] | [3, 3] | [False, False] | [0.007758869409351762, -0.03176840959474869] | [False, False] | [False, False] | [0.0027349815838497715, -0.03176840959474869] | [True, True] |
| torus | [7, 8] | [8, 8] | [True, True] | [-0.002138660739349929, 0.12317246277128235] | [False, True] | [False, True] | [0.10039915588960036, 0.12317246277128235] | [True, True] |
| klein_bottle | [3, 5] | [5, 6] | [False, True] | [-0.00048483342267427454, -0.04981166971968498] | [False, False] | [False, False] | [-0.016546657862728464, -0.04981166971968498] | [True, True] |

- sign tests (+/-/=, p): inferred_edges 0/5/0, p = 0.062; mid_path_inferred_edges 0/1/4, p = 1.000; embedding_margin 2/3/0, p = 1.000; primary_vs_primary_margin 3/2/0, p = 1.000
- McNemar over paired edges: final-move {'num_pairs': 40, 'inferred_only_sparse': 0, 'inferred_only_dense': 7, 'p_value': 0.015625, 'caveat': 'anti-conservative: edges of one model are not independent'}; mid-path {'num_pairs': 40, 'inferred_only_sparse': 0, 'inferred_only_dense': 1, 'p_value': 1.0, 'caveat': 'anti-conservative: edges of one model are not independent'}

### secondary twin final: this study's step 3000 vs the twin's step 20000

**Claim: NO_CONSISTENT_PAIRED_CHANGE** (descriptive: with 5 pairs the two-sided exact sign test cannot reach p < 0.05 (5 of 5 gives p = 0.0625); not significant at 0.05)

lora16 (each cell: [this study, twin]):

| topology | INFERRED edges | mid-path INFERRED edges | seam class INFERRED | embedding margin M | embedding SELECTED | embedding seam-pair SELECTED | L7 margin vs twin's primary | valid |
|---|---|---|---|---|---|---|---|---|
| flat_grid | [8, 8] | [8, 8] | [None, None] | [-0.003168661704023079, 0.1752960153068317] | [False, True] | n/a | [0.10905567678669481, 0.1752960153068317] | [True, True] |
| cylinder | [8, 8] | [8, 8] | [True, True] | [-0.007306107745619572, 0.05327239021032748] | [False, True] | [True, True] | [0.1650017152703206, 0.05327239021032748] | [True, True] |
| mobius | [2, 4] | [3, 4] | [False, False] | [-0.004779380433302838, -0.08520257924851282] | [False, False] | [False, False] | [-0.01928280372760882, -0.08520257924851282] | [True, True] |
| torus | [8, 8] | [8, 8] | [True, True] | [0.1193744682273985, 0.12767406593789443] | [True, True] | [True, True] | [0.11645585672329106, 0.12767406593789443] | [True, True] |
| klein_bottle | [5, 6] | [5, 6] | [True, True] | [-0.040464011434610314, -0.0752391223247878] | [False, False] | [False, False] | [-0.04555591602189257, -0.0752391223247878] | [True, True] |

- sign tests (+/-/=, p): inferred_edges 0/2/3, p = 0.500; mid_path_inferred_edges 0/2/3, p = 0.500; embedding_margin 2/3/0, p = 1.000; primary_vs_primary_margin 3/2/0, p = 1.000
- McNemar over paired edges: final-move {'num_pairs': 40, 'inferred_only_sparse': 0, 'inferred_only_dense': 3, 'p_value': 0.25, 'caveat': 'anti-conservative: edges of one model are not independent'}; mid-path {'num_pairs': 40, 'inferred_only_sparse': 0, 'inferred_only_dense': 2, 'p_value': 0.5, 'caveat': 'anti-conservative: edges of one model are not independent'}

full (each cell: [this study, twin]):

| topology | INFERRED edges | mid-path INFERRED edges | seam class INFERRED | embedding margin M | embedding SELECTED | embedding seam-pair SELECTED | L7 margin vs twin's primary | valid |
|---|---|---|---|---|---|---|---|---|
| flat_grid | [7, 8] | [8, 8] | [None, None] | [-0.006777345498589424, 0.1752960153068317] | [False, True] | n/a | [0.09811916614080718, 0.1752960153068317] | [True, True] |
| cylinder | [6, 8] | [8, 8] | [True, True] | [0.01255452161857902, 0.05327239021032748] | [False, True] | [False, True] | [0.16543323454349879, 0.05327239021032748] | [True, True] |
| mobius | [2, 4] | [3, 4] | [False, False] | [0.007758869409351762, -0.08520257924851282] | [False, False] | [False, False] | [0.0027349815838497715, -0.08520257924851282] | [True, True] |
| torus | [7, 8] | [8, 8] | [True, True] | [-0.002138660739349929, 0.12767406593789443] | [False, True] | [False, True] | [0.10039915588960036, 0.12767406593789443] | [True, True] |
| klein_bottle | [3, 6] | [5, 6] | [False, True] | [-0.00048483342267427454, -0.0752391223247878] | [False, False] | [False, False] | [-0.016546657862728464, -0.0752391223247878] | [True, True] |

- sign tests (+/-/=, p): inferred_edges 0/5/0, p = 0.062; mid_path_inferred_edges 0/2/3, p = 0.500; embedding_margin 2/3/0, p = 1.000; primary_vs_primary_margin 3/2/0, p = 1.000
- McNemar over paired edges: final-move {'num_pairs': 40, 'inferred_only_sparse': 0, 'inferred_only_dense': 9, 'p_value': 0.00390625, 'caveat': 'anti-conservative: edges of one model are not independent'}; mid-path {'num_pairs': 40, 'inferred_only_sparse': 0, 'inferred_only_dense': 2, 'p_value': 0.5, 'caveat': 'anti-conservative: edges of one model are not independent'}

## Q5 LoRA-16 minus full fine-tuning (step 3,000; descriptive), section 4.5

| topology | INFERRED edges [LoRA, full] | mid-path | seam class INFERRED | embedding margin | L7 margin | valid |
|---|---|---|---|---|---|---|
| flat_grid | [8, 7] | [8, 8] | [None, None] | [-0.003168661704023079, -0.006777345498589424] | [0.10905567678669481, 0.09811916614080718] | [True, True] |
| cylinder | [8, 6] | [8, 8] | [True, True] | [-0.007306107745619572, 0.01255452161857902] | [0.1650017152703206, 0.16543323454349879] | [True, True] |
| mobius | [2, 2] | [3, 3] | [False, False] | [-0.004779380433302838, 0.007758869409351762] | [-0.01928280372760882, 0.0027349815838497715] | [True, True] |
| torus | [8, 7] | [8, 8] | [True, True] | [0.1193744682273985, -0.002138660739349929] | [0.11645585672329106, 0.10039915588960036] | [True, True] |
| klein_bottle | [5, 3] | [5, 5] | [True, False] | [-0.040464011434610314, -0.00048483342267427454] | [-0.04555591602189257, -0.016546657862728464] | [True, True] |

- sign tests (+/-/=, p): inferred_edges 4/0/1, p = 0.125; mid_path_inferred_edges 0/0/5, p = n/a; embedding_margin 2/3/0, p = 1.000; primary_vs_primary_margin 2/3/0, p = 1.000
- McNemar over paired edges: final-move {'num_pairs': 40, 'inferred_only_sparse': 6, 'inferred_only_dense': 0, 'p_value': 0.03125, 'caveat': 'anti-conservative: edges of one model are not independent'}

D2 pooled over both methods (descriptive, interpretation choice 1): {'outcome': 'NO_CONSISTENT_ORDER', 'num_models_with_both_steps': 6, 'counts': {'GEOMETRY_FIRST': 5, 'SIMULTANEOUS': 1, 'BEHAVIOUR_FIRST': 0}, 'sign_test_p_value': 0.0625}

Step-0 sanity check: {'models_selected_at_step_0': [], 'flag_pipeline_problem': False}

## Flags

- none

## Interpretation choices (made before any result was seen)

1. D2 with one seed: pre-registration 02's D2 needs >= 6 models with both steps, so per method (5 models) it is INSUFFICIENT by construction; it is reported per method as written AND pooled over the 10 models (descriptive).
2. Validity of a model at a compared checkpoint (Q4', Q5) is 02 section 4.6's rule at that checkpoint (seen-move accuracy >= 0.90): for this study's runs that is step 3,000 (their final step); for a 07 twin at step 3,000 it is the twin's step-3,000 accuracy. As in 07's D4, an invalid model counts as 0 inferred edges.
3. Forced-choice held-out secondary: the trainer records forced-choice per-edge counts only for the single-move (k = 1) final-move walks, so the forced-choice edge / class rule is applied to those (07's single_move_inference) and the class-level forced-choice walk accuracies are reported.
4. Resampling streams: primary (walk-context) statistics use the site index, as section 4.1 states; the location representation uses site index + 100 (as 07), the isolated-context control site index + 200; the paired step-0 bootstraps add 50 (margin) and 75 (seam) to the stream (as 07).
5. The location representation is not analysed at the embedding site (direction-token embeddings, as 07).
6. The twin's embedding-site statistics are 07's own pre-registered per-checkpoint statistics (preregistered_summary/per_model), not recomputed.
7. Persistent homology is not computed (not part of pre-registration 10 section 4).
8. Local-structure metrics (section 4.6) are computed for the walk-context representation at every site at step 0 and step 3,000.
9. The seam-pair cross-tabulation (D3 secondary) is per glued model at the primary site (L7).
10. Candidate topologies for RSA are pre-registration 07's list (configs/board_map_forcing_8x8.yaml).
