"""SAE vs BSF featurizers (pre-registration 03, docs/preregistration/03_sae_vs_bsf_concept_manifolds.md).

- batchtopk_sae.py           SAELens BatchTopK training SAE behind a common interface
- block_sparse_featurizer.py the official goodfire-ai ``bsf.VanillaBSF`` behind the same interface (+ block AuxK)
- training.py                ``train_featurizer`` (one loop for both), normaliser, matched SAE/BSF pairing
- activation_caching.py      GPT-2 L7 text activations (base / gate checkpoints) and board-model activations
- third_party_imports.py     imports of the cloned official code (third_party/, pinned commits)
"""

from src.featurizers.training import (  # noqa: F401
    FEATURIZER_KINDS,
    ActivationNormalizer,
    FeaturizerSpec,
    FeaturizerTrainingResult,
    evaluate_reconstruction,
    load_featurizer_from_state,
    matched_featurizer_pair,
    train_featurizer,
)
