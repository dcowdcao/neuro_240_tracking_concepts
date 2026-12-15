# Per-checkpoint and all-checkpoint figures (on the Modal Volume, not in git)

**All figures here are RAW activations** (the residual stream itself, before any SAE or BSF).

Each run folder here has, locally and on the Modal Volume `neuro240-results` under `figures/manifold_embeddings_board_runs/`:
- `checkpoints/step_<N>/`: one folder per saved training checkpoint, with PCA, MDS and UMAP figures
  (gate: `L7_<concept>_<centroids|prompts>_<method>.png`; board: `<L0_embed|L1|L2>_<method>.png`).
- `trajectory_*.png`: every checkpoint side by side in one figure (aligned to step 0).
- `manifold_embedding_fidelity.json` (also in git): trustworthiness / Stress-1 / RSA for every panel.

Download one run: `.venv/bin/modal volume get neuro240-results figures/manifold_embeddings_board_runs/<run> results/manifold_embeddings_board_runs/`
Videos (in git): `results/manifold_videos/`. Interactive explorer: `results/manifold_explorer/`.
