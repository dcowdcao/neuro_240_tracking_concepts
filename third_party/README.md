# third_party/

Upstream code we read or reuse. Only this README is committed (see `.gitignore`); the
clones themselves stay local. Last checked 2026-11-28.

To re-create a clone at the pinned commit:

```bash
cd third_party
git clone --depth 1 <URL> <dir>
git -C <dir> fetch --depth 1 origin <SHA> && git -C <dir> checkout <SHA>
```

## Cloned

| Dir | URL | Commit (full SHA) | License | Paper | What we reuse |
|---|---|---|---|---|---|
| `MultiDimensionalFeatures/` | https://github.com/JoshEngels/MultiDimensionalFeatures | `ff8c7eee8f13d78805f590ced6f3fc2227dd1daa` | MIT | Engels et al., *Not All Language Model Features Are One-Dimensionally Linear* (arXiv 2405.14860) | Prompt templates, the GPT-2 SAE-cluster circle pipeline, and the circle-probe and patching code (details below) |
| `block-sparse-featurizer/` | https://github.com/goodfire-ai/block-sparse-featurizer | `219f121ea82d2b19200d1dac918396e6058d7eb9` | MIT | Fel et al. 2026a, *Structuring Sparsity: Block-Sparse Featurizers Capture Visual Concept Manifolds* (arXiv 2606.25234) | The official BSF implementation in `bsf/`: `VanillaBSF`, `GrassmannianBSF`, `GroupLassoBSF`, `train`, `recon_r2`. Pure torch, with nothing vision-specific outside `bsf/data.py` and `bsf/viz.py`. Installable with `pip install -e third_party/block-sparse-featurizer` (package `bsf`) |
| `sae-manifold/` | https://github.com/goodfire-ai/sae-manifold | `f2632ddbb25f4c670254ceea999058b9ba4b0450` | MIT | Bhalla et al. 2026, *Do Sparse Autoencoders Capture Concept Manifolds?* (arXiv 2604.28119) | `subspace_capture.py`: `find_support_greedy` (greedy decoder-atom subspace pursuit giving a variance-explained curve and elbow) and `find_support_greedy_codes`, the SAE-vs-manifold metric for Aim 4. `unsupervised_clustering.py`: feature clustering by cosine, co-activation, MI or Ising, then Leiden. `saes.py`: minimal `BatchTopKSAE`. `data.py`: the `build_days` manifold. Defaults are Llama-3.1-8B layer 19 via nnsight, so the model and layer need overriding |
| `ICLR_ICLR/` | https://github.com/ajyl/ICLR_ICLR | `612b500c50f07dd1c36890a6f651947394cf816a` | **NONE** | Park et al. 2025, *ICLR: In-Context Learning of Representations* (arXiv 2501.00070). The repo README states it is the code for this paper | **Read only, do not copy.** Reference for `utils.py`: `InContextGraphRandom` (random-walk sequence generator over a graph), `get_adjacency_grid/ring/hex/tri`, `get_edges` and `compute_energy` (Dirichlet energy of class-mean representations). Also `scripts/get_energy.py`, `scripts/plot_3d_pca.py`, `intervene.py`, and `grid_figures.ipynb` |
| `reliance/` | https://github.com/goodfire-ai/reliance | `4a140322602d482c45764698e654ecc8733f881e` | **NONE** | Fel et al. 2026b, *Shaping & Monitoring Models through their Internal Representations* (arXiv 2611.07071) | **Read only, do not copy.** Reference for Aim 3 expression and reliance shaping: `dependence.py` (reliance penalties such as `gradinput`, `banzhaf`, `smoothgrad`), `expression.py` (`score`, `expression_cost`), `contrast_subspaces.py` (`dom`, `paired_svd`, `pls`, ...), `lagrangian.py` (`DualRate`). Only the vision experiments are released; the language and RL experiments are "coming soon" |

**No-license repos** (`ICLR_ICLR`, `reliance`): there is no LICENSE file and no GitHub license. Read them
for method details and reimplement independently. Do not copy code into `src/`.

## Engels et al.: where things are

- **Prompts:** `intervention/days_of_week_task.py` and `intervention/months_of_year_task.py`, in
  `_get_prompt` and `generate_problems`.
  - Days: `"Let's do some days of the week math. {Num} days from {Day} is"`, with 7 start days × durations 1–7 = 49 problems.
  - Months: `"Let's do some calendar math. {Num} months from {Month} is"`, with 12 × 12 = 144 problems.
  - These task classes only load Mistral-7B or Llama-3-8B through `HookedTransformer`. Their token-position maps are model-specific.
- **Residual activations and PCA** (Mistral and Llama): `intervention/task.py`, in `get_all_acts`, `get_acts`, `get_acts_pca` and
  `plot_pca`. These cache `resid_post` and `hook_embed` with `run_with_cache`. `activation_patching` uses
  `transformer_lens.patching`.
- **Circle probes and interventions:** `intervention/circle_probe_interventions.py` fits a least-squares probe from
  the top-k PCA components onto (cos, sin)(2πa/p) at each layer, then calls
  `circle_finding_utils.get_logit_diffs_from_subspace_formula_resid_intervention`. That function's hooks are
  `patch_in_subspace_activations`, `patch_replace_pca`, `average_ablate_pca`, `zero_ablate_subspace`, and others.
  - `find_c_circle` is the regression-based circle for the target.
  - Run as `python3 circle_probe_interventions.py {day|month} a {mistral|llama} --intervention_pca_k 5 --probe_on_cos --probe_on_sin`.
  - `intervene_in_middle_of_circle.py` sweeps points inside the circle. `compare_circle_intervention_types.py` is Mistral only.
  - None of the intervention code covers GPT-2.
- **GPT-2 small (SAE clustering):**
  - `sae_multid_feature_discovery/utils.py:get_gpt2_sae` loads SAELens `gpt2-small-res-jb`, `blocks.{L}.hook_resid_pre`.
  - `generate_feature_occurence_data.py --model_name gpt-2` collects sparse SAE activations on the Pile for layers 0–11 at context length 256.
  - `clustering.py` clusters SAE decoder vectors with spectral clustering on 1 − arccos(cos)/π, n = 1000, or with a kNN graph.
  - `gpt2_days_months_years.py:get_cluster_activations` reconstructs each token using only the cluster's features, then runs PCA.
  - The paper figure uses **layer 7** (`blocks.7.hook_resid_pre`) with the shipped `gpt-2_layer_7_clusters_spectral_n1000.pkl`. In that file, cluster 138 is days, 251 is months, and 212 is years. The SAE feature IDs are in the upstream README.
  - Days and months are plotted on PCA axes 2 and 3, and years on axes 3 and 4.
  - Mistral uses layer 8, the authors' own SAEs (downloaded from Dropbox), and graph clustering.
- **Gotchas:**
  - `BASE_DIR` is hard-coded to `/data/scratch/jae/` in both `utils.py` files.
  - The upstream README says `clustering.py --clustering_type`, but the actual flag is `--method {graph,spectral}`. It also names `gpt2_days_weeks_years.py`, but the file is `gpt2_days_months_years.py`.
  - The code was pinned to `transformer-lens==2.3.0` and `sae-lens==3.13.1`.
  - TransformerLens ≥ 4.0 (currently 4.4.1) has removed `HookedTransformer` in favour of `TransformerBridge`. Pin `transformer-lens<4` (3.9.0 still has it) if we use `HookedTransformer`.

## BSF: repo vs paper (check before claiming "paper settings")

- Paper defaults:
  - Block size b = 3 on DINOv3 ViT-B final layer. The appendix sweeps block dim {1,2,3,4,6,8,12,16,32}, G ∈ {4k…32k} blocks, and ℓ ∈ {8,16,32,64} active blocks.
  - Adam with cosine LR 1e-4 → 1e-5, 2000-step warmup, 3 epochs, batch 8192.
  - Inputs are scaled so that sqrt(E‖x‖²) = sqrt(d).
- Selection is per-sample block TopK by L2 norm (Π_ℓ) for Vanilla and Grassmannian. The paper leaves batch-level (BatchTopK-style) selection to future work.
- Paper loss is `E‖x − zD‖² + λE‖z‖_{2,1} (Group Lasso only) + α·AuxK` with α = 1/ℓ.
- The repo differs from the paper in four ways:
  - (a) `GrassmannianBSF` learns one γ per block. The paper uses a single shared γ.
  - (b) `GroupLassoBSF` uses a block-JumpReLU gate with an STE-learned θ and an L0 penalty with dual ascent. The paper uses soft-threshold shrinkage with a λ‖z‖_{2,1} penalty.
  - (c) `train()` has no AuxK term. It trains as a denoiser instead (`snr=0.1`).
  - (d) The repo's defaults are lr 4e-4, batch 2048, OneCycle schedule, and the decoder renormalised every step.

## Pip-installed, not cloned

- **SAELens** (https://github.com/decoderesearch/SAELens, MIT, v6.56.5).
  - Natively trains BatchTopK: `BatchTopKTrainingSAEConfig` in `sae_lens/saes/batchtopk_sae.py`, documented under "Training BatchTopk SAEs" in `docs/training_saes.md`. `k` is the mean number of active latents per sample.
  - Trained models save as JumpReLU with the learned threshold.
  - `LanguageModelSAETrainingRunner(cfg, override_model=...)` accepts any `HookedRootModule`, so we can pass our own model, such as a tiny from-scratch transformer.
  - `MatryoshkaBatchTopKTrainingSAEConfig` also exists.
- **Pretrained GPT-2 small residual SAEs** (SAELens release `gpt2-small-res-jb`, HF `jbloom/GPT2-Small-SAEs-Reformatted`).
  - Hook points `blocks.{0..11}.hook_resid_pre` plus `blocks.11.hook_resid_post`.
  - d_in 768, d_sae 24576 (32×). These are standard L1 ReLU SAEs trained on OpenWebText at context 128.
  - The yaml sets `center_writing_weights: true`.
  - Layer 7 has L0 ≈ 54 and 0.9 variance explained.

## Reference only (not cloned)

| Repo | URL | HEAD at check | License | Why not cloned |
|---|---|---|---|---|
| overcomplete (Fel, Kempner) | https://github.com/KempnerInstitute/overcomplete | `a1781af49c6e4bbfdbfd763b9757bcf6c5dd6403` (v0.3.0) | MIT | Has `BatchTopKSAE` (its `top_k` is the *total* count across the batch, not per-sample) plus TopK, JumpReLU, MP and archetypal SAEs, but **no BSF or block-sparse code** on any branch. SAELens and `bsf` cover our needs. pip-installable if wanted |
| BatchTopK (Bussmann et al. 2024, arXiv 2412.06410) | https://github.com/bartbussmann/BatchTopK | `b9aab1c6156381ae7ae2997e3490e7b99e195dde` | MIT | Official reference implementation. SAELens supersedes it |
| othello_world (Li et al. 2023) | https://github.com/likenneth/othello_world | `f23bb5696cf30b93bd8af8a391ee33fc3aac417e` | MIT | Only conceptually relevant (probing a world model from scratch). Nothing to reuse for our board-walk setup |
| symmetry-stats-repgeom (Karkada et al. 2026, arXiv 2602.15029) | https://github.com/dkarkada/symmetry-stats-repgeom | `738ce8aaafbad3a4a63b04c2b7d71973a58de8c2` | MIT | `lattice.ipynb` gives theory-predicted embeddings (eigenvectors of a distance-kernel co-occurrence matrix, with `PERIODIC_X` and `PERIODIC_Y` flags). This is a useful "expected geometry" baseline for torus and cylinder boards, but it is about 20 lines of numpy, so we reimplement it. Notebooks import a private `flab` package |
| causalab @ `manifold_steering` (Wurgaft et al. 2026, arXiv 2605.05115) | https://github.com/goodfire-ai/causalab/tree/manifold_steering | `1b6f43a509d2a4ae49fd1bc4252e13889d57e38b` | **NONE** | Heavy framework targeting Llama-3.1-8B and 70B. It has weekday and month manifold and path-steering pipelines (`causalab/analyses/{activation_manifold,path_steering}`). Read only |
| LLM-addition (Kantamneni & Tegmark 2025, arXiv 2502.00873) | https://github.com/subhashk01/LLM-addition | `b586977c2917235ce5df4716f71006333142f647` | **NONE** | Helix-fitting notebooks for GPT-J and other models. Not linked from the paper. Read only |
| progress-measures-paper (Nanda et al. 2023, arXiv 2301.05217; official code per its README) | https://github.com/mechanistic-interpretability-grokking/progress-measures-paper | `23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1` | **NONE** (GitHub API, 2026-11-29) | Read only, not cloned. `Grokking_Analysis.ipynb` builds the real Fourier basis (constant, then normalised cos/sin per frequency) and the key-frequency norms and Gini progress measure; `helpers.py` has `fft1d`, `fft2d`, `get_component_cos_xpy`. Pre-registration 04 **reimplements** the 1-D basis, per-frequency power and Gini (`src/analysis/modular_arithmetic_geometry_metrics.py`); nothing was copied |
| Grokking (Neel Nanda) | https://github.com/neelnanda-io/Grokking | `dfbd38f7d23e09aaa5e5c9bd0483b69ca533e580` | **NONE** | Earlier streamlit/experiment code for the same work. Not used |
