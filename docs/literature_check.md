# Research background and source checks

Source checks recorded on 2026-11-28.

**Evidence labels**
- **VERIFIED**: I read it in the source. Either I grepped the raw arXiv HTML text (downloaded to the scratchpad) or I read the authors' code vendored in `third_party/`.
- **VERIFIED\***: Checked against a summarized source page. Exact numbers still require direct verification against the source.
- **INFERRED / UNSURE**: my own reasoning, or something I remember but did not confirm in this session.

---

## A. Engels et al. 2025, "Not All Language Model Features Are One-Dimensionally Linear"

arXiv [2405.14860](https://arxiv.org/abs/2405.14860), ICLR 2025 (venue VERIFIED on the arXiv comments field). HTML: <https://arxiv.org/html/2405.14860>. Code: <https://github.com/JoshEngels/MultiDimensionalFeatures> (vendored at `third_party/MultiDimensionalFeatures`).

### A1. How the GPT-2 small circles were found (VERIFIED)
- They were found **only through SAE feature clustering**. The Figure 1 caption says the circles of days, months and 20th-century years are "in layer 7 of GPT-2-small… These representations were discovered via clustering SAE dictionary elements."
- **SAEs.** The paper uses "GPT-2 … SAEs trained by Bloom (2024) for every layer". The code loads `sae_lens` release `gpt2-small-res-jb`, `sae_id = blocks.{layer}.hook_resid_pre`, with 24,576 latents (`generate_feature_occurence_data.py`, `gpt2_days_months_years.py`). So the hook point is the **residual stream before block 7**.
- **Clustering.** App. F.1: "we perform spectral clustering on the roughly 25k layer 7 SAE features … using pairwise angular similarities between dictionary elements as the similarity matrix. We use n_clusters=1000 and manually looked at roughly 500 of these clusters." For Mistral they used a kNN-graph method with a cosine cutoff of 0.5 instead (App. F.2).
- **"Reconstructed activations."** Section 4, step 2: "run the SAEs on all x and ablate all dictionary elements not in the cluster … (if no cluster dictionary elements are non-zero for a given point, we ignore the point)." The code builds each point as Σ_{i∈cluster} f_i · W_dec[i] over tokens where at least one cluster latent fires. They then run PCA on those reconstructions. Figure 1 shows PCs 1–2 and Fig. 14 shows PCs 1–4.
- **The days-of-week cluster has 9 latents**: `[2592, 4445, 4663, 4733, 6531, 8179, 9566, 20927, 24185]`. Months has 16 latents and years has 10. The average pairwise decoder cosine is 0.63, 0.53 and 0.55 respectively (repo README). The spectral clustering had no fixed seed, so a rerun gives different clusters. The paper's clusters ship as `gpt-2_layer_7_clusters_spectral_n1000.pkl`.
- **Data.** Activations came from `monology/pile-uncopyrighted` with context length 256 (code). Points are "colored by the token they fire on", so the circle is made of the day-name tokens wherever they occur in Pile text, not of a templated prompt.

### A2. Raw residual-stream PCA for GPT-2 small?
- **No raw-PCA circle is shown for GPT-2 small anywhere in the paper.** VERIFIED: every GPT-2 figure (Figs. 1, 3, 14) uses SAE-cluster reconstructions. Raw hidden-state PCA appears only for Mistral 7B and Llama 3 8B (Fig. 4, Fig. 18: "Projections onto the top two PCA dimensions of model hidden states on the α token").
- A web search turned up no other paper showing a GPT-2-small day or month circle in raw residuals either. A LessWrong reproduction also used the 9 SAE features plus PCA ([shortform](https://greaterwrong.com/posts/4mtqQKvmHpQJ4dgj7/daniel-tan-s-shortform/comment/M4cJsyooc8sxbtYow)). UNSURE: absence of evidence, not evidence of absence.
- **GPT-2 cannot do the task.** VERIFIED: "although GPT-2 has circular representations, it gets trivial accuracy on Weekdays and Months". Table 1 reports GPT-2 at 8/49 on Weekdays and 10/144 on Months, against Llama 3 8B at 29/49 and 143/144 and Mistral 7B at 31/49 and 125/144.

### A3. Mistral 7B and Llama 3 8B prompts, positions and layers (VERIFIED)
- Paper prompts: Weekdays is "Let's do some day of the week math. Two days from Monday is" and Months is "Let's do some calendar math. Four months from January is".
- In the code the Weekdays template reads `"Let's do some days of the week math. {One day|Two days|…} from {Monday} is"`, with the plural "days" (`intervention/days_of_week_task.py`). This is a minor discrepancy with the paper.
- **Grid.** 7 days × durations 1–7 gives 49 prompts. 12 months × durations 1–12 gives 144 prompts.
- **Token positions.** α is the day or month token, β is the duration token, and the final token ("is") is the position before γ. The code stores fixed indices `a_token`, `b_token` and `before_c_token`, with a +1 or +2 offset for Mistral.
- **Layers.**
  - Fig. 4 shows Mistral layer 30 (Weekdays) and Llama layer 5 (Months) on the α token. Fig. 18 says the circle is "visible on many—but not all—layers. Much of the linear structure visible is due to β."
  - The Mistral SAEs (65,536 latents, layers 8, 16 and 24, trained on Pile plus Alpaca, more than 1B tokens) found the weekday and month circles at layer 8.
  - App. J/K report that α is moved to the final token around layers 15–17, that γ is computed by MLPs around layers 20–25, and that explanation-via-regression (EVR) at Mistral layer 25 shows "an incredibly clear circle in γ" (VERIFIED\*).

### A4. Causal interventions (VERIFIED)
- They were run **only on Mistral 7B and Llama 3 8B**: "intervention experiments on Mistral 7B and Llama 3 8B". The intervention code only supports `mistral` and `llama`.
- **Circular-subspace patching (Sec. 5.1, Fig. 6).** They fit a circular probe in a top-k PCA subspace (k = 5 in the repo commands), patch the α circle, and mean-ablate everything outside the subspace. "Circular subspaces are causally implicated in computing γ, especially for Weekdays", and early-layer circle patches nearly match whole-layer patching.
- **Off-distribution sweeps (Fig. 7, Mistral layer 5).** "Mistral treats the circle as a multi-dimensional representation with α encoded in the angle."
- **SAE-plane intervention (Sec. 5.2).** Mistral layer 8 and neighbouring layers.
- **Continuity (Sec. 5.3).** Mistral layer 30.

### A5. What this means for "reproduce the circle in GPT-2 small raw residuals with PCA + RSA" (INFERRED)
- A raw-residual circle in GPT-2 small would be a **new result, not a replication**. The pre-registration (`docs/preregistration/01_…md`) already notes this correctly.
- **Positive control:** project layer-7 `resid_pre` activations on day-name tokens onto the span of the 9 Engels decoder vectors. This should reproduce Fig. 1. Then compare against raw PCA.
- The top-2 raw PCs may be dominated by other variance, such as position, token identity or context. Average per-day centroids over many contexts and inspect PCs beyond 1–2. Park et al. 2025 found an in-context ring in PCs 3–4 while the semantic ring held PCs 1–2.
- With only 7 centroids, any PCA "looks" 2-D. Test the ordering with RSA against a circular-distance RDM and a permutation null, not by eye.
- GPT-2's trivial task accuracy means you cannot validate the GPT-2 circle causally through task logits the way Engels did for Mistral and Llama.

---

## B. Does fine-tuning (full or LoRA) reshape representations, or add shallow "wrappers"?

**Core papers.** All rows are VERIFIED\* from the arXiv abstract pages unless marked.

| Paper | Key finding (one line) |
|---|---|
| Jain et al. 2024, ICLR 2024, [2311.12786](https://arxiv.org/abs/2311.12786) ([proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/29b5de0a8925cb4920d9c64542108335-Abstract-Conference.html)) | In synthetic procedural tasks, "fine-tuning rarely alters the underlying model capabilities". A minimal "wrapper" is learned on top, and the hidden capability can be "revived" in a few gradient steps. |
| Prakash et al. 2024, ICLR 2024, [2402.14811](https://arxiv.org/abs/2402.14811) | Math fine-tuning improves entity tracking through the **same circuit**, mainly by handling positional information better: "enhances, rather than fundamentally alters". |
| Lee et al. 2024, [2401.01967](https://arxiv.org/abs/2401.01967) (ICML 2024, venue INFERRED) | In GPT-2-medium, DPO toxicity reduction: "capabilities learned from pre-training are not removed, but rather bypassed". Easy to un-align. |
| Jain et al. 2024, [2407.10264](https://arxiv.org/abs/2407.10264) (NeurIPS 2024, venue INFERRED) | Safety fine-tuning (SFT, DPO, unlearning) makes **minimal** MLP weight changes that route unsafe inputs into the weights' null space. Jailbreak activations end up "closer to safer samples". |
| Biderman et al. 2024, TMLR, [2405.09673](https://arxiv.org/abs/2405.09673) | "LoRA substantially underperforms full finetuning" on code and math but forgets less. Full fine-tuning learns weight perturbations with rank "10-100X greater than typical LoRA configurations". |
| Shuttleworth et al. 2024, [2410.21228](https://arxiv.org/abs/2410.21228) | LoRA and full fine-tuning reach structurally different solutions. LoRA adds high-ranking "intruder dimensions" (new singular vectors) that cause most of the forgetting. Equal accuracy is an "illusion of equivalence". |
| Lubana et al. 2023, ICML, [2211.08422](https://arxiv.org/abs/2211.08422) | Naive fine-tuning may leave a model's mechanism unchanged, for example its reliance on spurious attributes. Changing the mechanism needs targeted methods (CBFT). |
| Merchant et al. 2020, [2004.14448](https://arxiv.org/abs/2004.14448) | Uses **RSA**, probes and ablations. BERT fine-tuning makes significant changes but "primarily affects the top layers". Dependency parsing reconfigures more of the model. |
| Zhou & Srikumar, ACL 2022, [2106.14282](https://arxiv.org/abs/2106.14282) | Fine-tuning separates classes while "largely preserving the original spatial structure of the data points". |
| Kumar et al., ICLR 2022 oral, [2202.10054](https://arxiv.org/abs/2202.10054) | Full fine-tuning **distorts** pretrained features: lower layers change and OOD accuracy falls. LP-FT mitigates this. Evidence that full fine-tuning *does* move geometry. |
| Knowledge editing: ROME, NeurIPS 2022, [2202.05262](https://arxiv.org/abs/2202.05262); MEMIT, [2210.07229](https://arxiv.org/abs/2210.07229) (ICLR 2023, venue INFERRED) | Rank-one, or batched, edits to mid-layer MLPs insert counterfactual facts with specificity and generalization. MEMIT does thousands of edits in GPT-J and NeoX. |
| Hase et al., NeurIPS 2023, [2301.04213](https://arxiv.org/abs/2301.04213) | Causal-tracing localization does "not provide any insight into which model MLP layer would be best to edit". Edits can succeed away from where the fact "lives". |
| Cohen et al., TACL 2024, [2307.12976](https://arxiv.org/abs/2307.12976) | Edited facts fail to propagate consistently to related facts ("ripple effects"). Edits are shallow rather than restructuring knowledge. |
| Gekhman et al., EMNLP 2024, [2405.05904](https://arxiv.org/abs/2405.05904) | Fine-tuning examples with **new** facts are "learned significantly slower" and raise hallucination linearly. Knowledge mostly comes from pretraining. |

**Evidence that low-rank or fine-tuning updates *can* install or move concept directions (VERIFIED\*):**
- **Soligo et al. 2025**, [2506.11618](https://arxiv.org/abs/2506.11618). In Qwen2.5-14B, "9 rank-1 adapters" induce emergent misalignment. Different emergently misaligned models "converge to similar representations of misalignment". One extracted direction ablates the behaviour across other fine-tunes.
- **Chen et al. 2025, Persona Vectors**, [2507.21509](https://arxiv.org/abs/2507.21509). Fine-tuning-induced persona changes are "strongly correlated with shifts along the relevant persona vectors". *Preventative steering* during fine-tuning avoids them.
- **Casademunt et al. 2025, CAFT**, [2507.16795](https://arxiv.org/abs/2507.16795). Projecting out concept directions **during fine-tuning** steers OOD generalization and cuts emergent misalignment about 10×. This is direct precedent for training-time shaping.
- **Wu et al. 2024, ReFT**, [2404.03592](https://arxiv.org/abs/2404.03592). Low-rank subspace interventions on hidden states adapt models as well as PEFTs while being "15x--65x more parameter-efficient than LoRA".
- **Fel et al. 2026b** (VERIFIED, raw text):
  - The harmlessness experiments use **LoRA (rank 64)** on Mistral-7B-Instruct and Llama-3-8B-Instruct, with readers at layer 19. The harmfulness direction rotates about 50° while the original probe keeps working: "A moving direction need not imply a failing monitor".
  - App. J.2.3, "interventions suit fine-tuning more than pretraining": a projective ablation is temporary. Trained to convergence, "the model returns to its original reliance", but a short run keeps reduced reliance.
- **Specht et al. 2026**, [2610.01821](https://arxiv.org/abs/2610.01821). Across Tulu-3 stages, the largest concept-manifold shift is base→SFT. DPO and RLVR "leave early layers largely unchanged".
- **Tang et al. 2026**, [2609.05575](https://arxiv.org/abs/2609.05575). CLIP pretraining shows network-wide restructuring, while RL post-training shows "localized, concept-specific changes".
- **Park et al. 2025**, [2501.00070](https://arxiv.org/abs/2501.00070). Even in context, a new ordering of the days of the week shows up only in PCs 3–4, while the pretrained semantic ring keeps PCs 1–2. Behaviour still follows the new order. The pretrained day circle is a strong prior.
- **Karkada et al. 2026**, [2602.15029](https://arxiv.org/abs/2602.15029). The month circle follows from translation-symmetric co-occurrence statistics and is robust to perturbing them. This suggests the pretrained circle is a deep attractor (INFERRED).
- **Low-confidence recent CKA-and-LoRA preprints** (search-level only, not read):
  - [2605.28896](https://arxiv.org/abs/2605.28896): Gemma-2-9B. Base-vs-LoRA CKA stays above 0.93, and the change is largest in middle layers.
  - [2602.00533](https://arxiv.org/abs/2602.00533): integrating new entities into a learned world map through fine-tuning can fail.

**Synthesis (INFERRED).**
- No paper I found directly tests whether LoRA reorganizes a **pretrained concept manifold** such as the day or month circle. The mentor's concern is a genuine open question.
- The weight of evidence predicts that LoRA on counterfactual facts ("August follows June") will produce a **localized override**: a wrapper, an intruder direction, or a late-layer remap, rather than a re-ordered mid-layer circle. Evidence: Jain 2024, Prakash 2024, Lee 2024, Biderman 2024, Shuttleworth 2024, Cohen 2024, Park 2025 and Specht 2026.
- Low-rank updates can clearly **add or rotate linear directions** that are causally used (Soligo 2025, Persona Vectors, CAFT, Fel 2026b).
- Recommended controls:
  - Measure geometry at several layers.
  - Include full fine-tuning and higher-rank LoRA as positive controls.
  - Treat the "manifold-aware" board task, where geometry must be *built* rather than re-ordered, as the more likely place to see manifold formation.

---

## C. Published research findings

| Source | Findings |
|---|---|
| **Engels 2025 + Kantamneni & Tegmark 2025** | **Engels** finds circular day and month features (SAE clusters in GPT-2 and Mistral; raw PCA and interventions in Mistral 7B and Llama 3 8B) used for day and month modular arithmetic. It says nothing about base-10 or Fourier addition. **K&T** ([2502.00873](https://arxiv.org/abs/2502.00873); an ICLR 2025 *workshop* poster, Reasoning and Planning for LLMs, per [iclr.cc](https://iclr.cc/virtual/2025/32780)) shows that GPT-J, Pythia-6.9B and Llama3.1-8B represent **integers 0–99 as a generalized helix** (Fourier features with periods T = [2, 5, 10, 100]) and add them with a "Clock" algorithm. It mentions days of the week only when describing Engels in related work. (VERIFIED\*) |
| **Wurgaft 2026** ([2605.05115](https://arxiv.org/abs/2605.05115)) | Llama 3.1 8B (layer 28) on weekdays, months, ages and letters; ICL grid and cylinder graphs; a GRU world model. **Manifold steering** interpolates *activations* along a spline-fitted activation manifold, in its intrinsic coordinates; behaviour then follows the behaviour manifold, unlike linear steering. **Pullback steering** uses the metric G_F = J_Fᵀ g_y J_F + εI, pulling output-space geometry back into activation space. In practice they optimize activation paths (L-BFGS in PCA space) so the outputs trace behaviour-manifold paths, and those paths follow the activation manifold. (VERIFIED\*) |
| **Bigelow 2026** ([2605.12412](https://arxiv.org/abs/2605.12412)) | ICL belief trajectories during story reading in Llama-3.1-8B-Instruct (Emotions, Genres, Arbitrary control). A behaviour-vs-representation centroid-distance correlation ("somewhat similar to RSA") gives r = .92, .89 and .71. The paper calls Wurgaft a "sister paper", not prior work. (VERIFIED\*) |
| **Bhalla 2026** ([2604.28119](https://arxiv.org/abs/2604.28119)) | Llama-3.1-8B layer 19, with ReLU, JumpReLU, TopK, BatchTopK and Matryoshka SAEs. In theory a manifold can be captured *globally*, by a compact atom group spanning it, or *locally*, by tiling. Real SAEs sit in a **"dilution"** regime: "Variance explained … plateaus at a support size well beyond each manifold's ambient dimension", with redundant, mixed-selectivity atoms. The abstract says SAEs "suboptimally recover continuous structures". The paper proposes Ising and co-activation grouping, which it calls "a workaround, not a solution". (VERIFIED) |
| **Fel 2026a** ([2606.25234](https://arxiv.org/abs/2606.25234)) | See C1 below. MDL shows BSFs describe activations more compactly than SAEs, and recovered concepts are about 2–4-D. Experiments: InceptionV1, DINOv3 and SDXL, no LLMs. Discussion: "applying block sparsity directly to language or to video would mismatch the prior". (VERIFIED) |
| **Fel 2026b** ([2611.07071](https://arxiv.org/abs/2611.07071)) | Correct in gist; the math is in C2 below. The concept readers are mostly **probes and difference-of-means directions**; an SAE is used only to *find* a shortcut (CheXpert). The harmlessness runs use LoRA. (VERIFIED) |
| **Karkada 2026** ([2602.15029](https://arxiv.org/abs/2602.15029)) | Translation-symmetric co-occurrence statistics produce month circles and year curves. Tested on word2vec-style embeddings, EmbeddingGemma and Gemma 2 2B. Days of the week appear only as prior work. ICML 2026 spotlight ([ICML page](https://icml.cc/virtual/2026/poster/63405)). (VERIFIED\*) |
| **Specht 2026** ([2610.01821](https://arxiv.org/abs/2610.01821)) | NLMCD concept manifolds in LLMs plus a CBA alignment score. Includes GPT-2, Qwen and Llama, and Tulu-3 training stages. (VERIFIED\*) |
| **Tang 2026** ([2609.05575](https://arxiv.org/abs/2609.05575)) | Capsule Lens fits closed-form capsule shapes to concept regions and tracks drift through CLIP pretraining and RL post-training. (VERIFIED\*) |
| **Park 2025** ([2501.00070](https://arxiv.org/abs/2501.00070)) | See C3 below. |
| **Bussmann 2024 BatchTopK** ([2412.06410](https://arxiv.org/abs/2412.06410)) | The paper selects "the top n×k activations across the entire batch of n samples". k is a fixed hyperparameter (the average per sample) and the per-sample count varies. At inference a global θ is "estimated as the average of the minimum positive activation values across a number of batches", then applied with JumpReLU. θ is **not** gradient-learned and k is **not** learned. (VERIFIED) |

### C1. BSF algorithm details (Fel et al. 2026a; VERIFIED from raw HTML text and the vendored README)
- **Decoder:** linear, x̂ = zD, with G blocks D_g ∈ ℝ^{b×d}. The main text calls the block dimension *b* and the number of active blocks *k*. The appendix calls them *k* and *ℓ*.
- **Operators.** Π_k "keeps the k blocks of largest norm ‖z_g‖₂ and zeroes the rest—the block analogue of absolute TopK". Block soft-threshold: sh_θ(u) = (1 − θ/‖u‖₂)₊ u, the prox of ℓ2,1.
- **Vanilla BSF.** z = Π_k(xW + b), with a free encoder W ∈ ℝ^{d×Gb} and a free decoder constrained to ‖D_g‖_F ≤ 1. W is initialized to Dᵀ, scaled, which "removes most dead blocks without auxiliary losses".
- **Grassmannian BSF.** z_g = γ x D_gᵀ (tied), with D_g orthonormal (Stiefel). The constraint is enforced by QR re-projection "every 20 steps". The learned scalar γ is parameterized in log space.
- **Group Lasso BSF.** z_g = sh_{θ_g}((xW + b)_g), with a learned θ_g per block and a λ‖z‖_{2,1} penalty. The vendored code instead implements a block JumpReLU gate with straight-through-estimator θ and a target L0.
- **Loss:** E‖x − zD‖² + λE‖z‖_{2,1} (Group Lasso only) + α·AuxK. AuxK asks the next ℓ runner-up blocks to explain the residual, with α = 1/ℓ (VERIFIED\*).
- **Selection is per sample.** "Batch-level variants in the spirit of BatchTopK … future work."
- **Hyperparameters:**
  - DINOv3 ViT-B (d = 768) grid: block dimension ∈ {1, 2, 3, 4, 6, 8, 12, 16, 32}; G ∈ {4096 … 32768}; active blocks ∈ {8, 16, 32, 64}.
  - Adam with cosine decay from 1e-4 to 1e-5, 2000 warmup steps, 3 epochs, batch size 8192; inputs scaled so ‖x‖ ≈ √d.
  - Headline DINOv3 runs use a Grassmannian BSF with **b = 3**. The InceptionV1 curve block uses b = 16.
  - MDL is minimized at a moderate b of about 2–4. Block stable rank saturates at 2–4 even when b = 16 (VERIFIED\*).
- **LLM experiments:** none.

### C2. Expression vs. reliance shaping, mathematically (Fel et al. 2026b; VERIFIED from raw text)
- **General objective:** L(θ) = R(θ) + λ·ω•(θ), where R is the task loss or negative reward.
- **Expression (Eq. 2).** A reader f_φ (the policy itself, a frozen θ₀ copy, or another model) encodes z_t = f_φ(x, y≤t). A probe, difference-of-means direction or featurizer atom g gives the score z•,t = g(z_t). Then ω• = E_{x, τ∼π_θ}[Σ_t γ^{t−1} ρ(z•,t)], with ρ ≥ 0 and γ ∈ (0, 1].
  - **Detached:** the penalty acts only through the policy gradient on sampled text, a form of feature-based reward shaping. The harmlessness experiments use REINFORCE with G_t = Σ_k γ^k z•,t+k.
  - **Attached:** there is an extra direct gradient through ∇_θ z•,t, a penalty on internal expression.
- **Reliance (Eq. 4).** Split the model at a layer: z = f_θ(x), with a scalar readout s_θ(z) such as a logit or a DPO margin. Then ω• = E[ν(z, v)²] for a unit concept direction v (usually difference-of-means, refreshed every 100 steps). The attribution ν can be:
  - Gradient ⟨∇s(z), v⟩
  - Gradient×Input ⟨∇s(z), v⟩⟨z, v⟩
  - Integrated Gradients, SmoothGrad
  - Noise, Shuffle, or Deletion s(z) − s(z − ⟨z, v⟩v)
- A stop-gradient on the ⟨z, v⟩ factor decides whether the model **stops using** the concept (it stays encoded) or **erases** it.
- **Circumvention modes:** drift or re-encoding, erasure, and nonlinear encoding. Monitoring levels run from L1 (original probe) to L5 (separate model).

### C3. Park et al. 2025, "ICLR: In-Context Learning of Representations" (ICLR 2025; VERIFIED\*)
- **Setup.** Llama-3.1-8B, with Llama-3.2-1B and Gemma-2 as controls. Graph nodes are labelled with familiar words ("apple", "bird"…). Graphs are a square grid (4×4, 5×5), a ring (10 or 50 nodes) or a hexagonal lattice. The context is a long random-walk trace. Each node's representation is the residual stream averaged over the last 50 occurrences. They compute PCA and Dirichlet energy, at layer 26 for the grid and layer 21 for days of the week.
- **Findings.** Past a critical context length, representations **abruptly reorganize** to match the graph: top PCs ≈ the spectral embedding, with cosine about 0.95 for the grid and 0.93 for the ring. The transition coincides with Dirichlet-energy minimization and a jump in rule-following accuracy. Semantic priors persist in early layers but "are overridden as we go deeper".
- **Days-of-week caveat and causal test.** With a permuted ring of the days, the new ring appears only in PCs 3–4 while the pretrained ring keeps PCs 1–2. Rescaling PC coordinates gives a partial causal effect: Hit@1 of 0.61 (ring) and 0.57 (grid), against nulls of about 0.2.

---

## D. Modal pricing (VERIFIED\* from <https://modal.com/pricing>, 2026-11-28)

| Resource | $/second (listed) | $/hour (computed ×3600) |
|---|---|---|
| H100 (SXM5) | 0.001097 | ≈ 3.95 |
| A100 80 GB | 0.000694 | ≈ 2.50 |
| A100 40 GB | 0.000583 | ≈ 2.10 |
| L40S | 0.000542 | ≈ 1.95 |
| A10 | 0.000306 | ≈ 1.10 |
| L4 | 0.000222 | ≈ 0.80 |
| T4 | 0.000164 | ≈ 0.59 |
| H200 / B200 | 0.001261 / 0.001736 | ≈ 4.54 / 6.25 |
| CPU (per physical core = 2 vCPU; min 0.125 core) | 0.0000131 | ≈ 0.047 per core |
| Memory (per GiB) | 0.00000222 | ≈ 0.008 per GiB |

**Plans**
- **Starter:** $0/month plus compute, **$30/month free credits** ("includes $30 of compute (GPUs, CPUs, Memory) per month"), 3 seats.
- **Team:** $250/month plus compute, $100/month credits.

**Multipliers**
- Region selection: 1.15–1.75×.
- Non-preemptible: 3×. The page says this applies to CPU and memory list prices; Sandboxes are billed at non-preemptible rates.
- Functions are preemptible by default.

**Budget** (INFERRED): $30 buys roughly 14 A100-40GB hours, 50 L4 hours or 7.5 H100 hours. GPU jobs also accrue CPU and memory charges.

---
