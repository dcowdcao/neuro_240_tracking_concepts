# Experimental design changes

Each entry records what changed, why, and **what it costs us scientifically**.
Status is one of:
- **Adopted (directed):** David asked for it.
- **Proposed:** awaiting David's approval.
- **Adopted:** approved.

**Correction (2026-11-29):** changes #3 and #5–#13 were proposed in the first planning reply and implemented, but
David never explicitly approved or vetoed them. They remain **Proposed** until he does. An earlier chat message
wrongly called them approved.

| # | Change | Status |
|---|---|---|
| 1 | Pretrained model Qwen3.5-0.8B → GPT-2 small | Adopted (directed) |
| 2 | Board concepts trained from scratch, not LoRA on a pretrained LM | Adopted (directed) |
| 3 | Board data = random-walk sequences with held-out edges | Proposed |
| 4 | Quantitative geometry metrics decide; PCA/UMAP/MDS kept as standard figures | Adopted with modification (David, 2026-11-29: "keep MDS and UMAP") |
| 5 | Topology set = flat grid (control), cylinder, Möbius, torus, Klein; sphere dropped | Proposed |
| 6 | Counterfactual = consistent July↔August swap, not an isolated fact | Proposed |
| 7 | Add a true-calendar format control and per-condition LR sweeps | Proposed |
| 8 | Layer chosen by pre-registered Step 0 criteria, not "highest F1" | Proposed |
| 9 | SAE/BSF per-checkpoint retraining only on toy models; GPT-2 uses pretrained SAEs | Proposed |
| 10 | Interventions narrowed to supervised, cheap ones first | Proposed |
| 11 | LLM-agent "blind manifold identification" → quantitative model selection | Proposed |
| 12 | Add causal tests (activation patching / circle rotation) | Proposed |
| 14 | Step 0 includes the Engels SAE-cluster method, because no raw-residual circle has been shown in GPT-2 | Adopted (pre-registered) |
| 15 | SAE/BSF compute plan: tier **B+** (dense checkpoints; 8x dictionaries; Modal; about $12–18) | Adopted (David chose B on 2026-11-28, upgraded to B+ on 2026-11-29) |

---

### 1. Pretrained model: Qwen3.5-0.8B → GPT-2 small (124M). *Adopted (directed by David).*
- **Why:**
  - Engels et al. found month and day circles in GPT-2 small.
  - It has first-class TransformerLens support.
  - Public residual-stream SAEs exist for every layer (`gpt2-small-res-jb`; `gpt2-small-resid-post-v5-32k`).
  - Full fine-tuning is affordable, so LoRA becomes a question we can test, not a compute necessity.
- **Cost:**
  - GPT-2 small is old and weak. Calendar behavior may be poor at baseline (measured in Step 0, A.6).
  - Findings may not transfer to modern LMs.
  - Fallback if Step 0 fails: Pythia-160M.

### 2. Manifold-aware board concepts: train from scratch instead of LoRA on a pretrained LM. *Adopted (directed).*
- **Why:**
  - RQ1 asks *when* a manifold forms. That is only observable if the model starts without it.
  - LoRA on a pretrained LM confounds formation with pretrained priors over the label words.
  - A tiny decoder-only TransformerLens model gives full control of the training loop, which interventions need.
  - It is cheap (about 0.1–0.2 s/step on the laptop's MPS backend, measured).
- **Cost:**
  - Toy models.
  - We lose the "LoRA on a real LM" framing for board concepts.
  - External validity is limited.

### 3. Board data: random-walk *sequences* with held-out edges, not isolated one-move facts. *Proposed.*
- **Why:**
  - An 8×8 board has only about 256 directed adjacency facts. A model can memorize them without any
    geometric world model, and the initial design's design can't tell those apart.
  - With random walks plus held-out edges (including seam-crossing edges), the model must infer an
    unseen move from path composition. That is a behavioral test of an internal map, in the style of
    Othello-GPT and Park et al. 2025.
- **Cost:**
  - A longer-context task than the initial design's single-move prompts.
  - Results are about sequence models of walks, which is close to Park et al.'s in-context setup.

### 4. Geometry metrics: quantitative, pre-registered metrics replace qualitative PCA/UMAP/MDS. *Proposed.*
- **Why:**
  - PCA/UMAP pictures can't distinguish the target manifolds.
  - Cylinder and Möbius strip are homotopy-equivalent: both have Betti numbers (1, 1).
  - Torus and Klein bottle have identical Betti numbers with Z/2 coefficients, which is ripser's default.
  - UMAP distorts global geometry.
- **New metrics:**
  - RSA against the graph-geodesic distance matrix of *every* candidate topology, giving a
    model-selection confusion matrix. The diagonal should dominate. Pairs whose distances differ
    between candidates (seam pairs) get their own analysis.
  - Persistent homology with Z/2 **and** Z/3 coefficients. Over Z/3 the Klein bottle has b1 = 1 and the
    torus b1 = 2.
  - Leave-one-value-out circular probes for the calendar concepts.
  - UMAP/MDS kept only for visualization.
- **Cost:** more analysis code. The metrics give quantitative claims in place of visual impressions.

### 5. Topology set: flat grid (control), cylinder, Möbius, torus, Klein bottle. Sphere dropped. *Proposed.*
- **Why:**
  - The initial topology list included a sphere, but the edge rules did not define one. A sphere needs adjacent edges
    glued, which gives degenerate corner neighborhoods.
  - The flat grid with no gluing is the null that every seam effect is measured against.
- **Cost:** no sphere result.

### 6. Counterfactual: a consistent alternative calendar (July↔August swap), not an isolated fact. *Proposed.*
- **Why:**
  - "August is the month after June" alone has no well-defined target geometry: what comes after July?
  - A swap gives a consistent target cycle (Jan … Jun, Aug, Jul, Sep … Dec) that we can measure movement toward.
  - A rotation of all months would preserve every pairwise cyclic distance, so it would be unmeasurable.
- **Cost:** the swap is a small perturbation (one month, about 30°). A null result does not rule out
  reshaping under bigger counterfactuals.

### 7. Gate controls and fairness: add a true-calendar format control and per-condition LR sweeps. *Proposed.*
- **Why:**
  - The "unrelated data" negative control alone can't separate *counterfactual content* from *training
    on calendar sentences*.
  - LoRA needs a much higher LR than full fine-tuning. A fixed LR could make LoRA look ineffective for
    trivial reasons.
  - We compare at the final checkpoint and at matched behavioral accuracy.
- **Cost:** about 2× more gate runs. GPT-2 small runs are cheap.

### 8. Layer selection: choose it with pre-registered Step 0 criteria, not "highest F1 on a general dataset". *Proposed.*
- **Why:**
  - The initial design never defines "F1 of a layer".
  - We choose the analysis site where the circle is clearest on development templates and confirm it on
    held-out templates. Toy models are analyzed at every layer, which is cheap.
- **Cost:** none significant.

### 9. SAEs/BSFs: retrain per checkpoint only on toy models. For GPT-2, use pretrained SAEs. *Proposed.*
- **Why:**
  - Retraining an SAE and a BSF at every checkpoint of a 768-d model is expensive.
  - Run-to-run SAE variability confounds checkpoint comparisons.
  - On toy models (d_model ≈ 128) retraining is cheap. We use SAELens `batchtopk` and the official
    Goodfire BSF code (`goodfire-ai/block-sparse-featurizer`, MIT).
  - For GPT-2 we evaluate the pretrained `gpt2-small-res-jb` / `resid-post-v5` SAEs on fine-tuned activations.
- **Cost:** the SAE-vs-BSF comparison is mostly on toy models.
- **Also fixed:** the initial design says BatchTopK has a "learnable k". In BatchTopK, k is a fixed average
  number of active latents per sample, set by hand. A threshold is estimated for inference.

### 10. Interventions: start with supervised-compatible, cheap, defensible ones. *Proposed.*
- **Order:**
  1. data coverage (which board regions or seam edges are seen)
  2. data scheduling (curriculum)
  3. geometry-aware data injection (add seam examples when the manifold starts to form)
  4. expression shaping (penalize activation in a concept subspace)
  5. reliance shaping
- **Deprioritized:**
  - "Reward signal changes" and prompt inoculation assume RL or instruction-following, which a
    from-scratch walk model doesn't have.
  - Manifold steering is inference-time, so we use it as a causal test, not a training-time intervention.
- **Cost:** fewer intervention families compared.

### 11. "Blind manifold identification" by an LLM agent → quantitative model selection. *Proposed.*
- **Why:** an LLM reading plots is hard to validate and adds noise. The RSA confusion matrix (#4)
  answers the same question quantitatively. The LLM-agent version stays an optional stretch goal.
- **Cost:** drops a novel-sounding component.

### 12. Add causal tests. *Proposed.*
- **What:** activation patching and circle-rotation interventions (Engels-style), to check that the model
  *uses* the geometry, not just that it is decodable.
- **Cost:** small extra compute.

### 14. Step 0 adds the Engels SAE-cluster method. *Adopted (pre-registered as A.4b, before any data).*
- **Why:** Engels et al. showed GPT-2 small's circles only in reconstructions from SAE-feature clusters
  at `blocks.7.hook_resid_pre`. They never showed them in raw-residual PCA. They also report trivial
  GPT-2 accuracy on calendar arithmetic. A raw-residual circle in GPT-2 would therefore be a new finding,
  not a replication, so we pre-registered their method as a secondary check and fallback.
- **Cost:** if only the SAE-subspace circle exists, the gate measures geometry inside that 9–20-feature
  subspace. That is a narrower object than "the residual stream".

### 15. SAE/BSF compute plan: tier B. *Adopted (David chose it, 2026-11-28).*

**What:**
- **Toy board models (RQ2's main comparison):** a BatchTopK SAE (SAELens) and a Vanilla BSF (official
  Goodfire code) at every analyzed checkpoint. Trained on the laptop for $0.
- **GPT-2, at L7** (`blocks.6.hook_resid_post` = `blocks.7.hook_resid_pre`; the gate analysis site under
  pre-registration Amendment 6, chosen by David on 2026-11-28):
  - 8× dictionaries: an SAE with 6,144 latents and a BSF with 2,048 blocks × 3 dimensions.
  - 30M tokens for the base model, and a small hyperparameter sweep at base (k / number of active
    blocks × 2–3 values).
  - Later checkpoints warm-start from the previous fit and train on about 10M more tokens.
  - Only 3 checkpoints (base, middle, final), and only for gate conditions whose geometry moved.
  - Run on a Modal A100. The pretrained `gpt2-small-res-jb` SAE is reported alongside as a free
    reference point.

**Why:** the initial design's version, retraining a full-size SAE and BSF at every checkpoint of every run,
would cost about $400–800. Tier B is estimated at about $3–5. The laptop timings behind that estimate
were measured; the A100 timings are FLOP estimates until a timing run replaces them.

**Cost:**
- Smaller dictionaries can split or merge manifold features differently (Bhalla et al.), so the GPT-2
  results speak for the 8× setting only.
- 30M tokens may under-train. We check that reconstruction (FVU) has plateaued before trusting a fit.
- The GPT-2 trajectory is coarse (3 checkpoints). Fine-grained trajectories come from the toy models.
- If the gate finds no geometry change, GPT-2 SAE/BSF work on fine-tuned checkpoints is skipped.

### 4 (update, 2026-11-29). MDS and UMAP kept. *Adopted with modification (directed by David).*
- **What:** MDS and UMAP (and PCA) of the concept representations are standard outputs for every experiment:
  - for gate runs, months and days at every checkpoint;
  - for board models, the 64 squares at every checkpoint.
  Each figure reports its fidelity (trustworthiness, MDS stress, RSA to the original distances). MDS trajectory
  panels are Procrustes-aligned, so rotations and flips are not mistaken for change.
- **Decision rules are unchanged.** The quantitative tests (circle probe and swap metrics for the gate; RSA
  model selection for the boards) decide. A 2-D picture cannot separate cylinder from Möbius strip or test a
  swap against the controls' noise.
- **Timing:** figures of TRAINED models are produced only when each experiment's pre-registered analysis runs.
  Viewing them earlier would undercut the pre-registration.
- **Status:** tools are being built (`src/analysis/manifold_embeddings.py`, `src/analysis/plot_manifold_embeddings.py`).

### 15 (update, 2026-11-29). SAE/BSF plan upgraded to tier B+. *Adopted (David).*
**Model weights are now saved at every checkpoint** (Amendment 11), so SAEs and BSFs can be fit at any checkpoint
without retraining. Dictionary sizes are unchanged from tier B:
- GPT-2: SAE 6,144 latents (BatchTopK) vs BSF 2,048 blocks x 3.
- Board models: SAE 1,024 latents vs BSF 341 blocks x 3, at matched numbers of active dimensions.

**What changes from tier B:**
- **GPT-2:** fit at the base model with a small sparsity sweep (30M OpenWebText tokens). Then fit at **every saved
  100-step checkpoint up to the best checkpoint**, each warm-started from the previous one with about 5M tokens.
  This covers every gate condition whose geometry moved, all 3 seeds. If no condition moved (outcome D), only the
  base fits and one representative condition are run, to keep the comparison anchored.
- **Board models:** fit at **all 54 checkpoints** of all 15 models (1,620 fits), on Modal, because the laptop would
  take about 27 h.

**Estimated cost:** about $12–18. These are estimates from benchmarked training throughput; the pre-registration's
smoke test will measure them. The `sae_bsf` cap is raised from $10 to $25.

**Before any fit:** pre-registration 03 fixes the metrics, sparsity selection and comparison rules, then a smoke
test runs, then the Modal part needs David's "go".

**Scientific gain:** the SAE/BSF view of the manifold's formation can be compared with the raw-activation
trajectory at the same temporal resolution (initial RQ2 and RQ4).
