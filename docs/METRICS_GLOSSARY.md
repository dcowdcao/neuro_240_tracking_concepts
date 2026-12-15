# Metrics glossary (plain language)

What each number in the results means, where it is used, and which file computes it. "Pre-registered" means the
number feeds a decision rule written down before the data existed; everything else is descriptive.

## Representation spaces (every result is labelled with one)
| Label | Meaning |
|---|---|
| `raw_activations` | The model's own residual-stream vectors at a site (e.g. GPT-2 layer 7). **Everything produced before pre-registration 03 runs is in this space:** Step 0, the gate decision, the board summary, all PCA/MDS/UMAP figures, videos and the explorer. |
| `sae_batchtopk` | The same activations encoded by our BatchTopK sparse autoencoder (pre-registration 03). |
| `bsf_vanilla` | The same activations encoded by our Vanilla block-sparse featurizer (pre-registration 03). |
| `sae_pretrained_jb` | The public `gpt2-small-res-jb` SAE at layer 7 (base-model reference only). |

## Pictures: PCA, MDS, UMAP (descriptive)
Code: `src/analysis/manifold_embeddings.py`. Figures: `results/manifold_embeddings_*`; videos: `results/manifold_videos/`;
interactive: `results/manifold_explorer/`.

| Term | Meaning |
|---|---|
| **PCA** | Projects the points onto the two directions in which they vary most. Linear: straight structure survives, curved structure can fold over itself. |
| **MDS** | Places points in 2-D so that pairwise distances match the original (768-d for GPT-2, 128-d for the boards) distances as closely as possible. |
| **UMAP** | Keeps each point's nearest neighbours next to it. Good for local structure; distances between far-apart groups and cluster sizes mean little. |
| **Trustworthiness** | 0-1. How well the 2-D picture keeps true nearest neighbours as neighbours (1 = no false neighbours). |
| **Stress-1** | How much 2-D distances distort the original distances. 0 = perfect, above about 0.2 = a rough sketch. Not used for UMAP. |
| **Procrustes alignment** | Rotating/reflecting one picture onto another so checkpoints are comparable. Figures align to step 0; videos and the explorer align each checkpoint to the previous one. |

## Similarity of geometries
| Term | Meaning | Where |
|---|---|---|
| **RSA** (representational similarity analysis) | Correlate the pattern of pairwise distances between representations with the pattern a model predicts (calendar distance, board distance). Spearman rho: 1 = same ordering of distances, 0 = unrelated. | Step 0 (C1), board Q1, all pictures |
| **Cyclic fit (rho_cyc)** | RSA against circular calendar distance (Jan next to Feb and Dec). High = the values sit in calendar order around a loop. | Gate secondaries |
| **Linear CKA vs base** | Similarity of a whole set of representations to the untrained model's, ignoring rotation and scale (1 = unchanged). | Gate secondaries |

## GPT-2 calendar (pre-registration 01)
| Term | Meaning | Status |
|---|---|---|
| **C1 / C2 / C3** (Step 0) | Is there a circle in base GPT-2? C1: RSA vs cyclic distance beats shuffled labels. C2: a cyclic model fits better than a linear (ordered line) model. C3: a circular probe predicts a held-out value's angle. | Pre-registered |
| **Swapped-calendar accuracy** | Exact-match accuracy on held-out test sentences whose answer differs between the swapped and the real calendar ("critical items"). Validity bar: 3-seed mean >= 0.90. | Pre-registered |
| **Swap score S** | In the plane of the month circle, how far the two swapped values moved toward each other's original positions: 0 = no move, 1 = fully traded places. Averaged over the two; per-value fractions (S_a, S_b) reported. | Pre-registered |
| **Order flipped** | The two values passed each other on the circle (a complete swap). | Pre-registered |
| **Distance ratio R** | Distance between the two swapped values after vs before training. A collapse (both merging to the middle) gives R well below 1. | Pre-registered |
| **delta rho_local** | Change in how well the two values' neighbourhoods match the swapped calendar vs the real one. Plane-free check on S. | Secondary |
| **Gap criterion G** | The pair must start far enough apart on the base circle (G >= 30 deg and >= 4 sd) for S to be meaningful. July-August fails it, so it is descriptive only. | Pre-registered |
| **Noise floor / B_S** | The largest S any control run produced; a treatment must exceed it (and S_min = 0.25). | Pre-registered |
| **Classes SWAP / PARTIAL / ONE_SIDED / COLLAPSE / NONE** | SWAP: complete swap. PARTIAL: both values moved a meaningful part of the way. ONE_SIDED: only one moved (Amendment 3). COLLAPSE: the two merged. NONE: nothing beyond the controls. | Pre-registered |
| **Outcomes A-F** (B.6, Amendments 1c, 3) | A: some valid LoRA rank moves geometry with mean S >= 0.5 x full fine-tuning's. B: LoRA moves it, but less than that. C: no LoRA rank moves it, full fine-tuning does. D: behaviour learned, neither moves geometry. E: full fine-tuning failed to learn the behaviour (protocol failure). F: geometry changed, but as a collapse or a one-sided move. | Pre-registered |

## Board models (pre-registration 02)
| Term | Meaning | Status |
|---|---|---|
| **Own-board rho** | RSA of the 64 square representations with the model's own board distance (number of moves). | Pre-registered |
| **Margin M** | Own-board rho minus the best of the other four boards. | Pre-registered |
| **Selected** | M > 0, its 95% node-bootstrap lower bound > 0, and node-permutation p <= 0.01. | Pre-registered |
| **Seam difference** | Own rho minus the seam partner's rho (cylinder vs Mobius, torus vs Klein), on only the square pairs whose distance differs between the two gluings. | Pre-registered |
| **Formation step / accuracy step** | First checkpoint from which the own board stays selected / seen-move accuracy stays >= 90%. | Pre-registered |
| **Held-out edge INFERRED** | A never-trained move is predicted correctly in >= 50% of its 128 test walks (chance 1/64). | Pre-registered |
| **Persistent homology (b1, b2)** | Counts loops and enclosed cavities in the point cloud; descriptive only (unreliable at 64 points). | Secondary |

## Statistics
| Term | Meaning |
|---|---|
| **Permutation test** | Shuffle labels (which square/month each representation belongs to) many times; p = how often the shuffled data does as well as the real data. |
| **Bootstrap interval** | Resample the items with replacement many times to get a 95% range for a statistic. "Lower bound > 0" = reliably positive. |

## SAE vs BSF (pre-registration 03, draft)
| Term | Meaning |
|---|---|
| **FVU** | Fraction of variance unexplained by the featurizer's reconstruction (0 = perfect). |
| **Dead fraction** | Share of dictionary units that never activate. |
| **Capture** | How many dictionary units (SAE atoms, BSF blocks) are needed to recover the month/day/board subspace (Bhalla et al. greedy method). Fewer = the concept is captured more compactly. |
