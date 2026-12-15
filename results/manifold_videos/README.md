# Manifold videos: RAW activations

Every video here shows **raw activations**: the model's own residual-stream vectors (GPT-2 layer 7 for the gate;
the embedding and after each layer for the board models), **before any SAE or BSF**. SAE- and BSF-space versions
(pre-registration 03) will go in separate, clearly named folders (`*_sae_batchtopk`, `*_bsf_vanilla`).

- `gate/<run>__<concept>.mp4`: PCA | MDS | UMAP of the 12 months / 7 days from step 0 to early stopping.
- `board/<model>.mp4`: PCA | MDS | UMAP of the 64 squares over 54 checkpoints, three layers.
- `board_map_forcing/<model>.mp4`: the same for the pre-registration 07 map-forcing models (each square along a training
  walk hidden with probability 0.5; trained on Modal A100s).
- `board_lora_gpt2/<run>.mp4`: pre-registration 10, the same map-forcing board walks fine-tuned into GPT-2 small (LoRA
  rank 16 or full fine-tuning; 64 new square tokens). Rows: the embedding, L7 (pre-registered) and L11; each square is
  its mean residual vector over the validation walks (walk context); 20 checkpoints over 3,000 steps.
- `gate_dense_timing/<run>__<concept>.mp4`: the pre-registration 09 reruns of the calendar gate with dense checkpoints
  (every 10 steps to 200, every 25 to 500, then every 50). Every checkpoint gets the same screen time, so each frame is
  labelled with its training step.
- `modular_arithmetic/<run>.mp4`: pre-registration 04, GPT-2's number tokens 0-12 (mean over the 16 task-context
  prompts, at the operand) at L7 and at the embedding, at the 19 checkpoints with saved activations. Numbers are coloured
  on a colour wheel; the thick grey loop is the ring order 0→1→…→12→0 (dashed: the 12→0 wrap), the thin dark line the
  plain-addition order 0→…→12. Arms: `mod13`, `plain_addition` (line control), `scrambled_table` (no-structure control).
Each checkpoint is embedded on its own and aligned to the previous one; frames between checkpoints are interpolated;
each frame is rescaled to the same size. Descriptive only.
