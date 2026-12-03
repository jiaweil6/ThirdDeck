# Held-out loss of the LoRA checkpoints (Modal L4)

Does the masked LoRA learn anything, given that its training loss looked flat? `scripts/eval_lora_heldout.py` runs SA3's own training step (same wrapper settings as `train_lora.train()`, no gradient) on held-out djmix clips for each checkpoint, with the same clips, noise levels and noise for every checkpoint, so the differences are paired batch by batch. "none" is the same adapter untrained (identity), i.e. plain medium-base. Held-out clips: the 164 FAD-reference clips (`configs/djmix_split.json` fad_files) that pass the training filters (G 4-36 s, clip <= 60 s), listed in `heldout_loss.filelist.txt`; 41 batches of 4. Run on a Modal L4 on 12-03 in about 20 min: `scripts/eval_lora_heldout.py none outputs/lora/run2/epoch=0-step=500.ckpt outputs/lora/run2/epoch=0-step=2000.ckpt outputs/lora/run1/epoch=0-step=2000.ckpt outputs/lora/run3/epoch=0-step=500.ckpt --out outputs/cuda/lora-heldout/heldout_loss.csv` through `scripts/modal_spawn.py`. `mse_signal` is the loss on the transition G, `mse_context` the context-reconstruction term.

| Checkpoint | Loss on G | minus none, 95% interval | Batches lower | Context loss |
|---|---|---|---|---|
| none (untrained) | 0.6254 | | | 0.0023 |
| run 2, step 500 | 0.6096 | -0.0158 [-0.0246, -0.0095] | 40/41 | 0.0021 |
| run 2, step 2000 | 0.6090 | -0.0164 [-0.0256, -0.0102] | 40/41 | 0.0023 |
| run 1, step 2000 | 0.6072 | -0.0182 [-0.0264, -0.0123] | 41/41 | 0.0019 |
| run 3, step 500 | 0.6170 | -0.0084 [-0.0174, +0.0001] | 34/41 | 0.0037 |

Intervals: paired bootstrap over the 41 batches, 10k resamples, seed 0. Also run 2 step 2000 minus step 500: -0.0006 [-0.0022, +0.0007] (lower on 16/41); run 1 minus run 2 at step 2000: -0.0017 [-0.0029, -0.0004].

So the LoRA does learn: 2.6% lower loss on unseen transitions, on 40 of 41 batches. The training log hid it because the per-batch loss varies far more (sd 0.14 here) than the gain, and the gain is all in the first 500 steps; steps 500-2000 add nothing. Run 1 is slightly lower, but it trained on clips sharing songs with these held-out clips, so that edge may be leakage. Run 3 (lr 1e-3) gains less and raises the context loss by 63%, so that learning rate is too high. A 2.6% loss drop is small next to what the sampled scores can detect, which fits the B2+LoRA results in `../jamendo_gh200` (fewer dropouts, lower FAD, nothing else moves).
