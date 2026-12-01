# Stage 2 scores, Jamendo clips (DeltaAI GH200)

B2 with and without the masked LoRA, both sampled on one DeltaAI GH200 (`--backend torch`, `--lora` on `scripts/run_b2.py`), so the pair shares a GPU. Copied from `outputs/cuda/lora-jamendo` (git-ignored), made with `configs/jamendo_clips.csv`: 40 clips x 3 seeds = 120 runs per method. Scored the same way as `../../stage1/jamendo_cuda`.

The LoRA is run 2: `scripts/train_lora_masked.py`, SA3 `medium-base`, dora-rows rank 16, batch 4, 2,000 steps, lr 3e-4, loss on the transition only. Trained on 23,904 djmix clips (G 4-36 s, clip <= 60 s), with every clip that plays a song from the FAD or realism references dropped. The checkpoint is `outputs/lora/run2/epoch=0-step=2000.ckpt` on DeltaAI's /work.

- `quick_scores.csv`, `realism_scores.csv`, `fad_scores.csv`: as in `../../stage1/jamendo_cuda`
- `settings/<method>.json`: each method's settings.json
- `training/run{1,2}_metrics.csv`: Lightning's training log every 25 steps. `train/mse_signal` is the loss on the transition. Run 1 (lr 1e-4) still had clips sharing songs with the references.

| Method | Runs | Dropout | Beat F1 | Key acc. | Realism | FAD-inf |
|---|---|---|---|---|---|---|
| B2 | 120 | 4.2% | 0.534 | 0.380 | 0.783 | 0.307 |
| B2+LoRA | 120 | 0.0% | 0.524 | 0.345 | 0.767 | 0.285 |

Paired bootstrap over the 40 clips, B2+LoRA minus B2 (95% intervals):
- dropout: -0.042 [-0.075, -0.008], lower on 5 clips, higher on none
- beat F1: -0.010 [-0.039, +0.023]
- key accuracy: -0.035 [-0.072, +0.002]
- realism: -0.017 [-0.100, +0.058]

The training loss on the transition didn't move in either run (run 2: 0.617 over the first 500 steps, 0.619 over the last 500, sd about 0.025). No error bars on FAD. This B2 matches the Modal B2 in `../../stage1/jamendo_cuda` (realism 0.783 vs 0.800, FAD 0.307 vs 0.311), but compare B2+LoRA only with the B2 row here.
