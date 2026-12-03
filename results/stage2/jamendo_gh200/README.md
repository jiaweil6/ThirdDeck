# Stage 2 scores, Jamendo clips (DeltaAI GH200)

B2 and Stage 1 (+loud, +loud+key), each with and without the masked LoRA, all sampled on DeltaAI GH200s (`--backend torch`, `--lora` on `scripts/run_b2.py` and `scripts/run_stage1.py`), so every pair shares a GPU type. Copied from `outputs/cuda/lora-jamendo` (git-ignored), made with `configs/jamendo_clips.csv`: 40 clips x 3 seeds = 120 runs per method. Scored the same way as `../../stage1/jamendo_cuda`. B2 and B2+LoRA ran on 12-01; the four Stage 1 methods ran on 12-02 in job 3708199 (`run_stage1_and_run3.py` there), with the key settings of the Modal CUDA block (`--key --key-smooth --key-steps 4 5 6 --key-xi 0.1`).

The LoRA is run 2: `scripts/train_lora_masked.py`, SA3 `medium-base`, dora-rows rank 16, batch 4, 2,000 steps, lr 3e-4, loss on the transition only. Trained on 23,904 djmix clips (G 4-36 s, clip <= 60 s), with every clip that plays a song from the FAD or realism references dropped. The checkpoint is `outputs/lora/run2/epoch=0-step=2000.ckpt` on DeltaAI's /work.

- `quick_scores.csv`, `realism_scores.csv`, `fad_scores.csv`: as in `../../stage1/jamendo_cuda`, all six methods scored together on 12-02
- `settings/<method>.json`: each method's settings.json
- `training/run{1,2,3}_metrics.csv`: Lightning's training log. `train/mse_signal` is the loss on the transition. Run 1 (lr 1e-4) still had clips sharing songs with the references. Run 3 (lr 1e-3) hit the job's 2-hour limit at step 580.

| Method | Runs | Dropout | Beat F1 | Key acc. | Realism | FAD-inf |
|---|---|---|---|---|---|---|
| B2 | 120 | 4.2% | 0.534 | 0.380 | 0.783 | 0.308 |
| B2+LoRA | 120 | 0.0% | 0.524 | 0.345 | 0.767 | 0.283 |
| B2+loud | 120 | 0.0% | 0.536 | 0.378 | 0.808 | 0.318 |
| B2+loud+LoRA | 120 | 0.0% | 0.522 | 0.350 | 0.742 | 0.286 |
| B2+loud+key | 120 | 0.0% | 0.536 | 0.511 | 0.800 | 0.311 |
| B2+loud+key+LoRA | 120 | 0.0% | 0.520 | 0.491 | 0.750 | 0.286 |

Paired bootstrap over the 40 clips (95% intervals, all in `../../paired_bootstrap.csv`):
- LoRA alone, B2+LoRA minus B2: dropout -0.042 [-0.075, -0.008] (lower on 5 clips, higher on none); beat F1 -0.010 [-0.039, +0.023]; key accuracy -0.035 [-0.073, +0.002]; realism -0.017 [-0.100, +0.058]
- Stage 1 on this GPU: +loud minus B2, dropout -0.042 [-0.075, -0.008]; +key minus +loud, key accuracy +0.133 [+0.101, +0.168] (higher on 36, lower on none), realism -0.008 [-0.042, +0.017]
- Key loss with the LoRA, B2+loud+key+LoRA minus B2+LoRA: key accuracy +0.146 [+0.116, +0.178] (higher on 36, lower on none)
- LoRA on top of Stage 1, B2+loud+key+LoRA minus B2+loud+key: dropout 0; beat F1 -0.016 [-0.048, +0.019]; key accuracy -0.021 [-0.054, +0.014]; realism -0.050 [-0.125, +0.025]

So the key loss works as well with the LoRA as without, and the LoRA adds nothing on top of Stage 1: the loudness loss already removes the dropouts. The LoRA lowers FAD-inf by 0.025-0.032 in all three pairs, with no error bars, while realism dips in all three (within chance each time).

The training loss on the transition didn't move in any run (run 2: 0.617 over the first 500 steps, 0.619 over the last 500, sd about 0.025). FAD-inf is fit on random subsets, so rescoring moved B2 from 0.307 to 0.308 and B2+LoRA from 0.285 to 0.283. This B2 matches the Modal B2 in `../../stage1/jamendo_cuda` (realism 0.783 vs 0.800, FAD 0.308 vs 0.311), but compare the rows here only with each other.
