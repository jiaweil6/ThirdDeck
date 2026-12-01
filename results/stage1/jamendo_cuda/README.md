# Stage 1 scores, Jamendo clips (CUDA runs)

The whole SA3 block rerun with `--backend torch` on Modal L4 GPUs (sharded by song pair, merged with `scripts/merge_shards.py`), so the SA3 methods compare on one backend. Copied from `outputs/cuda/jamendo` (git-ignored), made with `configs/jamendo_clips.csv`: 40 clips x 3 seeds = 120 runs per method. B0 and B1 have no SA3 in them and stay in `../jamendo_mlx`.

- `quick_scores.csv`: dropout, beat F1, key accuracy per run (`scripts/score_quick.py`, run with `.venv-b1`)
- `realism_scores.csv`: realism per run, against the 24-clip `data/djmix_ref/g32_v2` (`scripts/score_realism.py`)
- `fad_scores.csv`: FAD-inf per method, LAION-CLAP music, against the 300 crops in `data/djmix_split/fad_ref_g32_v2` (`scripts/score_fad.py`, run with `.venv-fad`)
- `settings/<method>.json`: each method's settings.json, with the exact guidance flags

| Method | Runs | Dropout | Beat F1 | Key acc. | Realism | FAD-inf |
|---|---|---|---|---|---|---|
| A0 | 120 | 5.0% | 0.543 | 0.407 | 0.767 | 0.322 |
| B2 | 120 | 5.0% | 0.531 | 0.378 | 0.800 | 0.311 |
| B2+loud | 120 | 3.3% | 0.526 | 0.381 | 0.783 | 0.318 |
| B2+loud+key | 120 | 0.8% | 0.526 | 0.524 | 0.800 | 0.317 |
| B2+loud+key+beat | 120 | 0.0% | 0.551 | 0.500 | 0.733 | 0.361 |

Paired bootstrap over the 40 clips (95% intervals):
- +key minus +loud, key accuracy: +0.143 [+0.116, +0.170]
- +beat minus +key, beat F1: +0.025 [-0.001, +0.057]; key accuracy: -0.024; realism: -0.067 [-0.125, -0.017] (lower on 8 clips, higher on 1)

No error bars on FAD yet. CUDA FAD runs about 0.02 below MLX FAD for the same methods, so don't compare FAD across the two folders.
