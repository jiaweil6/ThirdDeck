# Stage 1 scores, Jamendo clips (MLX runs)

Copied from `outputs/mlx/jamendo` (git-ignored), made with `configs/jamendo_clips.csv`. A0 and the B2 variants have 3 seeds per clip (120 runs), B0 and B1 one (40 runs).

- `evaluation_scores_no_reference.csv`: dropout, beat F1, key accuracy per run (`scripts/evaluate.py`)
- `loudness_scores.csv`: loudness loss per run (`scripts/score_loudness.py`)
- `key_scores.csv`: key loss per run (`scripts/score_key.py`)
- `madmom_key_scores_*.csv`: madmom key check for the B2 variants
- `realism_scores.csv`: realism per run, against the old 24-clip `data/djmix_ref/g32` (`scripts/score_realism.py`)
- `fad_scores.csv`: FAD-inf per method, LAION-CLAP music, against 300 real transitions (`scripts/score_fad.py`)
- `fad_reference_crops.csv`: those 300 transitions, from 100 held-out mixes of `data/djmix_finetune` (`scripts/split_djmix.py`), cropped to 32 beats (`scripts/crop_reference.py`)

FAD-inf, lower is closer to real DJ transitions:

| Method | Runs | FAD-inf |
|---|---|---|
| B1 | 40 | 0.325 |
| B2+loud | 120 | 0.330 |
| B2 | 120 | 0.331 |
| A0 | 120 | 0.333 |
| B2+loud+key | 120 | 0.337 |
| B0 | 40 | 0.361 |

No error bars yet, so only B0's gap is clearly bigger than noise.
