# Stage 1 scores, Jamendo clips (MLX runs)

Copied from `outputs/mlx/jamendo` (git-ignored), made with `configs/jamendo_clips.csv`. A0 and the B2 variants have 3 seeds per clip (120 runs), B0 and B1 one (40 runs).

- `quick_scores.csv`: dropout, beat F1, key accuracy per run (`scripts/score_quick.py`, run with `.venv-b1`)
- `evaluation_scores_no_reference.csv`: the same metrics from an earlier, uncommitted version of the scoring code. Its B1 rows don't match the committed code (beat F1 0.837 there, 0.809 in `quick_scores.csv`); the other rows match run for run
- `loudness_scores.csv`: loudness loss per run (`scripts/score_loudness.py`)
- `key_scores.csv`: key loss per run (`scripts/score_key.py`)
- `madmom_key_scores_*.csv`: madmom key check for the B2 variants (the script that made them isn't in the repo)
- `realism_scores.csv`: realism per run, against the 24-clip `data/djmix_ref/g32_v2` (`scripts/score_realism.py`)
- `fad_scores.csv`: FAD-inf per method, LAION-CLAP music, against 300 real transitions (`scripts/score_fad.py`)
- `fad_reference_crops.csv`: those 300 transitions, from 100 held-out mixes of `data/djmix_finetune` (`scripts/split_djmix.py`), cropped to 32 beats into `data/djmix_split/fad_ref_g32_v2` (`scripts/crop_reference.py`). The `_v2` crops halve tempos above 200 BPM; the first crops cut 7 FAD and 1 realism reference at double tempo

FAD-inf, lower is closer to real DJ transitions:

| Method | Runs | FAD-inf |
|---|---|---|
| B1 | 40 | 0.298 |
| B2+loud | 120 | 0.331 |
| B2 | 120 | 0.335 |
| B2+loud+key | 120 | 0.340 |
| A0 | 120 | 0.341 |
| B0 | 40 | 0.374 |

No error bars yet. B1 and B0 stand apart; the SA3 rows are too close to rank.
