# B2 started from B0, Jamendo clips (NCSA Delta A40)

B2 regenerates G from a mix of 15% starting audio and 85% noise (sigma 0.85). Here the starting audio is B0's tempo-matched, beat-aligned crossfade (`scripts/run_b2.py --init outputs/mlx/jamendo/B0`) instead of the plain crossfade, paired with a plain B2 on the same GPU. Job 24841989 on Delta's gpuA40x4-interactive, 12-02, `run.py` here. 40 clips x 3 seeds = 120 runs per method, `configs/jamendo_clips.csv`, `--backend torch`. Scored the same way as `../jamendo_cuda`.

| Method | Runs | Dropout | Beat F1 | Key acc. | Realism | FAD-inf |
|---|---|---|---|---|---|---|
| B2 | 120 | 4.2% | 0.531 | 0.377 | 0.800 | 0.306 |
| B2+B0init | 120 | 4.2% | 0.528 | 0.383 | 0.800 | 0.310 |

Paired bootstrap over the 40 clips, B2+B0init minus B2 (95% intervals, also in `../../paired_bootstrap.csv`): dropout +0.000 [-0.025, +0.025]; beat F1 -0.004 [-0.020, +0.010] (higher on 14 clips, lower on 19); key accuracy +0.006 [-0.020, +0.033]; realism -0.000 [-0.050, +0.050]. Far-tempo beat F1 is 0.346 vs 0.356, so B0's beat alignment doesn't survive the 85% noise. Compare these rows only with each other: the A40 samples differ from the L4 and GH200 ones for the same seed.
