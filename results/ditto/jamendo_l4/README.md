# DITTO with loudness + key, Jamendo clips (Modal L4)

DITTO optimizes SA3's start noise and the re-noise draws through all 8 sampling steps with Adam (20 iterations, lr 0.01), against the loudness and key losses (`scripts/run_ditto.py --key-low-hz 100 --key-weight 0.1`). Adam ignores the overall loss scale, so key weight 0.1 means loudness counts 10x more than at weight 1; with weight 1, validation runs dropped out more than Stage 1. B2 and Stage 1 (B2+loud+key, key chroma from 100 Hz) ran on the same GPUs so the rows pair. 40 clips x 3 seeds = 120 runs per method, `configs/jamendo_clips.csv`, sharded 10 ways on Modal L4 (`scripts/ditto_lw_shard.py`), merged with `scripts/merge_shards.py`, 12-02. Settings per method in `settings/`. FAD-inf uses LAION-CLAP music against the 300 crops in `data/djmix_split/fad_ref_g32_v2`, as in `../../stage1/jamendo_cuda`; there are no error bars on FAD.

| Method | Runs | Dropout | Beat F1 | Key acc. (Essentia) | madmom bars | madmom halves | Realism | FAD-inf |
|---|---|---|---|---|---|---|---|---|
| B2 | 120 | 5.0% | 0.531 | 0.378 | 0.222 | 0.496 | 0.800 | 0.309 |
| B2+loud+key | 120 | 1.7% | 0.528 | 0.581 | 0.255 | 0.629 | 0.800 | 0.323 |
| DITTO+loud+key-kw0.1 | 120 | 1.7% | 0.518 | 0.730 | 0.302 | 0.688 | 0.792 | 0.320 |

Paired bootstrap over the 40 clips, DITTO minus B2+loud+key (95% intervals, also in `../../paired_bootstrap.csv`): key accuracy +0.149 [+0.104, +0.197] (higher on 31 clips, lower on 4); madmom bars +0.047 [+0.013, +0.084]; madmom halves +0.058 [-0.000, +0.117]; realism -0.008 [-0.083, +0.067]; dropout +0.000 [-0.033, +0.033]; beat F1 -0.011 [-0.032, +0.011]. Against plain B2, DITTO's key accuracy is +0.352 [+0.301, +0.405], higher on all 40 clips.

Key chroma starts at 100 Hz here (the laptop setting), not at 25 Hz as in `../../stage1/jamendo_cuda`, so Stage 1's key accuracy differs from that run. Compare these rows only with each other.
