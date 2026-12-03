# Mode prompt on the test clips (laptop, MLX)

The one prompt variant that looked promising on validation (`../prompts_val`, mode realism +0.104 [-0.000, +0.229]), rerun on the 40 Jamendo test clips x 3 seeds. The clip list is `configs/prompts/jamendo_clips_mode.csv` from `scripts/make_prompt_variants.py`: our default prompt plus the mode sentence (full: "a smooth DJ transition, the outro of one track blending into the intro of the next"; party: "a high-energy DJ transition at the peak of the set, one chorus going straight into the next drop"). Every other setting matches `../stage1/jamendo_mlx` (see `settings/`), and MLX reproduces old samples bit for bit, so each run pairs with the default-prompt run of the same clip and seed there. Sampled 12-02 20:24 to 12-03 01:06, scored by 01:37 (about 5.2 laptop-hours; the Stage 1 runs slowed to about 2 min each in the second half). Outputs are in `outputs/mlx/jamendo-mode` (git-ignored). Methods are renamed `B2+mode` and `B2+loud+key+mode`.

| Method | Runs | Dropout | Beat F1 | Key acc. | Realism | FAD-inf |
|---|---|---|---|---|---|---|
| B2 (default prompt) | 120 | 5.0% | 0.549 | 0.379 | 0.775 | 0.335 |
| B2+mode | 120 | 10.0% | 0.549 | 0.392 | 0.775 | 0.320 |
| B2+loud+key (default prompt) | 120 | 0.8% | 0.538 | 0.575 | 0.775 | 0.340 |
| B2+loud+key+mode | 120 | 2.5% | 0.546 | 0.577 | 0.808 | 0.321 |

Paired bootstrap over the 40 clips (95% intervals, all in `../paired_bootstrap.csv`):
- B2+mode minus B2: dropout +0.050 [+0.000, +0.108] (higher on 7 clips, lower on 2); beat F1 +0.001 [-0.016, +0.019]; key accuracy +0.013 [-0.023, +0.049]; realism +0.000 [-0.042, +0.042]
- B2+loud+key+mode minus B2+loud+key: dropout +0.017 [+0.000, +0.042]; beat F1 +0.007 [-0.009, +0.023]; key accuracy +0.002 [-0.034, +0.039]; realism +0.033 [-0.008, +0.083]

So the validation hint did not hold: the mode prompt leaves beat, key and realism where they were, and if anything adds dropouts. FAD-inf is lower by 0.015-0.019 for both, but it has no error bars and was scored in a different session from the default-prompt rows.
