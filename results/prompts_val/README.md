# Prompt variants for B2, validation clips (laptop, MLX)

Post-trained SA3 ignores cfg_scale and negative prompts, so the prompt text is the only lever. `scripts/make_prompt_variants.py configs/jamendo_val_clips.csv --out configs/prompts` writes one clip list per variant; each adds one part to our default prompt "TrackType: Music, VocalType: Instrumental": genre ("Genre: Electronic"), tempo (the mean of the two BPMs, e.g. "142 BPM"), key ("in F major, then C major"), beat ("a steady four-to-the-floor kick"), mode (full: "a smooth DJ transition, the outro of one track blending into the intro of the next"; party: "a high-energy DJ transition at the peak of the set, one chorus going straight into the next drop"), and all of them. B2 only, 16 validation clips x 3 seeds = 48 runs each, 12-02, outputs in `outputs/mlx/val-prompts/<variant>`. `quick_<variant>.csv` and `realism_<variant>.csv` have the variant in the method column.

| Prompt | Dropout | Beat F1 | Key acc. | Realism |
|---|---|---|---|---|
| base | 0.229 | 0.410 | 0.307 | 0.750 |
| genre | 0.208 | 0.410 | 0.258 | 0.729 |
| tempo | 0.188 | 0.417 | 0.286 | 0.771 |
| key | 0.375 | 0.411 | 0.263 | 0.792 |
| beat | 0.229 | 0.407 | 0.242 | 0.667 |
| mode | 0.167 | 0.429 | 0.268 | 0.854 |
| all | 0.333 | 0.443 | 0.247 | 0.812 |

Paired against base over the 16 clips (seed means, 10k resamples, seed 0), intervals that exclude zero: key accuracy falls for genre -0.049 [-0.091, -0.010], key -0.044 [-0.091, -0.003], beat -0.065 [-0.112, -0.023], mode -0.039 [-0.065, -0.010] and all -0.060 [-0.120, -0.000]; the key prompt raises dropout +0.146 [+0.042, +0.271] (5 clips up, none down). Nothing else excludes zero: tempo beat F1 +0.007 [-0.012, +0.028], all beat F1 +0.034 [-0.005, +0.085], mode realism +0.104 [-0.000, +0.229]. Validation dropout is far higher than on the test clips, so compare only within this table.
