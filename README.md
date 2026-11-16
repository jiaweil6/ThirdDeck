# ThirdDeck

## Repo layout

```
ThirdDeck/
├── thirddeck/          shared code, imported by everything else
│   ├── data/           clip builder, Jamendo/djmix loading, pair selection
│   ├── features/       beat, key, loudness, structure (torch versions for losses)
│   ├── guidance/       Stage 1: guided sampling and its losses
│   ├── training/       Stage 2: LoRA training on djmix transitions
│   ├── baselines/      B0 crossfade, B1 DJtransGAN, B2 Levy recipe
│   └── eval/           FAD, realism, beat/key metrics
├── scripts/            things you run: download, preprocess, generate, evaluate
├── configs/            experiment settings (prompts, sigma, gap length, seeds)
├── notebooks/          pilots and exploration
├── tests/              small checks, e.g. clip builder lengths and mask edges
├── data/               local only: songs, latents, djmix downloads
├── outputs/            local only: generated audio, checkpoints, results
└── docs/               proposal, midway report, figures
```

## Rules

- Put logic in `thirddeck/`. Scripts and notebooks should import it, not copy it.
- `data/` and `outputs/` are local only. Git ignores everything in them, and audio and weight files anywhere else too.
- Clear notebook outputs before committing. Embedded audio makes notebooks huge.
- Stable Audio 3 lives outside this repo. Don't commit a copy of it.
