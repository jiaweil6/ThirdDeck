# ThirdDeck

10-423 final project. Generating DJ transitions between two songs with Stable Audio 3.

## Layout

- `thirddeck/`: shared code
  - `data/`: clip building, Jamendo/djmix loaders, pair selection
  - `features/`: beat, key, loudness, structure (need torch versions for the losses)
  - `guidance/`: stage 1, guided sampling
  - `training/`: stage 2, LoRA on djmix
  - `baselines/`: B0 crossfade, B1 DJtransGAN, B2 Levy
  - `eval/`: FAD etc.
- `scripts/`: preprocessing, generation, eval
- `configs/`
- `notebooks/`
- `tests/`
- `docs/`: proposal, midway report, figures
- `data/`, `outputs/`: local only, gitignored

## Notes

Put code in `thirddeck/` and import it from scripts and notebooks.

Clear notebook outputs before committing, the embedded audio makes them huge.

SA3 isn't in this repo, clone it separately.
