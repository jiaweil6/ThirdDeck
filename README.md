# ThirdDeck

10-423 final project. Generating DJ transitions between two songs with Stable Audio 3.

## Layout

- `thirddeck/`: shared code
  - `sa3.py`: our wrapper around SA3 Medium's MLX pipeline, every method generates through it
  - `data/`: clip building (`clips.py`), Jamendo/djmix loaders, pair selection
  - `features/`: beat, key, loudness, structure (need torch versions for the losses)
  - `guidance/`: stage 1, guided sampling. Loudness loss so far (`losses.py`, `sampler.py`)
  - `training/`: stage 2, LoRA on djmix
  - `baselines/`: B0 crossfade, B1 DJtransGAN. B2 and A0 are just SA3 settings, see `scripts/run_b2_a0.py`
  - `eval/`: FAD etc.
- `scripts/`: preprocessing, generation, eval
- `configs/`: clip lists
- `notebooks/`
- `tests/`
- `docs/`: proposal, midway report, figures
- `data/`, `outputs/`: local only, gitignored

## Setup

Apple Silicon Mac only for now, SA3 Medium's PyTorch model needs FlashAttention 2 (NVIDIA), so we use the MLX port.

```
scripts/setup_sa3_mlx.sh
```

Clones SA3 at a pinned commit into `external/` (gitignored), makes `.venv`, registers the "Python (sa3-mlx)" Jupyter kernel and downloads the Medium weights (~6.4 GB).

## Running

All from the repo root with `.venv/bin/python`:

- `scripts/run_b2_a0.py configs/pilot_clips.csv --seeds 0 1 2`: B2 and A0 baselines
- `scripts/run_stage1.py configs/pilot_clips.csv --seeds 0 1 2`: B2 vs B2+loud (Stage 1, loudness loss only)
- `scripts/check_mlx_grad.py`: checks gradients go through SA3's MLX decoder, and times it
- `scripts/sweep_dropouts.py`: the seed sweep from the pilot
- `python -m pytest tests`: clip builder tests, no SA3 needed

Each script's header says what it saves. Results go to `outputs/`. Clip lists are csv files, the format is in `read_clip_list` in `thirddeck/data/clips.py`.

## Notes

Put code in `thirddeck/` and import it from scripts and notebooks.

Clear notebook outputs before committing, the embedded audio makes them huge.

The pilot songs in `configs/pilot_clips.csv` are licensed, so they stay local in `data/pilot/` and shouldn't go in anything we publish. The tempos there are librosa estimates. Swap in a Jamendo pair once we have one.
