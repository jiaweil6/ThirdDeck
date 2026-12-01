# ThirdDeck

10-423 final project. Generating DJ transitions between two songs with Stable Audio 3.

## Baselines

Every method gets the same clips: 12 s of song A, a 32-beat transition G, then 12 s of song B (`build_clip` in `thirddeck/data/clips.py`). It only fills G. Outside G both songs play untouched at their own tempo, so outputs from different methods line up sample for sample and get scored the same way. Each baseline tests one claim:

| | What it does | Tests whether | Tempo inside G | Script | Status |
|---|---|---|---|---|---|
| B0 | Tempo-matched crossfade with a bass swap, roughly what streaming apps do. No ML | making new audio beats mixing the existing audio | both songs warped onto one ramp from A's BPM to B's | `run_b0.py` | runs |
| B1 | DJtransGAN (Chen et al. 2022), the authors' pretrained generator, our closest prior work. Learns EQ and fader curves to mix the two songs | generating beats GAN-learned mixing | all of B time-stretched to A's tempo, as its authors do. No pitch shift | `run_b1.py` | runs |
| B2 | Our main baseline, Levy et al. 2023's transition recipe on SA3: G starts as 15% crossfade and 85% noise and gets regenerated, with no extra losses | our losses help (Stage 1 is B2 plus guidance) | up to SA3, the gap is sized for a ramp from A's BPM to B's | `run_b2.py` | runs |
| A0 | B2 started from pure noise, i.e. plain SA3 inpainting | starting from the crossfade helps. In the pilot, 7 of 16 A0 runs had at least 0.5 s of silence, 2 of 16 B2 runs | same as B2 | `run_a0.py` | runs |

Our method adds to B2 one piece at a time, and the results report each step: B2, +loud, +beat, +key, +LoRA. +loud runs (`run_stage1.py`), the rest come next. One last ablation stretches B to A's tempo before building the clip, so G holds one tempo, to test whether a tempo ramp inside G sounds better than stretching B.

## Layout

- `thirddeck/`: shared code
  - `audio.py`: reading and writing audio, no SA3 needed
  - `batch.py`: the batch loop every method runs through, and the output folder layout
  - `sa3.py`: our wrapper around SA3 Medium's MLX pipeline, every SA3 method generates through it. `sa3_torch.py` is the same for CUDA, `sa3_common.py` has what both share
  - `data/`: clip building and clip lists (`clips.py`), cue rules for both modes (`cues.py`), Jamendo/djmix loaders, pair selection
  - `features/`: beat, key, loudness, structure (need torch versions for the losses)
  - `guidance/`: stage 1, guided sampling. Loudness loss so far (`losses.py`, `sampler.py`)
  - `training/`: stage 2, LoRA on djmix
  - `eval/`: FAD etc.
- `scripts/`: one file per baseline with everything it does (`run_b0.py`, `run_b1.py`, `run_b2.py`, `run_a0.py`), our method
  (`run_stage1.py`, its guidance is in `thirddeck/guidance/` because +beat and +key will share it), plus checks
  and scoring as well as scripts used to download and parse the datasets used in our experiments
- `configs/`: clip lists
- `notebooks/`
- `tests/`
- `docs/`: proposal, midway report, figures
- `data/`, `outputs/`: local only, gitignored. `outputs/mlx/<experiment>` holds runs from the Mac, `outputs/cuda/<experiment>` the same experiments rerun on Delta. The run scripts refuse to mix the two in one folder
- `results/`: score CSVs copied out of `outputs/` so they're in git, e.g. `results/stage1/jamendo_mlx`

## Setup

SA3 runs two ways: the MLX port on an Apple Silicon Mac, or SA3's PyTorch model on an NVIDIA GPU (see "On a GPU (NCSA Delta)" below). On a Mac:

```
scripts/setup_sa3_mlx.sh
```

Clones SA3 at a pinned commit into `external/` (gitignored), makes `.venv` with SA3's MLX requirements and ours (`requirements.txt`), registers the "Python (sa3-mlx)" Jupyter kernel and downloads the Medium weights (~6.4 GB). It needs uv and ffmpeg first, and B0 needs the `rubberband` command line tool (version 3 or later): `brew install uv ffmpeg rubberband`.

Add a package to `requirements.txt` when our code starts importing it, and rerun the setup script.

B1 (DJtransGAN) needs torch and madmom, so it gets its own venv, `.venv-b1`. CPU only:

```
scripts/setup_b1.sh
```

Clones DJtransGAN at a pinned commit into `external/DJtransGAN`, makes `.venv-b1` with `requirements-b1.txt` and downloads the authors' two pretrained generators (~140 MB each). Same tools as above.

### On a GPU (NCSA Delta)

`thirddeck/sa3_torch.py` and `thirddeck/guidance/sampler_torch.py` do the same as `sa3.py` and `sampler.py` with SA3's PyTorch model. They follow the MLX pipeline step by step (clip-length latents, schedule, a2a start, inpainting mask, paste-back), not SA3's own `generate()`. The losses are in `losses_torch.py`, and `tests/test_losses_torch.py` checks they match the numpy and MLX ones. Outputs differ from the Mac runs sample for sample (torch's random numbers, one-pass decode), so rerun B2, A0 and Stage 1 on the GPU rather than mixing them with Mac runs.

First accept the terms of [stabilityai/stable-audio-3-medium](https://huggingface.co/stabilityai/stable-audio-3-medium) on Hugging Face and run `hf auth login`. Then, on a Delta login node with your conda env active:

```
scripts/setup_sa3_cuda.sh
sbatch scripts/delta_job.sbatch scripts/check_cuda.py
```

The setup installs torch 2.7.1 for CUDA 12.6, SA3, FlashAttention 2, ffmpeg, rubberband and `requirements-cuda.txt` (on DeltaAI's ARM nodes: CUDA 12.8, no FlashAttention, no rubberband, so run B0 elsewhere), and downloads the weights. `check_cuda.py` checks the decoder gradient, that B2 is repeatable and that Stage 1 at `--xi 0` gives B2. The run scripts pick the backend themselves (MLX on a Mac, torch elsewhere), or pass `--backend`.

Once the check passes, this reruns every SA3 experiment in `outputs/mlx` into `outputs/cuda`, same names and settings, as batch jobs. Add experiment names to submit only those:

```
scripts/replicate_cuda.sh
```

B0 and B1 don't use SA3, so they aren't rerun. To score on the Mac, copy the GPU runs back and put B0 and B1 next to them:

```
rsync -av <netid>@login.delta.ncsa.illinois.edu:/work/hdd/bjop/<netid>/thirddeck/outputs/cuda/ outputs/cuda/
cp -R outputs/mlx/jamendo/B0 outputs/mlx/jamendo/B1 outputs/cuda/jamendo/
.venv/bin/python scripts/score_loudness.py outputs/cuda/jamendo
.venv/bin/python scripts/score_key.py outputs/cuda/jamendo
.venv-b1/bin/python scripts/score_realism.py outputs/cuda/jamendo --reference data/djmix_ref/g32
```

## Running

All from the repo root with `.venv/bin/python`, B1 with `.venv-b1/bin/python`. Give every method the same clip list, seeds and `--out` so their outputs line up clip for clip:

```
.venv/bin/python scripts/run_b0.py configs/jamendo_clips.csv --out outputs/mlx/jamendo
.venv-b1/bin/python scripts/run_b1.py configs/jamendo_clips.csv --out outputs/mlx/jamendo
.venv/bin/python scripts/run_b2.py configs/jamendo_clips.csv --seeds 0 1 2 --out outputs/mlx/jamendo
.venv/bin/python scripts/run_a0.py configs/jamendo_clips.csv --seeds 0 1 2 --out outputs/mlx/jamendo
.venv/bin/python scripts/run_stage1.py configs/jamendo_clips.csv --seeds 0 1 2 --out outputs/mlx/jamendo
.venv/bin/python scripts/score_loudness.py outputs/mlx/jamendo
```

- `run_b0.py`: B0, tempo-matched crossfade with a bass swap, only inside the transition. No randomness, so one seed. Doesn't need SA3
- `run_b1.py`: B1, DJtransGAN's pretrained generator. No randomness either, so one seed. Saves its own context, mono and with B at A's tempo
- `run_b2.py`: B2, Levy et al.'s recipe on SA3
- `run_a0.py`: A0, B2 from pure noise
- `run_stage1.py`: B2+loud, Stage 1 with the loudness loss. `--key` adds the key loss (B2+loud+key), which needs `key_a` and `key_b` in the clip list
- `jamendo_download.py`: downloads 50 electronic MTG-Jamendo tracks with their checksums (Justin). Standard library only
- `make_labels.py`: song labels in the team doc's template from Lehao's `features.json`, adding beats, downbeats, a tempo from the beat grid and an edma key. Runs with `.venv-b1`
- `create_song_pairs.py`: picks 5 pairs per tempo/key cell from `features.json` (Justin). Standard library only
- `check_pairs.py`: checks Justin's pair list against the labels and replaces pairs that no longer fit their cell
- `make_clip_list.py`: turns a pair list and the song labels into a clip list, a full-mode and a party-mode clip per pair. Pair list format in its header
- `score_loudness.py`: scores every method in a folder with the same loudness loss
- `score_key.py`: scores every method in a folder with the same key loss, and the share of bars in the target key
- `crop_reference.py`: crops real DJ transitions to the 32 beats around their middle, for the realism reference set. Runs with `.venv-b1`
- `score_realism.py`: realism score of every method in a folder against a folder of real transitions (PaSST, k = 3). Runs with `.venv-b1`, needs `hear21passt`
- `score_fad.py`: FAD-inf of every method in a folder against a folder of real transitions (fadtk, LAION-CLAP music), gaps only. Runs with its own `.venv-fad` (fadtk would upgrade `.venv-b1`'s torch), setup in the script header
- `evaluate.py`: scores gap-only dropout, beat F-measure, key accuracy, PaSST realism precision and LAION-CLAP FAD-inf
- `check_mlx_grad.py`: checks gradients go through SA3's MLX decoder, and times it
- `check_cuda.py`: the same for the CUDA backend, plus B2 repeatability and Stage 1 at `--xi 0` giving B2
- `replicate_cuda.sh`, `delta_job.sbatch`: submit our runs as batch jobs on NCSA Delta
- `sweep_dropouts.py`: the seed sweep from the pilot
- `.venv/bin/python -m pytest tests`: clip, audio, cue, key loss, eval and B0 tests, no SA3 needed. With `.venv-b1` it also runs the B1 tests (~2 min)

Each script's header says what it saves. The folder layout is in `thirddeck/batch.py`, the clip list format in `read_clip_list` in `thirddeck/data/clips.py`. To add a method, write a `generate` function and pass it to `run_method`, like `scripts/run_b2.py` does.

## Jamendo test set

The test set is built in this order. Each step's output is the next one's input:

```
python3 scripts/jamendo_download.py --output data/jamendo
.venv-b1/bin/python scripts/make_labels.py data/jamendo/features.json --audio data/jamendo
python3 scripts/create_song_pairs.py data/jamendo/features.json --output-dir data/jamendo/results
.venv/bin/python scripts/check_pairs.py data/jamendo/results/song_pairs.csv --out configs/jamendo_pairs.csv
.venv/bin/python scripts/make_clip_list.py configs/jamendo_pairs.csv --out configs/jamendo_clips.csv
```

1. Download the tracks. The ones we use are also in Justin's Drive folder (MTGJamendo), so `gdown --folder <link> -O data/jamendo` gets the same files
2. Label them. `features.json` comes from Lehao's label script; `make_labels.py` adds beats, downbeats, the tempo and an edma key, and writes `labels/songs/`
3. Pick pairs, then check them against the labels. `check_pairs.py` swaps out pairs that no longer fit their cell and says why
4. Make the clip list, two clips per pair
5. Run every method on `configs/jamendo_clips.csv` with the same `--out`, as above, then score

## Evaluation

Put held-out djmix transition gaps (G only, not the surrounding songs) in a reference directory. Install `requirements-eval.txt` in a PyTorch environment with madmom (the `.venv-b1` created by `scripts/setup_b1.sh` already has madmom), plus ffmpeg on `PATH`. Then run:

```
.venv-b1/bin/python scripts/evaluate.py outputs/pilot --reference data/djmix/test_g
```

The script slices each generated G from its method's `runs.csv`, then writes `evaluation_scores.csv` (one row per run), `evaluation_summary.csv` (one row per method) and `evaluation_settings.json` in the experiment directory. It computes dropout as a 10 ms RMS frame sequence with a 0.5 s contiguous run below -45 dBFS; beat F1 against the target pulse with a 70 ms tolerance; and Essentia key accuracy per 4/4 bar, switching the target from A to B at the midpoint. For key targets, optional `key_a` and `key_b` columns in the method's copied `clips.csv` can supply values such as `C major`; otherwise keys are estimated from the 12 s contexts. Realism is Kynkäänniemi precision (k=3) using PaSST scene embeddings, and FAD is fadtk FAD-inf with `clap-laion-music`. Standard 32-beat transitions use the A-to-B tempo ramp; B1 uses its recorded A tempo. Target beat phase is anchored at the start of G.

Use the same held-out reference directory and settings for every method. `--fad-model clap-laion-audio` selects fadtk's general-audio LAION-CLAP variant instead of its music variant. The default realism score needs at least four reference transitions, and fadtk's FAD-inf extrapolation needs at least 500 generated LAION-CLAP embedding frames.

## Notes

Code that more than one method uses goes in `thirddeck/`. Code only one method uses stays in that method's script, so each method is one file.

Clear notebook outputs before committing, the embedded audio makes them huge.

The pilot songs in `configs/pilot_clips.csv` are licensed, so they stay local in `data/pilot/` and shouldn't go in anything we publish. The tempos there are librosa estimates. Swap in a Jamendo pair once we have one.
