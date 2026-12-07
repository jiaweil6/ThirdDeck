# ThirdDeck

**Steering a music diffusion model to mix like a DJ.**

Given 12 s of song A and 12 s of song B, ThirdDeck fills the 32 beats between them with new audio from Stable Audio 3 (SA3). The transition should keep the beat going, hand the key off from A to B, and never drop out.

[**Listen to the demo**](https://davidliu.io/ThirdDeck/) · [**Read the report**](../../releases) · [Cite](#citation)

![The task: fill the gap between song A and song B. 1, keep the beat as the tempo ramps from A's BPM to B's. 2, hand off the key, A's for 4 bars, then B's. 3, never go silent.](website/src/assets/fig/scene.png)

A 10-423/623 Generative AI final project at Carnegie Mellon, Fall 2026, by Jiawei Liu, Justin Wang and Lehao Zhu. The demo page plays 8 test transitions by 4 methods and shows where song A, the transition and song B play.

## Contents

- [How it works](#how-it-works)
- [What we compare against](#what-we-compare-against)
- [Results](#results)
- [Quickstart](#quickstart)
- [Setup](#setup)
- [Running](#running)
- [Building the Jamendo test set](#building-the-jamendo-test-set)
- [Evaluation](#evaluation)
- [Reproducing the report](#reproducing-the-report)
- [Repo layout](#repo-layout)
- [Third-party code, models and data](#third-party-code-models-and-data) · [Citation](#citation) · [Acknowledgements](#acknowledgements)

## How it works

SA3 Medium is a latent diffusion transformer (DiT) trained with rectified flow. We keep it frozen. Our final method has three steps:

![Our final method. 1, B0 time-stretches and crossfades the songs. 2, SA3 starts from 70% B0 and 30% noise. 3, the SA3 DiT runs 8 steps. The DITTO optimizer updates the start noise and the re-noise draws, using the gradient of our loudness and key losses back through all 8 steps.](website/src/assets/fig/final.png)

1. **B0, a DJ-style crossfade.** Time-stretch both songs onto one tempo ramp from A's BPM to B's, crossfade them and swap the bass. This gets the beats right.
2. **Start SA3 from B0.** SA3 starts the gap from 70% B0 and 30% noise (`--init <B0 folder> --sigma 0.3`), so B0's beat grid survives.
3. **Optimize SA3's noise with DITTO** (Novack et al. 2024). Adam (20 iterations, lr 0.01) tunes SA3's start noise and its 7 re-noise draws, back through all 8 sampling steps and the decoder. The target is our loudness loss plus 0.1 times our key loss (`--key-weight 0.1`).

## What we compare against

Every method gets the same clips: 12 s of song A, a 32-beat transition G, then 12 s of song B (`build_clip` in `thirddeck/data/clips.py`). It only fills G. Outside G both songs play untouched at their own tempo. So outputs from different methods line up sample for sample and get scored the same way. Each baseline tests one claim:

| | What it does | Tests whether | Tempo inside G | Script |
|---|---|---|---|---|
| B0 | Tempo-matched crossfade with a bass swap, roughly what streaming apps do. No ML | making new audio beats mixing the existing audio | both songs warped onto one ramp from A's BPM to B's | `run_b0.py` |
| B1 | DJtransGAN (Chen et al. 2022), the authors' pretrained generator, our closest prior work. Learns EQ and fader curves to mix the two songs | generating beats GAN-learned mixing | all of B time-stretched to A's tempo, as its authors do. No pitch shift | `run_b1.py` |
| B2 | Our main baseline, Levy et al. 2023's transition recipe on SA3: G starts as 15% crossfade and 85% noise and gets regenerated, with no extra losses | our losses help (Stage 1 is B2 plus guidance) | up to SA3, the gap is sized for a ramp from A's BPM to B's | `run_b2.py` |
| A0 | B2 started from pure noise, i.e. plain SA3 inpainting | starting from the crossfade helps | same as B2 | `run_a0.py` |

On the way to the final method we tried two stages:

- **Stage 1** adds to B2 one loss at a time: B2, +loud, +key, +beat (`run_stage1.py`).
- **Stage 2** adds a LoRA trained on 23,904 real DJ transitions (`train_lora_masked.py`, `--lora`).

DITTO (`run_ditto.py`) then optimizes SA3's noises instead of nudging its samples. `--init` and `--sigma` start any SA3 method from another method's output.

## Results

On the 40 test clips (3 seeds, NVIDIA L4, key chroma from 100 Hz):

| Method | Dropout ↓ | Beat F1 ↑ | Key acc. ↑ | Realism ↑ | FAD∞ ↓ | s/clip |
|---|---|---|---|---|---|---|
| B0, crossfade + bass swap | 0.000 | 0.83 | 0.43 | 0.68 | 0.395 | 6.8 |
| B2 + loud + key (Stage 1) | 0.008 | 0.53 | 0.58 | 0.79 | 0.321 | 13 |
| **Final: DITTO + loud + key from B0** | 0.000 | 0.79 | **0.83** | 0.73 | 0.438 | 110 |

Against B0, the final method gains 40 points of key accuracy (95% CI [33, 47]) and loses 0.035 beat F1 ([0.002, 0.072]). Every paired comparison in the report, with its interval, is in `results/paired_bootstrap.csv` (`scripts/paired_bootstrap.py`).

Here is one test clip, with a far tempo gap and a near key, as the metrics hear it:

![Spectrograms of one test clip for the crossfade (B0), SA3 alone (B2), SA3 from the crossfade with no losses, and the final method. Ticks are the 32 target beats, dots are detected beats (filled when on target), and the teal strip marks bars in the target key. Beat F1 and key bars: B0 0.97 and 4/8, B2 0.38 and 3/8, SA3 from the crossfade 0.88 and 2/8, final 0.81 and 8/8.](website/src/assets/fig/spectrograms.png)

*G lies between the teal lines. Ticks are the 32 target beats, dots are the beats madmom detects (filled when within 70 ms of a target), and the strip marks the bars Essentia hears in the target key. The crossfade keeps the beat but not the key. SA3 alone loses both. The final method keeps most of the beat and is in key for all 8 bars.*

## Quickstart

On an NVIDIA GPU, after the [GPU setup](#on-a-gpu-ncsa-delta) and the [Jamendo test set](#building-the-jamendo-test-set):

```bash
.venv/bin/python scripts/run_b0.py configs/jamendo_clips.csv --out outputs/b0/jamendo
python scripts/run_ditto.py configs/jamendo_clips.csv --seeds 0 --init outputs/b0/jamendo/B0 --sigma 0.3 \
    --key-low-hz 100 --key-weight 0.1 --out outputs/cuda/final
```

## Setup

SA3 runs two ways: the MLX port on an Apple Silicon Mac, or SA3's PyTorch model on an NVIDIA GPU.

### On a Mac

First install the tools. B0 needs `rubberband` version 3 or later:

```bash
brew install uv ffmpeg rubberband
```

Then:

```bash
scripts/setup_sa3_mlx.sh
```

This clones SA3 at a pinned commit into `external/` (gitignored), makes `.venv` with SA3's MLX requirements and ours (`requirements.txt`), registers the "Python (sa3-mlx)" Jupyter kernel and downloads the Medium weights (~6.4 GB).

Add a package to `requirements.txt` when our code starts importing it, and rerun the setup script.

### B1 (DJtransGAN)

B1 needs torch and madmom, so it gets its own venv, `.venv-b1`. CPU only:

```bash
scripts/setup_b1.sh
```

This clones DJtransGAN at a pinned commit into `external/DJtransGAN`, makes `.venv-b1` with `requirements-b1.txt` and downloads the authors' two pretrained generators (~140 MB each). It needs the same tools as above.

### On a GPU (NCSA Delta)

`thirddeck/sa3_torch.py` and `thirddeck/guidance/sampler_torch.py` do the same as `sa3.py` and `sampler.py` with SA3's PyTorch model. They follow the MLX pipeline step by step (clip-length latents, schedule, a2a start, inpainting mask, paste-back), not SA3's own `generate()`. The losses are in `losses_torch.py`, and `tests/test_losses_torch.py` checks they match the numpy and MLX ones. Outputs differ from the Mac runs sample for sample (torch's random numbers, one-pass decode). So rerun B2, A0 and Stage 1 on the GPU rather than mixing them with Mac runs.

First accept the terms of [stabilityai/stable-audio-3-medium](https://huggingface.co/stabilityai/stable-audio-3-medium) on Hugging Face and run `hf auth login`. Then, on a Delta login node with your conda env active:

```bash
scripts/setup_sa3_cuda.sh
```

```bash
sbatch scripts/delta_job.sbatch scripts/check_cuda.py
```

The setup installs torch 2.7.1 for CUDA 12.6, SA3, FlashAttention 2, ffmpeg, rubberband and `requirements-cuda.txt`, and downloads the weights. On DeltaAI's ARM nodes it uses CUDA 12.8 with no FlashAttention and no rubberband, so run B0 elsewhere. `check_cuda.py` checks the decoder gradient, that B2 is repeatable and that Stage 1 at `--xi 0` gives B2. The run scripts pick the backend themselves (MLX on a Mac, torch elsewhere), or pass `--backend`.

Once the check passes, this reruns every SA3 experiment in `outputs/mlx` into `outputs/cuda`, with the same names and settings, as batch jobs. Add experiment names to submit only those:

```bash
scripts/replicate_cuda.sh
```

B0 and B1 don't use SA3, so they aren't rerun. To score on the Mac, copy the GPU runs back and put B0 and B1 next to them:

```bash
rsync -av <cluster>:<repo on the cluster>/outputs/cuda/ outputs/cuda/
cp -R outputs/mlx/jamendo/B0 outputs/mlx/jamendo/B1 outputs/cuda/jamendo/
.venv/bin/python scripts/score_loudness.py outputs/cuda/jamendo
.venv/bin/python scripts/score_key.py outputs/cuda/jamendo
.venv-b1/bin/python scripts/score_realism.py outputs/cuda/jamendo --reference data/djmix_ref/g32
```

## Running

Run everything from the repo root with `.venv/bin/python`, and B1 with `.venv-b1/bin/python`. Give every method the same clip list, seeds and `--out`, so their outputs line up clip for clip:

```bash
.venv/bin/python scripts/run_b0.py configs/jamendo_clips.csv --out outputs/mlx/jamendo
.venv-b1/bin/python scripts/run_b1.py configs/jamendo_clips.csv --out outputs/mlx/jamendo
.venv/bin/python scripts/run_b2.py configs/jamendo_clips.csv --seeds 0 1 2 --out outputs/mlx/jamendo
.venv/bin/python scripts/run_a0.py configs/jamendo_clips.csv --seeds 0 1 2 --out outputs/mlx/jamendo
.venv/bin/python scripts/run_stage1.py configs/jamendo_clips.csv --seeds 0 1 2 --out outputs/mlx/jamendo
.venv/bin/python scripts/score_loudness.py outputs/mlx/jamendo
```

Tests need no SA3. With `.venv-b1` they also run the B1 tests (~2 min):

```bash
.venv/bin/python -m pytest tests
```

Each script's header says what it saves. The folder layout is in `thirddeck/batch.py`, and the clip list format in `read_clip_list` in `thirddeck/data/clips.py`. To add a method, write a `generate` function and pass it to `run_method`, like `scripts/run_b2.py` does.

<details>
<summary><b>Every script in <code>scripts/</code></b></summary>

**Methods**

- `run_b0.py`: B0, tempo-matched crossfade with a bass swap, only inside the transition. No randomness, so one seed. Doesn't need SA3
- `run_b1.py`: B1, DJtransGAN's pretrained generator. No randomness either, so one seed. Saves its own context, mono and with B at A's tempo
- `run_b2.py`: B2, Levy et al.'s recipe on SA3
- `run_a0.py`: A0, B2 from pure noise
- `run_stage1.py`: B2+loud, Stage 1 with the loudness loss. `--key` adds the key loss (B2+loud+key), which needs `key_a` and `key_b` in the clip list
- `run_ditto.py`: DITTO with the Stage 1 losses. `--key-weight 0.1` is the final method's weighting. CUDA only
- `train_lora_masked.py`: Stage 2, LoRA with the loss on G only. `eval_lora_heldout.py` scores its checkpoints on held-out transitions with fixed noise

**Data**

- `jamendo_download.py`: downloads 50 electronic MTG-Jamendo tracks with their checksums (Justin). Standard library only
- `make_labels.py`: song labels from `features.json` (Lehao's label script), adding beats, downbeats, a tempo from the beat grid and an edma key. Runs with `.venv-b1`
- `create_song_pairs.py`: picks 5 pairs per tempo/key cell from `features.json` (Justin). Standard library only
- `check_pairs.py`: checks the pair list against the labels and replaces pairs that no longer fit their cell
- `make_clip_list.py`: turns a pair list and the song labels into a clip list, a full-mode and a party-mode clip per pair. Pair list format in its header
- `make_prompt_variants.py`: one clip list per prompt variant
- `split_djmix.py`: splits the djmix transitions by mix into a held-out set (FAD and realism reference) and the LoRA training set
- `crop_reference.py`: crops real DJ transitions to the 32 beats around their middle, for the realism reference set. Runs with `.venv-b1`

**Scoring**

- `evaluate.py`: scores gap-only dropout, beat F-measure, key accuracy, PaSST realism precision and LAION-CLAP FAD-inf
- `score_quick.py`: dropout, beat F1 and key accuracy without PaSST or FAD. `score_madmom_key.py`: key accuracy with madmom instead of Essentia
- `score_loudness.py`: scores every method in a folder with the same loudness loss
- `score_key.py`: scores every method in a folder with the same key loss, and the share of bars in the target key
- `score_realism.py`: realism score of every method in a folder against a folder of real transitions (PaSST, k = 3). Runs with `.venv-b1`, needs `hear21passt`
- `score_fad.py`: FAD-inf of every method in a folder against a folder of real transitions (fadtk, LAION-CLAP music), gaps only. Runs with its own `.venv-fad` (fadtk would upgrade `.venv-b1`'s torch), setup in the script header
- `paired_bootstrap.py`: every paired comparison in the report, with seeded 95% intervals
- `replicate_kim.py`: replicates Kim et al. 2020's DJ-mix statistics on djmix

**Experiments on GPUs**

- `replicate_cuda.sh`, `delta_job.sbatch`: submit our runs as batch jobs on NCSA Delta. `dtai_job.sbatch` is the same on a DeltaAI GH200
- `hybrid_val_shard.py`, `hybrid_test_shard.py`, `ditto_val_shard.py`, `ditto_lw_shard.py`, `ditto_test_job.py`: the hybrid and DITTO experiments, one shard or job at a time, each with its own paired B2 and Stage 1 rows
- `merge_shards.py`: merges sharded experiment folders into one, so the scoring scripts see one experiment
- `modal_app.py`, `modal_spawn.py`: run the CUDA scripts on Modal

**Checks**

- `check_mlx_grad.py`: checks gradients go through SA3's MLX decoder, and times it
- `check_cuda.py`: the same for the CUDA backend, plus B2 repeatability and Stage 1 at `--xi 0` giving B2
- `sweep_dropouts.py`: the seed sweep from the pilot

**Listening test**

- `make_listening_test.py`: cuts blind A/B excerpts for the poster-session listening test
- `analyze_listening_test.py`: scores the listening test from the Qualtrics CSV export

</details>

## Building the Jamendo test set

The test set is built in this order. Each step's output is the next one's input:

```bash
python3 scripts/jamendo_download.py --output data/jamendo
.venv-b1/bin/python scripts/make_labels.py data/jamendo/features.json --audio data/jamendo
python3 scripts/create_song_pairs.py data/jamendo/features.json --output-dir data/jamendo/results
.venv/bin/python scripts/check_pairs.py data/jamendo/results/song_pairs.csv --out configs/jamendo_pairs.csv
.venv/bin/python scripts/make_clip_list.py configs/jamendo_pairs.csv --out configs/jamendo_clips.csv
```

1. Download the tracks.
2. Label them. `features.json` comes from Lehao's label script. `make_labels.py` adds beats, downbeats, the tempo and an edma key, and writes `labels/songs/`.
3. Pick pairs, then check them against the labels. `check_pairs.py` swaps out pairs that no longer fit their cell and says why.
4. Make the clip list, two clips per pair.
5. Run every method on `configs/jamendo_clips.csv` with the same `--out`, as in [Running](#running), then score.

## Evaluation

Put held-out djmix transition gaps (G only, not the surrounding songs) in a reference directory. Install `requirements-eval.txt` in a PyTorch environment with madmom (the `.venv-b1` from `scripts/setup_b1.sh` already has madmom), plus ffmpeg on `PATH`. Then run:

```bash
.venv-b1/bin/python scripts/evaluate.py outputs/mlx/jamendo --reference data/djmix_split/fad_ref_g32
```

The script slices each generated G from its method's `runs.csv`. It writes `evaluation_scores.csv` (one row per run), `evaluation_summary.csv` (one row per method) and `evaluation_settings.json` in the experiment directory.

| Metric | How it is computed |
|---|---|
| Dropout | 10 ms RMS frames; a dropout is a 0.5 s run below -45 dBFS |
| Beat F1 | against the target pulse, 70 ms tolerance. Standard 32-beat transitions use the A-to-B tempo ramp; B1 uses its recorded A tempo. Beat phase is anchored at the start of G |
| Key accuracy | Essentia key per 4/4 bar; the target switches from A to B at the midpoint |
| Realism | Kynkäänniemi precision (k = 3) on PaSST scene embeddings |
| FAD∞ | fadtk FAD-inf with `clap-laion-music` |

For key targets, optional `key_a` and `key_b` columns in the method's copied `clips.csv` can supply values such as `C major`. Otherwise keys are estimated from the 12 s contexts.

Use the same held-out reference directory and settings for every method. `--fad-model clap-laion-audio` selects fadtk's general-audio LAION-CLAP variant instead of its music variant. The default realism score needs at least four reference transitions, and fadtk's FAD-inf extrapolation needs at least 500 generated LAION-CLAP embedding frames.

## Reproducing the report

| Report | Script | Scores |
|---|---|---|
| Table 1, laptop block (B0, B1, B2, A0, Stage 1) | `run_b0.py`, `run_b1.py`, `run_b2.py`, `run_a0.py`, `run_stage1.py` | `results/stage1/jamendo_mlx` |
| Table 1, CUDA block (+loud, +key, +beat) | `replicate_cuda.sh` | `results/stage1/jamendo_cuda` |
| Table 1, Stage 2 block (LoRA) | `split_djmix.py`, `train_lora_masked.py`, then `run_b2.py`/`run_stage1.py --lora` | `results/stage2/jamendo_gh200`, held-out loss in `results/stage2/lora_heldout` |
| Table 1, hybrid and DITTO block | `hybrid_test_shard.py`, `ditto_lw_shard.py` (sharded with `configs/shards/`, merged with `merge_shards.py`) | `results/hybrid/jamendo_l4`, `results/ditto/jamendo_l4` |
| Hybrid sweep over σ0 (validation) | `hybrid_val_shard.py` | `results/hybrid/val_l4` |
| Prompt tests | `make_prompt_variants.py`, then `run_b2.py` per list | `results/prompts_val`, `results/prompts_test` |
| Kim et al. replication | `replicate_kim.py` | `results/replicate_kim.txt` |
| Paired comparisons and intervals | `paired_bootstrap.py` | `results/paired_bootstrap.csv` |
| Compute cost | | `results/compute/modal_billing.txt` |

Each `results/` folder's `settings/` holds the exact settings of its runs, and its README (where there is one) the commands. Scores come from `evaluate.py` (all metrics), `score_quick.py` (dropout, beat F1, key accuracy), `score_madmom_key.py`, `score_realism.py` and `score_fad.py`.

## Repo layout

```
thirddeck/          shared code
  audio.py          reading and writing audio, no SA3 needed
  batch.py          the batch loop every method runs through, and the output folder layout
  sa3.py            our wrapper around SA3 Medium's MLX pipeline; sa3_torch.py is the CUDA one, sa3_common.py what both share
  data/             clip building and clip lists (clips.py), cue rules for both modes (cues.py)
  guidance/         Stage 1: the loudness, key and beat losses, the guided samplers, and DITTO (ditto.py)
  training/         Stage 2: the transition mask for the LoRA (djmix_masks.py)
  eval/             dropout, beat F1, key accuracy, realism and FAD
scripts/            one file per method, plus setup, checks, scoring and the dataset scripts
configs/            clip lists, prompt variants and shards
labels/             beat, tempo and key labels of the 50 Jamendo songs
results/            score CSVs copied out of outputs/ so they're in git
notebooks/          the first SA3 inpainting tests
tests/
website/            the demo page (Astro), published by GitHub Actions
data/, outputs/     local only, gitignored
```

In `guidance/`, the losses are `losses.py`, `losses_torch.py` and `beat.py`, and the samplers are `sampler.py`, `sampler_torch.py` and `guides.py`. The eval code is `eval/metrics.py` and `eval/pipeline.py`.

`outputs/mlx/<experiment>` holds runs from the Mac, and `outputs/cuda/<experiment>` the same experiments rerun on a GPU. The run scripts refuse to mix the two in one folder.

### Conventions

- Code that more than one method uses goes in `thirddeck/`. Code only one method uses stays in that method's script, so each method is one file.
- Clear notebook outputs before committing. The embedded audio makes them huge.
- The pilot songs in `configs/pilot_clips.csv` are commercial tracks, so their audio is not included. The list only records the cue times we tried first. Use the Jamendo clip lists instead.

## Third-party code, models and data

Our code is MIT licensed (`LICENSE`). Nothing below is redistributed here:

- **Stable Audio 3 Medium:** weights under Stability AI's license, downloaded after accepting its terms on [Hugging Face](https://huggingface.co/stabilityai/stable-audio-3-medium). The setup scripts clone SA3's code at a pinned commit into `external/`.
- **MTG-Jamendo:** each track keeps its own Creative Commons licence. The repo has only track IDs, cue times and our labels. `jamendo_download.py` fetches the audio.
- **djmix** (Kim et al.): the repo has only the split's mix IDs (`configs/djmix_split.json`).
- **DJtransGAN** (Chen et al. 2022): cloned at a pinned commit by `setup_b1.sh`, with the authors' pretrained generators.

## Citation

```bibtex
@misc{thirddeck2026,
  title  = {ThirdDeck: Steering a Music Diffusion Model to Mix Like a DJ},
  author = {Liu, Jiawei and Wang, Justin and Zhu, Lehao},
  year   = {2026},
  note   = {10-423/623 Generative AI course project, Carnegie Mellon University},
  howpublished = {\url{https://github.com/jiaweil6/ThirdDeck}}
}
```

## Acknowledgements

This work used NCSA Delta and DeltaAI through allocations from ACCESS, which is supported by U.S. National Science Foundation grants #2138259, #2138286, #2138307, #2137603 and #2138296, and GPU credits from Modal. Thanks to the 10-423 course staff and our project mentor.
