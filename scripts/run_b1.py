# B1: DJtransGAN (Chen et al. 2022) with the authors' pretrained generator. It mixes the two songs with learned
# EQ and fader curves, no new audio.
#
# Runs the authors' pipeline as is: madmom finds the beats, all of B gets stretched to A's tempo, the cues snap to
# downbeats, and the generator mixes the 8 bars before each cue. The output is mono, at -12 LUFS, with B at A's
# tempo, so it can't go back into the standard clip and gets saved on its own (splice=False).
#
# Needs the venv from scripts/setup_b1.sh:
#   .venv-b1/bin/python scripts/run_b1.py configs/pilot_clips.csv --out outputs/pilot
# runs.csv also has
#   bpm_a_madmom, bpm_b_madmom           the tempos madmom found
#   stretch                              how much B got sped up
#   a_fade_start_sec, a_fade_end_sec     the transition on A's timeline
#   b_cue_in_used_sec                    where B is fully in, on B's timeline
#   peak, gain_db                        the output's peak, and how much it got turned down so it doesn't clip

import subprocess
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
DJTRANSGAN_DIR = REPO_DIR / "external" / "DJtransGAN"
sys.path[:0] = [str(REPO_DIR), str(DJTRANSGAN_DIR)]
from thirddeck.audio import load_audio  # noqa: E402
from thirddeck.batch import batch_args, run_method  # noqa: E402
from thirddeck.data.clips import CONTEXT_SEC, GAP_BEATS, seconds_to_samples  # noqa: E402

warnings.filterwarnings("ignore")   # their old dependencies warn a lot
import torch  # noqa: E402
from djtransgan.config import settings  # noqa: E402
from djtransgan.dataset import select_audio_region  # noqa: E402
from djtransgan.model import get_generator  # noqa: E402
from djtransgan.process import correct_cue, estimate_beat, select_cue_points, sync_bpm, sync_cue  # noqa: E402
from djtransgan.utils import find_index, normalize  # noqa: E402

METHOD = "B1"
INFO_COLUMNS = ["bpm_a_madmom", "bpm_b_madmom", "stretch", "a_fade_start_sec", "a_fade_end_sec",
                "b_cue_in_used_sec", "peak", "gain_db"]
CHECKPOINTS = {"minmax": "djtransgan_minmax.pt",   # the one their inference script uses
               "least_square": "djtransgan_least_square.pt"}
MAX_PEAK = 0.99


def djtransgan_commit():
    return subprocess.run(["git", "-C", str(DJTRANSGAN_DIR), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def load_generator(checkpoint="minmax"):
    generator = get_generator()
    weights = torch.load(DJTRANSGAN_DIR / "pretrained" / CHECKPOINTS[checkpoint], map_location="cpu")
    generator.load_state_dict(weights)
    generator.eval()
    return generator


def preprocess(prev_audio, next_audio, prev_cue, next_cue):
    """Their preprocess (djtransgan/process/process.py), step for step, plus some checks and the runs.csv numbers.

    prev_audio, next_audio: (1, n) mono tensors. prev_cue: where A is fully out. next_cue: where B is fully in.
    Returns (inputs, cue_region, region, info): the generator's inputs, where the transition is in them, the
    transition on A's timeline as (start, end, window start) in samples, and the runs.csv numbers.
    """
    prev_beats = estimate_beat(prev_audio)
    next_beats = estimate_beat(next_audio)
    if not prev_beats or not next_beats:
        raise ValueError("madmom couldn't find the beats of one of the songs")
    _, prev_bpm, _, prev_downbeat = prev_beats
    _, next_bpm, _, next_downbeat = next_beats

    next_audio, ratio = sync_bpm(next_audio, prev_bpm, next_bpm)
    next_downbeat = next_downbeat / ratio
    next_cue = correct_cue(next_downbeat, next_cue / ratio)
    prev_cue = correct_cue(prev_downbeat, prev_cue)

    # they count 8 downbeats back from each cue, which breaks if there aren't 8
    for name, downbeats, cue in [("A", prev_downbeat, prev_cue), ("B", next_downbeat, next_cue)]:
        if find_index(downbeats, cue) < settings.CUE_BAR:
            raise ValueError(f"{name}'s cue is less than {settings.CUE_BAR} bars into the song")
    prev_cues, next_cues = select_cue_points(prev_cue, next_cue, prev_downbeat, next_downbeat)
    b_cue_in_used = next_cues[1] * ratio
    next_audio, next_cues = sync_cue(prev_audio, next_audio, prev_cues, next_cues)

    next_audio = normalize(next_audio)
    prev_audio = normalize(prev_audio)

    # their 60 s window puts the cues in the wrong place if it runs off a song
    half_window = settings.N_TIME / 2
    if (prev_cues[0] + prev_cues[1]) / 2 < half_window:
        raise ValueError(f"A's transition is too early, B1 needs {half_window:.0f} s of A before its middle")
    if (next_cues[0] + next_cues[1]) / 2 + half_window > next_audio.size(-1) / settings.SR:
        raise ValueError(f"B's transition is too late, B1 needs {half_window:.0f} s of B after its middle")

    prev_for_g, prev_cues_for_g, (prev_cue_samples, prev_window) = select_audio_region(
        prev_audio, prev_cues, settings.N_TIME, True, 0)
    next_for_g, _, _ = select_audio_region(next_audio, next_cues, settings.N_TIME, True, 1)

    inputs = [prev_for_g.unsqueeze(0), next_for_g.unsqueeze(0).to(torch.float32)]
    cue_region = prev_cues_for_g.unsqueeze(0).to(torch.float32)
    region = (int(prev_cue_samples[0]), int(prev_cue_samples[1]), int(prev_window[0]))
    info = {"bpm_a_madmom": round(float(prev_bpm), 2),
            "bpm_b_madmom": round(float(next_bpm), 2),
            "stretch": round(float(ratio), 4),
            "a_fade_start_sec": round(float(prev_cues[0]), 2),
            "a_fade_end_sec": round(float(prev_cues[1]), 2),
            "b_cue_in_used_sec": round(float(b_cue_in_used), 2)}
    return inputs, cue_region, region, info


def mix_b1(generator, song_a, song_b, a_cue_out_sec, b_cue_in_sec, bpm_a, context_sec=CONTEXT_SEC):
    """B1's transition with context_sec of each song around it.

    Returns (audio, info): (2, n) with the mono mix on both channels, and gap_start, gap_end plus INFO_COLUMNS.
    """
    prev_audio = torch.from_numpy(song_a.mean(axis=0, keepdims=True))
    next_audio = torch.from_numpy(song_b.mean(axis=0, keepdims=True))
    prev_cue = a_cue_out_sec + GAP_BEATS * 60 / bpm_a   # their cue is where A ends, ours where it starts fading
    inputs, cue_region, (region_start, region_end, window_start), info = preprocess(
        prev_audio, next_audio, prev_cue, b_cue_in_sec)

    mix, _ = generator.infer(*inputs, cue_region=cue_region)
    mix = mix.reshape(-1).numpy()

    context = seconds_to_samples(context_sec)
    start = region_start - window_start - context
    end = region_end - window_start + context
    if start < 0 or end > len(mix):
        raise ValueError(f"less than {context_sec} s of the mix on one side of the transition")
    audio = mix[start:end].astype(np.float32)

    peak = float(np.abs(audio).max())
    gain = min(1.0, MAX_PEAK / peak)   # one gain for the whole clip, so nothing changes relative to the context
    info.update(gap_start=context, gap_end=context + region_end - region_start,
                peak=round(peak, 3), gain_db=round(20 * np.log10(gain), 2))
    return np.stack([audio, audio]) * gain, info


def generate_b1(clip, clip_path, row, seed, generator):
    song_a = load_audio(REPO_DIR / row["song_a"])
    song_b = load_audio(REPO_DIR / row["song_b"])
    return mix_b1(generator, song_a, song_b, row["a_cue_out_sec"], row["b_cue_in_sec"], row["bpm_a"])


def main():
    parser = batch_args("Run B1 (DJtransGAN, pretrained) on a list of clips.")
    parser.add_argument("--checkpoint", choices=list(CHECKPOINTS), default="minmax")
    args = parser.parse_args()
    method = METHOD if args.checkpoint == "minmax" else f"{METHOD}_{args.checkpoint}"
    settings_b1 = {"checkpoint": CHECKPOINTS[args.checkpoint], "djtransgan_commit": djtransgan_commit(),
                   "cue_bars": settings.CUE_BAR, "window_sec": settings.N_TIME, "loudness_lufs": -12,
                   "mono": True, "max_peak": MAX_PEAK}
    generate = partial(generate_b1, generator=load_generator(args.checkpoint))
    run_method(method, generate, args, settings_b1, extra_columns=INFO_COLUMNS, splice=False)


if __name__ == "__main__":
    main()
