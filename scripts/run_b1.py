# B1: DJtransGAN (Chen et al. 2022), the authors' pretrained generator, our closest prior work. It learns EQ and
# fader curves to mix the two songs and makes no new audio, so it tests whether generating beats GAN-learned mixing
# (proposal, baselines). Everything B1 does is in this file. DJtransGAN itself is in external/DJtransGAN, cloned at
# a pinned commit by scripts/setup_b1.sh.
#
# We run the authors' pipeline as it is (preprocess in djtransgan/process/process.py, then the generator, like
# their script/inference.py) and only translate our cue points into theirs:
# 1. madmom finds the beats and downbeats of both songs. The tempos come from that, not from the clip list.
# 2. All of B gets time-stretched to A's tempo (pyrubberband). No pitch shift.
# 3. Both cues snap to the nearest downbeat, and the transition is the 8 bars (CUE_BAR, 32 beats in 4/4) that end
#    at each cue. Their prev_cue is where A is fully out, so we pass a_cue_out_sec plus 32 of A's beats. Their
#    next_cue is where B is fully in, our b_cue_in_sec. B's 8 bars get stretched again to the length of A's.
# 4. Both songs get normalized to -12 LUFS and the generator mixes a 60 s window around the transition, in mono.
# There's no noise input, so like B0 one seed is enough.
#
# B1 stretches all of B, so its output can't go back into the standard clip and it saves its own (splice=False in
# thirddeck/batch.py): CONTEXT_SEC of A, the transition, CONTEXT_SEC of B, all from the generator's output. So
# unlike the other methods the context is mono, at -12 LUFS, with B at A's tempo. The transition is 32 beats at
# A's tempo rather than at the average tempo, so it's a bit shorter or longer than the standard gap.
#
# Run from the repo root with the venv from scripts/setup_b1.sh, not the SA3 one. CPU only, ~40 s per pair:
#   .venv-b1/bin/python scripts/run_b1.py configs/pilot_clips.csv --out outputs/pilot
# Output layout is in thirddeck/batch.py. runs.csv also has
#   bpm_a_madmom, bpm_b_madmom   the tempos madmom found, which DJtransGAN used instead of bpm_a, bpm_b
#   stretch                      how much B got sped up to A's tempo (> 1 = faster)
#   a_fade_start_sec             where the transition starts on A's timeline. A bar or more away from a_cue_out_sec
#                                means madmom put the downbeats somewhere else, worth listening to
#   a_fade_end_sec               where A is fully out
#   b_cue_in_used_sec            where B is fully in, on B's own timeline (before stretching)
#   peak                         the generator's peak. At -12 LUFS it can go over 1, which save_wav would clip
#   gain_db                      what the whole output got turned down by to a peak of MAX_PEAK, 0 if it didn't
#                                need it. One gain for all of it, so the gap's level against its context is the same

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

warnings.filterwarnings("ignore")   # DJtransGAN and its old dependencies warn a lot
import torch  # noqa: E402
from djtransgan.config import settings  # noqa: E402
from djtransgan.dataset import select_audio_region  # noqa: E402
from djtransgan.model import get_generator  # noqa: E402
from djtransgan.process import correct_cue, estimate_beat, select_cue_points, sync_bpm, sync_cue  # noqa: E402
from djtransgan.utils import find_index, normalize  # noqa: E402

METHOD = "B1"
INFO_COLUMNS = ["bpm_a_madmom", "bpm_b_madmom", "stretch", "a_fade_start_sec", "a_fade_end_sec",
                "b_cue_in_used_sec", "peak", "gain_db"]
CHECKPOINTS = {"minmax": "djtransgan_minmax.pt",   # the one their script/inference.py uses
               "least_square": "djtransgan_least_square.pt"}
MAX_PEAK = 0.99


def djtransgan_commit():
    """Short hash of the DJtransGAN checkout, saved with the settings. Same as sa3_commit in thirddeck/sa3.py."""
    return subprocess.run(["git", "-C", str(DJTRANSGAN_DIR), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def load_generator(checkpoint="minmax"):
    generator = get_generator()
    weights = torch.load(DJTRANSGAN_DIR / "pretrained" / CHECKPOINTS[checkpoint], map_location="cpu")
    generator.load_state_dict(weights)
    generator.eval()
    return generator


def preprocess(prev_audio, next_audio, prev_cue, next_cue):
    """DJtransGAN's preprocess with the same steps in the same order, plus a few checks and the numbers for runs.csv.

    prev_audio, next_audio: (1, n) float32 tensors, mono at 44.1 kHz. prev_cue is where A is fully out and next_cue
    where B is fully in, in seconds on each song's own timeline.
    Returns (inputs, cue_region, region, info): the generator's two 60 s inputs, where the transition is in them (as
    fractions of the window), region = (start, end, window start) in samples on A's timeline, and a dict for runs.csv.
    """
    prev_beats = estimate_beat(prev_audio)
    next_beats = estimate_beat(next_audio)
    if not prev_beats or not next_beats:   # estimate_beat returns () if madmom fails
        raise ValueError("madmom couldn't find the beats of one of the songs")
    _, prev_bpm, _, prev_downbeat = prev_beats
    _, next_bpm, _, next_downbeat = next_beats

    next_audio, ratio = sync_bpm(next_audio, prev_bpm, next_bpm)
    next_downbeat = next_downbeat / ratio
    next_cue = correct_cue(next_downbeat, next_cue / ratio)
    prev_cue = correct_cue(prev_downbeat, prev_cue)

    # select_cue_points goes back CUE_BAR downbeats from each cue, and a negative index would wrap around
    for name, downbeats, cue in [("A", prev_downbeat, prev_cue), ("B", next_downbeat, next_cue)]:
        if find_index(downbeats, cue) < settings.CUE_BAR:
            raise ValueError(f"{name}'s cue is less than {settings.CUE_BAR} bars into the song")
    prev_cues, next_cues = select_cue_points(prev_cue, next_cue, prev_downbeat, next_downbeat)
    b_cue_in_used = next_cues[1] * ratio   # sync_cue moves it, so take it here
    next_audio, next_cues = sync_cue(prev_audio, next_audio, prev_cues, next_cues)

    next_audio = normalize(next_audio)
    prev_audio = normalize(prev_audio)

    # select_audio_region pads a window that runs off the song, but then puts the cues in the wrong place in it
    half_window = settings.N_TIME / 2
    if (prev_cues[0] + prev_cues[1]) / 2 < half_window:
        raise ValueError(f"A's transition is too early, DJtransGAN needs {half_window:.0f} s of A before its middle")
    if (next_cues[0] + next_cues[1]) / 2 + half_window > next_audio.size(-1) / settings.SR:
        raise ValueError(f"B's transition is too late, DJtransGAN needs {half_window:.0f} s of B after its middle")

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

    song_a, song_b: (2, n) float32 at 44.1 kHz. a_cue_out_sec, b_cue_in_sec, bpm_a as in the clip list. bpm_a is
    only used to put their prev_cue 32 beats after our cue-out.
    Returns (audio, info): (2, n) float32 with the mono mix on both channels, and a dict with gap_start, gap_end (in
    samples of audio) and the INFO_COLUMNS.
    """
    prev_audio = torch.from_numpy(song_a.mean(axis=0, keepdims=True))
    next_audio = torch.from_numpy(song_b.mean(axis=0, keepdims=True))
    prev_cue = a_cue_out_sec + GAP_BEATS * 60 / bpm_a
    inputs, cue_region, (region_start, region_end, window_start), info = preprocess(
        prev_audio, next_audio, prev_cue, b_cue_in_sec)

    mix, _ = generator.infer(*inputs, cue_region=cue_region)
    mix = mix.reshape(-1).numpy()   # (1, 1, n). Their squeeze_dim only drops one of the 1s

    # The 60 s window is A up to the transition (fader up, all bands, so A as it is), the transition, then B
    context = seconds_to_samples(context_sec)
    start = region_start - window_start - context
    end = region_end - window_start + context
    if start < 0 or end > len(mix):
        raise ValueError(f"the generator's window has less than {context_sec} s on one side of the transition")
    audio = mix[start:end].astype(np.float32)

    peak = float(np.abs(audio).max())
    gain = min(1.0, MAX_PEAK / peak)
    info.update(gap_start=context, gap_end=context + region_end - region_start,
                peak=round(peak, 3), gain_db=round(20 * np.log10(gain), 2))
    return np.stack([audio, audio]) * gain, info


def generate_b1(clip, clip_path, row, seed, generator):
    # B1 stretches the songs themselves, so it needs them in full, not just the clip
    song_a = load_audio(REPO_DIR / row["song_a"])
    song_b = load_audio(REPO_DIR / row["song_b"])
    return mix_b1(generator, song_a, song_b, row["a_cue_out_sec"], row["b_cue_in_sec"], row["bpm_a"])


def main():
    parser = batch_args("Run B1 (DJtransGAN, pretrained) on a list of clips.")
    parser.add_argument("--checkpoint", choices=list(CHECKPOINTS), default="minmax",
                        help="which of the authors' two generators. least_square saves to B1_least_square/")
    args = parser.parse_args()
    method = METHOD if args.checkpoint == "minmax" else f"{METHOD}_{args.checkpoint}"
    settings_b1 = {"checkpoint": CHECKPOINTS[args.checkpoint], "djtransgan_commit": djtransgan_commit(),
                   "tempo": "all of B time-stretched to A's tempo from madmom (pyrubberband), no pitch shift",
                   "cue_bars": settings.CUE_BAR, "window_sec": settings.N_TIME, "loudness_lufs": -12,
                   "mono": True, "max_peak": MAX_PEAK}
    generate = partial(generate_b1, generator=load_generator(args.checkpoint))
    run_method(method, generate, args, settings_b1, extra_columns=INFO_COLUMNS, splice=False)


if __name__ == "__main__":
    main()
