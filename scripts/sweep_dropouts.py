# Seed sweep for the silent dropouts we get in the gap with zero-shot inpainting.
#
# Part 1: between two of the Nov 4 pilot runs (12:38 and 12:42) we changed two things at once, the gap length
# (7.7 -> 10.7 s) and adding "NO vocal" to the prompt. This tries each combo, inpaint from noise only.
# Part 2: two new "fire" prompts, from noise and from the crossfade (sigma 0.85).
#
# Run from the repo root with the venv from scripts/setup_sa3_mlx.sh:
#   .venv/bin/python scripts/sweep_dropouts.py
# Saves mp3s of the gap +/- 6 s and results.csv to outputs/sweep-<time>/
#
# results.csv has one row per (condition, seed). The columns that matter:
#   longest_quiet_s          longest silent stretch inside the gap, in s
#   quiet_starts_s_into_gap  where that stretch starts, in s from the gap start (blank if none)
#   gap_db_vs_context        RMS level of the gap minus RMS level of the context, in dB
# The printed summary counts a run as a dropout if longest_quiet_s > MIN_DROPOUT_SEC.

import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
MLX_DIR = REPO_DIR / "external" / "stable-audio-3" / "optimized" / "mlx"
sys.path[:0] = [str(MLX_DIR), str(MLX_DIR / "scripts")]
from sa3_mlx import SAMPLE_RATE, SAMPLES_PER_LATENT, save_wav  # noqa: E402  (44100, 4096)
from sa3_gradio import run_generation, read_audio_any  # noqa: E402

SONG_A = REPO_DIR / "data" / "pilot" / "song1.mp3"   # data/ is gitignored
SONG_B = REPO_DIR / "data" / "pilot" / "song2.mp3"
A_CUE_OUT_SEC = 153.0   # gap starts here in song A
B_CUE_IN_SEC = 22.0     # gap ends here in song B
CONTEXT_SEC = 12.0      # how much of each song goes on either side of the gap
SEEDS = range(8)

SILENCE_DB = -45.0       # a 50 ms window quieter than this counts as silent
MIN_DROPOUT_SEC = 0.3    # a silent stretch longer than this counts as a dropout
LISTEN_PAD_SEC = 6.0     # each mp3 is the gap plus this much on both sides

OLD = "seamless DJ songs mixes between the two, instrumental only, get hyped, make this transition fire."
NO_VOCAL = "seamless DJ songs mixes between the two, instrumental only, NO vocal, get hyped, make this transition fire."
FIRE_DROP = ("TrackType: Music, VocalType: Instrumental. A hype DJ transition for a packed club: a snare roll "
             "and a white-noise riser build the tension while a filter sweeps open, then it slams into a massive "
             "drop with a punchy kick, distorted 808 bass and big stabbing synths. Explosive, euphoric, festival energy.")
FIRE_DRIVE = ("TrackType: Music, VocalType: Instrumental. A relentless high-energy DJ transition where the beat "
              "never stops: pounding kick and claps, a rolling bassline, rising synth stabs and a filter sweep that "
              "lift the energy bar by bar into a huge hands-in-the-air peak. Driving, aggressive, euphoric.")
PROMPTS = {"old": OLD, "novocal": NO_VOCAL, "fire-drop": FIRE_DROP, "fire-drive": FIRE_DRIVE}

# Each condition is (prompt name, gap length in sec, sigma).
# sigma is the starting noise level: 1.0 = inpaint from pure noise, < 1 = start from a noised crossfade.
# 7.74 s and 10.67 s are 16 beats at 124 and 90 BPM, the two gap lengths used in the notebook runs.
CONDITIONS = [
    ("old", 7.74, 1.0),
    ("novocal", 7.74, 1.0),
    ("old", 10.67, 1.0),
    ("novocal", 10.67, 1.0),
    ("fire-drop", 10.67, 1.0),
    ("fire-drop", 10.67, 0.85),
    ("fire-drive", 10.67, 1.0),
    ("fire-drive", 10.67, 0.85),
]


def seconds_to_samples(seconds):
    """Seconds -> samples, rounded to a whole number of latent frames.

    SA3 works on latent frames of 4096 samples (~93 ms) and rounds the inpainting
    range to frames internally, so we round first and know where the gap edges land.
    """
    n_frames = int(round(seconds * SAMPLE_RATE / SAMPLES_PER_LATENT))
    return n_frames * SAMPLES_PER_LATENT


def build_clip(song_a, song_b, gap_len):
    """Build the model input: [A context][crossfade gap][B context].

    The gap holds an equal-power crossfade of A's tail and B's lead-in. That is the
    crossfade baseline, and it is also the clip we hand to SA3. For inpainting from
    noise the gap content doesn't matter (SA3 zeroes the gap latents in its
    conditioning). For sigma < 1 it is the starting point.

    Args:
        song_a, song_b: (2, n) float32 arrays at 44.1 kHz
        gap_len: gap length in samples, already rounded with seconds_to_samples

    Returns:
        clip, gap_start, gap_end, where gap_start/gap_end are sample indices into clip
    """
    context_len = seconds_to_samples(CONTEXT_SEC)
    a_cue_out = seconds_to_samples(A_CUE_OUT_SEC)
    b_cue_in = seconds_to_samples(B_CUE_IN_SEC)

    a_context = song_a[:, a_cue_out - context_len:a_cue_out]
    b_context = song_b[:, b_cue_in:b_cue_in + context_len]

    # Over the gap, A keeps playing past its cue-out while B plays the part just before its cue-in.
    # cos/sin gains keep the summed power constant, so there's no level dip in the middle.
    t = np.linspace(0.0, 1.0, gap_len, dtype=np.float32)
    fade_out = np.cos(t * np.pi / 2)
    fade_in = np.sin(t * np.pi / 2)
    a_tail = song_a[:, a_cue_out:a_cue_out + gap_len]
    b_lead_in = song_b[:, b_cue_in - gap_len:b_cue_in]
    crossfade = a_tail * fade_out + b_lead_in * fade_in

    clip = np.concatenate([a_context, crossfade, b_context], axis=1)
    clip = np.clip(clip, -1.0, 1.0).astype(np.float32)
    gap_start = context_len
    gap_end = context_len + gap_len
    return clip, gap_start, gap_end


def inpaint(clip, clip_path, gap_start, gap_end, prompt, seed, sigma):
    """Regenerate the gap of `clip` with SA3 Medium (8 steps, no CFG).

    With sigma = 1.0 the gap starts from pure noise. With sigma < 1 the clip is also
    passed as the a2a init, so sampling starts from latents * (1 - sigma) + noise * sigma,
    i.e. from a noised version of the crossfade (Levy et al. 2023). Either way the model
    sees the context through SA3's inpainting conditioning, and SA3 pastes the clip's
    context latents back after the last step.

    clip_path must be `clip` saved as a wav, since run_generation reads audio from disk.
    Returns a (2, len(clip)) float32 array.
    """
    gap_range_sec = (gap_start / SAMPLE_RATE, gap_end / SAMPLE_RATE)
    extra = {}
    if sigma < 1.0:
        extra["a2a_audio_path"] = str(clip_path)
    audio, _ = run_generation(
        dit_name="medium", decoder_name="same-l", prompt=prompt, negative_prompt="",
        # SA3 takes ceil() of the length in frames, so without the -1e-6 float error can add a frame
        seconds=clip.shape[1] / SAMPLE_RATE - 1e-6,
        steps=8, seed=seed, cfg=1.0, apg=1.0, sigma_max=sigma,
        inpaint_audio_path=str(clip_path), inpaint_range_sec=gap_range_sec, **extra)
    return audio[:, :clip.shape[1]]


def splice_gap(generated, original, gap_start, gap_end, fade_ms=20):
    """Take the gap from `generated` and everything else from `original`.

    SA3 keeps the context latents fixed, but decoding them doesn't give back the exact
    input audio, so we put the original context back. A short linear crossfade at each
    seam avoids clicks.
    """
    out = original.copy()
    out[:, gap_start:gap_end] = generated[:, gap_start:gap_end]

    fade_len = int(fade_ms / 1000 * SAMPLE_RATE)
    fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    fade_out = 1 - fade_in

    before = slice(gap_start - fade_len, gap_start)   # original -> generated
    after = slice(gap_end, gap_end + fade_len)        # generated -> original
    out[:, before] = original[:, before] * fade_out + generated[:, before] * fade_in
    out[:, after] = generated[:, after] * fade_out + original[:, after] * fade_in
    return out


def loudness_db(audio):
    """RMS level in dBFS, over all channels."""
    rms = np.sqrt((audio ** 2).mean())
    return 20 * np.log10(rms + 1e-9)


def find_longest_silence(audio, window_sec=0.05):
    """Find the longest run of silent windows in `audio`.

    Splits the mono mix into 50 ms windows. A window is silent if its RMS is below
    SILENCE_DB. Leftover samples at the end that don't fill a window are ignored.

    Returns:
        (length_sec, start_sec), start measured from the start of `audio`.
        (0, 0) if no window is silent.
    """
    window_len = int(window_sec * SAMPLE_RATE)
    mono = audio.mean(axis=0)
    n_windows = len(mono) // window_len
    windows = mono[:n_windows * window_len].reshape(n_windows, window_len)
    window_rms = np.sqrt((windows ** 2).mean(axis=1))
    is_silent = 20 * np.log10(window_rms + 1e-9) < SILENCE_DB

    longest_run, longest_start = 0, 0
    current_run = 0
    for i, silent in enumerate(is_silent):
        if silent:
            current_run += 1
        else:
            current_run = 0
        if current_run > longest_run:
            longest_run = current_run
            longest_start = i - current_run + 1
    return longest_run * window_sec, longest_start * window_sec


def save_mp3(audio, path):
    """Write `audio` as an mp3 (LAME VBR, -q:a 2) via a temporary wav. Needs ffmpeg on PATH."""
    wav_path = path.with_suffix(".wav")
    save_wav(str(wav_path), audio)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav_path),
                    "-codec:a", "libmp3lame", "-q:a", "2", str(path)], check=True)
    wav_path.unlink()


def main():
    """Run every condition for every seed, save the listening mp3s and results.csv, print a summary."""
    out_dir = REPO_DIR / "outputs" / time.strftime("sweep-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True)
    song_a = read_audio_any(str(SONG_A))   # (2, n) float32 at 44.1 kHz
    song_b = read_audio_any(str(SONG_B))
    listen_pad = int(LISTEN_PAD_SEC * SAMPLE_RATE)

    clips = {}  # gap_len -> (clip, gap_start, gap_end, clip_path), so each gap length is built once
    results = []
    start_time = time.time()

    for prompt_name, gap_sec, sigma in CONDITIONS:
        gap_len = seconds_to_samples(gap_sec)
        if gap_len not in clips:
            clip, gap_start, gap_end = build_clip(song_a, song_b, gap_len)
            clip_path = out_dir / f"input_gap{gap_len / SAMPLE_RATE:.1f}.wav"
            save_wav(str(clip_path), clip)
            clips[gap_len] = (clip, gap_start, gap_end, clip_path)
        clip, gap_start, gap_end, clip_path = clips[gap_len]

        start_from = "noise" if sigma == 1.0 else f"xfade{sigma:g}"
        condition_name = f"gap{gap_len / SAMPLE_RATE:.1f}_{prompt_name}_{start_from}"

        for seed in SEEDS:
            audio = inpaint(clip, clip_path, gap_start, gap_end, PROMPTS[prompt_name], seed, sigma)
            audio = splice_gap(audio, clip, gap_start, gap_end)
            audio = np.clip(audio, -1.0, 1.0)

            gap_audio = audio[:, gap_start:gap_end]
            context_audio = np.concatenate([audio[:, :gap_start], audio[:, gap_end:]], axis=1)
            silence_len, silence_start = find_longest_silence(gap_audio)

            listen_start = max(0, gap_start - listen_pad)
            listen_end = gap_end + listen_pad
            save_mp3(audio[:, listen_start:listen_end], out_dir / f"{condition_name}_s{seed}.mp3")

            # column names kept the same as the Nov 4 results.csv so the two can be compared
            results.append({
                "cell": condition_name,
                "prompt": prompt_name,
                "gap_sec": round(gap_len / SAMPLE_RATE, 2),
                "sigma": sigma,
                "seed": seed,
                "longest_quiet_s": round(silence_len, 2),
                "quiet_starts_s_into_gap": round(silence_start, 2) if silence_len > 0 else "",
                "gap_db_vs_context": round(loudness_db(gap_audio) - loudness_db(context_audio), 1),
            })
            elapsed = time.time() - start_time
            print(f"[{elapsed:6.0f}s] {condition_name} seed {seed}: silence {silence_len:.2f}s", flush=True)

    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    # summary: one line per condition
    runs_by_condition = {}
    for row in results:
        runs_by_condition.setdefault(row["cell"], []).append(row)

    print()
    print(f"{'condition':32} {'dropouts':>9} {'mean silence':>13} {'gap level':>10}")
    for condition_name, runs in runs_by_condition.items():
        n_dropouts = sum(run["longest_quiet_s"] > MIN_DROPOUT_SEC for run in runs)
        mean_silence = np.mean([run["longest_quiet_s"] for run in runs])
        median_gap_db = np.median([run["gap_db_vs_context"] for run in runs])
        print(f"{condition_name:32} {n_dropouts:>4}/{len(runs):<4} {mean_silence:>12.2f}s {median_gap_db:>8.1f}dB")
    print("\nsaved to", out_dir)


if __name__ == "__main__":
    main()
