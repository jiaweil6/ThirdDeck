# Runs the B2 and A0 baselines on a list of clips and saves the audio, seeds and timings.
#
# B2 is the Levy et al. 2023 transition recipe on SA3: the gap starts as 15% crossfade and 85% noise
# (their k = 0.85) and gets regenerated with no extra losses. A0 is the same thing started from pure
# noise, i.e. plain inpainting. Both get the same clips, prompts and seeds, so the start point is the
# only difference.
#
# Only B2's first step is at sigma 0.85. SA3's schedule then goes back up and down again
# (0.85, 0.98, 0.96, 0.91, ..., see build_pingpong_schedule), so the crossfade carries over through the
# model's first estimate. Levy et al. also run their whole schedule after the mixed start (Algorithm 1).
#
# Run from the repo root with the venv from scripts/setup_sa3_mlx.sh:
#   .venv/bin/python scripts/run_b2_a0.py configs/pilot_clips.csv --seeds 0 1 2
# Saves to outputs/b2_a0-<time>/, or to --out DIR. Rerunning with the same --out skips runs that already
# have a wav, so a stopped batch picks up where it left off.
# The clip list format is in read_clip_list (thirddeck/data/clips.py).
#
# Output:
#   <clip_id>/input_crossfade.wav   the clip SA3 gets, with the equal-power crossfade in the gap
#   <clip_id>/B2_s<seed>.wav        full clips, original context spliced back around the generated gap
#   <clip_id>/A0_s<seed>.wav
#   runs.csv        one row per (clip, method, seed), written as each run finishes
#   clips.csv       copy of the clip list
#   settings.json   everything that's the same for every run
#
# Timing columns in runs.csv, all in seconds:
#   seconds            wall time of the whole generation
#   dit_load_seconds   part of that spent loading the DiT. SA3 caches one DiT per clip length (the
#                      RoPE length is baked in at load), so this is nonzero for every new clip length
#   sample_seconds     the 8 sampling steps
#   decode_seconds     latents -> audio

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.data.clips import (  # noqa: E402
    CONTEXT_SEC, DEFAULT_PROMPT, GAP_BEATS, SAMPLE_RATE, build_clip, read_clip_list, splice_gap)
from thirddeck.sa3 import CFG, STEPS, generate, read_audio_any, sa3_commit, save_wav  # noqa: E402

METHODS = {"B2": 0.85, "A0": 1.0}   # method -> sigma, the starting noise level (1.0 = pure noise)

RUN_COLUMNS = ["clip_id", "method", "seed", "sigma", "gap_sec", "seconds", "dit_load_seconds",
               "sample_seconds", "decode_seconds", "wav"]


def main():
    parser = argparse.ArgumentParser(description="Run B2 and A0 on a list of clips.")
    parser.add_argument("clip_list", help="csv with one row per clip, format in thirddeck/data/clips.py")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", help="output folder. Reuse an old one to skip runs that are already done")
    args = parser.parse_args()

    clips = read_clip_list(args.clip_list)
    if args.out:
        out_dir = Path(args.out)
    else:
        out_dir = REPO_DIR / "outputs" / time.strftime("b2_a0-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.clip_list, out_dir / "clips.csv")

    settings = {
        "clip_list": str(args.clip_list),
        "seeds": args.seeds,
        "methods": METHODS,
        "steps": STEPS,
        "cfg": CFG,
        "context_sec": CONTEXT_SEC,
        "gap_beats": GAP_BEATS,
        "default_prompt": DEFAULT_PROMPT,
        "splice_original_context": True,
        "sa3_commit": sa3_commit(),
    }
    with open(out_dir / "settings.json", "w") as f:
        json.dump(settings, f, indent=2)

    runs_path = out_dir / "runs.csv"
    write_header = not runs_path.exists()
    with open(runs_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_COLUMNS)
        if write_header:
            writer.writeheader()

        for row in clips:
            clip_dir = out_dir / row["clip_id"]
            clip_dir.mkdir(exist_ok=True)
            song_a = read_audio_any(str(REPO_DIR / row["song_a"]))   # (2, n) at 44.1 kHz, resampled if needed
            song_b = read_audio_any(str(REPO_DIR / row["song_b"]))
            clip = build_clip(song_a, song_b, row["a_cue_out_sec"], row["b_cue_in_sec"], row["bpm_a"], row["bpm_b"])
            gap_sec = (clip.gap_end - clip.gap_start) / SAMPLE_RATE
            clip_path = clip_dir / "input_crossfade.wav"
            save_wav(str(clip_path), clip.audio)
            print(f"{row['clip_id']}: {clip.audio.shape[1] / SAMPLE_RATE:.2f} s clip, {gap_sec:.2f} s gap")

            # All seeds and both methods on one clip before moving on, so they share one DiT load
            # and SA3 only encodes the clip once.
            for seed in args.seeds:
                for method, sigma in METHODS.items():
                    wav_path = clip_dir / f"{method}_s{seed}.wav"
                    if wav_path.exists():
                        print(f"  {method} seed {seed}: already done, skipping")
                        continue

                    start = time.perf_counter()
                    generated, timings = generate(clip, clip_path, row["prompt"], seed, sigma)
                    seconds = time.perf_counter() - start

                    audio = np.clip(splice_gap(generated, clip), -1.0, 1.0)
                    save_wav(str(wav_path), audio)
                    writer.writerow({
                        "clip_id": row["clip_id"],
                        "method": method,
                        "seed": seed,
                        "sigma": sigma,
                        "gap_sec": round(gap_sec, 3),
                        "seconds": round(seconds, 2),
                        "dit_load_seconds": round(timings.get("dit_load_ms", 0) / 1000, 2),
                        "sample_seconds": round(timings.get("sample_ms", 0) / 1000, 2),
                        "decode_seconds": round(timings.get("decode_ms", 0) / 1000, 2),
                        "wav": str(wav_path.relative_to(out_dir)),
                    })
                    f.flush()   # keep runs.csv up to date in case the batch gets stopped
                    print(f"  {method} seed {seed}: {seconds:.1f} s")

    print("saved to", out_dir)


if __name__ == "__main__":
    main()
