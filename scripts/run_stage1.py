# Runs B2 and B2+loud (Stage 1 with only the loudness loss) on a list of clips with the same seeds,
# so each pair differs only in the guidance. See thirddeck/guidance/sampler.py for what the guidance does.
#
# Run from the repo root with the venv from scripts/setup_sa3_mlx.sh:
#   .venv/bin/python scripts/run_stage1.py configs/pilot_clips.csv --seeds 0 1 2
#   .venv/bin/python scripts/run_stage1.py configs/pilot_clips.csv --xi 0.1 --delta-db 3
# Saves to outputs/stage1-<time>/, or to --out DIR. Rerunning with the same --out skips runs that
# already have a wav. The clip list format is in read_clip_list (thirddeck/data/clips.py).
#
# Output:
#   <clip_id>/input_crossfade.wav, <clip_id>/B2_s<seed>.wav, <clip_id>/B2+loud_s<seed>.wav
#     full clips with the original context spliced back around the generated gap
#   runs.csv        one row per (clip, method, seed)
#     loud_loss_db       loudness loss on the final gap, in dB. 0 = no window below the threshold
#     windows_below      how many 400 ms windows of the gap are below the threshold
#     seconds            wall time of the whole generation
#     guidance_seconds   part of that spent on guidance (decode + gradient at each guided step)
#   steps.csv       one row per guided step: the loss before the nudge and how long the step took
#   clips.csv       copy of the clip list
#   settings.json   everything that's the same for every run

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.data.clips import CONTEXT_SEC, GAP_BEATS, SAMPLE_RATE, build_clip, read_clip_list, splice_gap  # noqa: E402
from thirddeck.sa3 import STEPS, generate, read_audio_any, sa3_commit, save_wav  # noqa: E402
from thirddeck.guidance.losses import WINDOW_SEC, loudness_db, loudness_loss, loudness_threshold  # noqa: E402
from thirddeck.guidance.sampler import DELTA_DB, GUIDED_STEPS, XI, guided_generate  # noqa: E402

SIGMA = 0.85   # B2's start: 15% crossfade, 85% noise
METHODS = ["B2", "B2+loud"]

RUN_COLUMNS = ["clip_id", "method", "seed", "sigma", "xi", "delta_db", "gap_sec", "loud_loss_db",
               "windows_below", "seconds", "guidance_seconds", "wav"]
STEP_COLUMNS = ["clip_id", "method", "seed", "step", "sigma", "loss_db", "seconds"]


def open_csv(path, columns):
    """csv.DictWriter that appends to path, writing the header only if the file is new."""
    is_new = not path.exists()
    f = open(path, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=columns)
    if is_new:
        writer.writeheader()
    return f, writer


def main():
    parser = argparse.ArgumentParser(description="Run B2 and B2+loud on a list of clips.")
    parser.add_argument("clip_list", help="csv with one row per clip, format in thirddeck/data/clips.py")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--xi", type=float, default=XI, help="guidance step size, RMS change per latent entry")
    parser.add_argument("--delta-db", type=float, default=DELTA_DB,
                        help="threshold = context median loudness minus this many dB")
    parser.add_argument("--out", help="output folder. Reuse an old one to skip runs that are already done")
    args = parser.parse_args()

    clips = read_clip_list(args.clip_list)
    if args.out:
        out_dir = Path(args.out)
    else:
        out_dir = REPO_DIR / "outputs" / time.strftime("stage1-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.clip_list, out_dir / "clips.csv")

    settings = {
        "clip_list": str(args.clip_list),
        "seeds": args.seeds,
        "sigma": SIGMA,
        "xi": args.xi,
        "delta_db": args.delta_db,
        "guided_steps": GUIDED_STEPS,
        "steps": STEPS,
        "loudness_window_sec": WINDOW_SEC,
        "context_sec": CONTEXT_SEC,
        "gap_beats": GAP_BEATS,
        "splice_original_context": True,
        "sa3_commit": sa3_commit(),
    }
    with open(out_dir / "settings.json", "w") as f:
        json.dump(settings, f, indent=2)

    runs_file, runs_writer = open_csv(out_dir / "runs.csv", RUN_COLUMNS)
    steps_file, steps_writer = open_csv(out_dir / "steps.csv", STEP_COLUMNS)

    for row in clips:
        clip_dir = out_dir / row["clip_id"]
        clip_dir.mkdir(exist_ok=True)
        song_a = read_audio_any(str(REPO_DIR / row["song_a"]))   # (2, n) at 44.1 kHz, resampled if needed
        song_b = read_audio_any(str(REPO_DIR / row["song_b"]))
        clip = build_clip(song_a, song_b, row["a_cue_out_sec"], row["b_cue_in_sec"], row["bpm_a"], row["bpm_b"])
        gap_sec = (clip.gap_end - clip.gap_start) / SAMPLE_RATE
        clip_path = clip_dir / "input_crossfade.wav"
        save_wav(str(clip_path), clip.audio)
        threshold_db = loudness_threshold(clip, args.delta_db)
        print(f"{row['clip_id']}: {gap_sec:.2f} s gap, loudness threshold {threshold_db:.1f} dB")

        for seed in args.seeds:
            for method in METHODS:
                wav_path = clip_dir / f"{method}_s{seed}.wav"
                if wav_path.exists():
                    print(f"  {method} seed {seed}: already done, skipping")
                    continue

                start = time.perf_counter()
                if method == "B2":
                    generated, _ = generate(clip, clip_path, row["prompt"], seed, SIGMA)
                    step_log = []
                else:
                    generated, _, step_log = guided_generate(clip, clip_path, row["prompt"], seed, sigma=SIGMA,
                                                             xi=args.xi, delta_db=args.delta_db)
                seconds = time.perf_counter() - start
                audio = np.clip(splice_gap(generated, clip), -1.0, 1.0)
                save_wav(str(wav_path), audio)

                # score the final gap with the same loss the guidance used
                gap_audio = mx.array(audio[:, clip.gap_start:clip.gap_end])
                loud_loss = float(loudness_loss(gap_audio, threshold_db))
                windows_below = int(np.sum(np.array(loudness_db(gap_audio)) < threshold_db))

                runs_writer.writerow({
                    "clip_id": row["clip_id"],
                    "method": method,
                    "seed": seed,
                    "sigma": SIGMA,
                    "xi": args.xi if method == "B2+loud" else "",
                    "delta_db": args.delta_db,
                    "gap_sec": round(gap_sec, 3),
                    "loud_loss_db": round(loud_loss, 4),
                    "windows_below": windows_below,
                    "seconds": round(seconds, 2),
                    "guidance_seconds": round(sum(step["seconds"] for step in step_log), 2),
                    "wav": str(wav_path.relative_to(out_dir)),
                })
                for step in step_log:
                    steps_writer.writerow({"clip_id": row["clip_id"], "method": method, "seed": seed, **step})
                runs_file.flush()   # keep both files up to date in case the batch gets stopped
                steps_file.flush()
                print(f"  {method} seed {seed}: loss {loud_loss:.3f} dB, {windows_below} windows below, "
                      f"{seconds:.1f} s")

    runs_file.close()
    steps_file.close()

    # quick summary over everything in runs.csv, including runs from earlier sessions in the same folder
    with open(out_dir / "runs.csv", newline="") as f:
        all_runs = list(csv.DictReader(f))
    print(f"\n{'method':8s} {'runs':>4s} {'mean loss dB':>12s} {'mean windows below':>18s} {'mean seconds':>12s}")
    for method in METHODS:
        runs = [r for r in all_runs if r["method"] == method]
        if runs:
            print(f"{method:8s} {len(runs):4d} {np.mean([float(r['loud_loss_db']) for r in runs]):12.3f} "
                  f"{np.mean([int(r['windows_below']) for r in runs]):18.1f} "
                  f"{np.mean([float(r['seconds']) for r in runs]):12.1f}")
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
