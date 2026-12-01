# The batch loop every method shares, baselines and ours. A method is a name plus a function that turns one
# clip into audio. This handles the rest: reading the clip list, building each clip, skipping runs that are
# already done, splicing the original context back, saving the wavs, and writing runs.csv and settings.json.
# It doesn't need SA3, so B0 and B1 can use it too.
#
# Experiment folder layout, the same for every method so they line up clip for clip:
#   inputs/<clip_id>.wav             the clip every method gets, with the equal-power crossfade in the gap
#   <method>/<clip_id>_s<seed>.wav   full clips, the original context spliced back around the method's gap.
#                                    A method whose output can't go back into the standard clip saves its own
#                                    instead, see splice in run_method
#   <method>/runs.csv                one row per (clip, seed), written as each run finishes
#   <method>/steps.csv               per-step log, only for methods that have one (Stage 1)
#   <method>/settings.json           everything that's the same for every run of the method
#   <method>/clips.csv               copy of the clip list
# Running several methods with the same --out puts them side by side. Rerunning a method with the same --out
# skips runs that already have a wav, so a stopped batch picks up where it left off.
#
# Experiments live in outputs/mlx/<name> (Mac) and outputs/cuda/<name> (GPU, SA3's torch backend). SA3 outputs
# from the two backends differ sample for sample, so run_method refuses to mix them in one folder.

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np

from thirddeck.audio import load_audio, save_wav
from thirddeck.data.clips import CONTEXT_SEC, GAP_BEATS, SAMPLE_RATE, build_clip, read_clip_list, splice_gap

REPO_DIR = Path(__file__).resolve().parent.parent
RUN_COLUMNS = ["clip_id", "seed", "gap_start", "gap_end", "gap_sec", "seconds"]   # then the method's own, then wav


def batch_args(description):
    """Command line arguments every run script takes. Returns the parser so a script can add its own."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("clip_list", help="csv with one row per clip, format in thirddeck/data/clips.py")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", help="experiment folder, default outputs/<mlx or cuda>/<date-time>. Use the same one for "
                                      "methods you want to compare")
    return parser


def open_csv(path, columns):
    """csv.DictWriter that appends to path, writing the header only if the file is new."""
    is_new = not path.exists() or path.stat().st_size == 0
    if not is_new:
        with open(path, newline="") as f:
            header = next(csv.reader(f))
        if header != list(columns):
            raise ValueError(f"{path} has columns {header}, this run writes {list(columns)}. Use a new --out.")
    f = open(path, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=columns)
    if is_new:
        writer.writeheader()
    return f, writer


BACKEND_FOLDERS = {"mlx": "mlx", "torch": "cuda"}


def sa3_backend(settings):
    """Which SA3 backend a method ran on: "mlx", "torch", or None if it doesn't use SA3 (B0, B1)."""
    if "backend" in settings:
        return settings["backend"]
    return "mlx" if "sa3_commit" in settings else None   # runs from before --backend were all MLX


def check_one_backend(out_dir, backend):
    """Refuse to add `backend` runs to an experiment folder that already has SA3 runs from the other backend."""
    if backend is None:
        return
    for path in out_dir.glob("*/settings.json"):
        with open(path) as f:
            other = sa3_backend(json.load(f))
        if other not in (None, backend):
            raise ValueError(f"{out_dir} already has {other} runs ({path.parent.name}). MLX and CUDA outputs differ "
                             f"sample for sample, so put {backend} runs in outputs/{BACKEND_FOLDERS[backend]}/.")


def save_or_check_input(clip, clip_path):
    """Save the clip every method gets, or if it's already there, check it's the same clip.

    Catches reusing an --out folder after the clip list changed, which would mix runs on different clips.
    """
    if not clip_path.exists():
        save_wav(clip_path, clip.audio)
        return
    expected = (np.clip(clip.audio, -1.0, 1.0) * 32767.0).astype(np.int16).astype(np.float32) / 32767.0
    saved = load_audio(clip_path)
    if saved.shape != expected.shape or not np.array_equal(saved, expected):
        raise ValueError(f"{clip_path} isn't the same clip as in the clip list. Did the list change? "
                         f"Use a new --out.")


def run_method(method, generate, args, settings, extra_columns=(), splice=True):
    """Run one method over every clip and seed in the clip list.

    generate(clip, clip_path, row, seed) -> (audio, info)
        clip, clip_path  the TransitionClip and where it's saved (SA3 reads it from disk)
        row              the clip list row: song paths, cue points, tempos, prompt
        audio            (2, n) float32, the method's output
        info             dict. Keys in extra_columns go into runs.csv. "steps", if there, is a list of dicts
                         for steps.csv
    splice=True: audio is the method's output for the standard clip, so only its gap is kept and the
        original context goes back around it (B0, B2, A0, Stage 1).
    splice=False: audio is the method's whole output on its own timeline and gets saved as is, for a method
        whose output can't go back into the standard clip (say one that stretches all of B). info has to
        give "gap_start" and "gap_end" in samples of that output.
    args: the parsed batch_args. settings: the method's own settings, saved in settings.json.
    Returns the method's output folder.
    """
    backend = sa3_backend(settings)
    if args.out:
        out_dir = Path(args.out)
    else:
        out_dir = REPO_DIR / "outputs" / BACKEND_FOLDERS.get(backend, "") / time.strftime("%Y%m%d-%H%M%S")
    check_one_backend(out_dir, backend)
    method_dir = out_dir / method
    (out_dir / "inputs").mkdir(parents=True, exist_ok=True)
    method_dir.mkdir(exist_ok=True)
    shutil.copy(args.clip_list, method_dir / "clips.csv")

    all_settings = {"method": method, "clip_list": str(args.clip_list), "seeds": args.seeds,
                    "context_sec": CONTEXT_SEC, "gap_beats": GAP_BEATS, "splice_original_context": splice,
                    **settings}
    settings_path = method_dir / "settings.json"
    if settings_path.exists():
        # a rerun skips finished wavs, so they must have been made with these settings
        old = json.loads(settings_path.read_text())
        new = json.loads(json.dumps(all_settings))
        changed = sorted(k for k in old.keys() & new.keys() - {"seeds", "clip_list"} if old[k] != new[k])
        if changed:
            raise ValueError(f"{method_dir} was run with different {', '.join(changed)}. Use a new --out.")
    with open(settings_path, "w") as f:
        json.dump(all_settings, f, indent=2)

    runs_file, runs_writer = open_csv(method_dir / "runs.csv", RUN_COLUMNS + list(extra_columns) + ["wav"])
    steps_file, steps_writer = None, None

    for row in read_clip_list(args.clip_list):
        song_a = load_audio(REPO_DIR / row["song_a"])
        song_b = load_audio(REPO_DIR / row["song_b"])
        clip = build_clip(song_a, song_b, row["a_cue_out_sec"], row["b_cue_in_sec"], row["bpm_a"], row["bpm_b"])
        gap_sec = (clip.gap_end - clip.gap_start) / SAMPLE_RATE
        clip_path = out_dir / "inputs" / f"{row['clip_id']}.wav"
        save_or_check_input(clip, clip_path)
        print(f"{method} on {row['clip_id']}: {clip.audio.shape[1] / SAMPLE_RATE:.2f} s clip, {gap_sec:.2f} s gap")

        for seed in args.seeds:
            wav_path = method_dir / f"{row['clip_id']}_s{seed}.wav"
            if wav_path.exists():
                print(f"  seed {seed}: already done, skipping")
                continue

            start = time.perf_counter()
            audio, info = generate(clip, clip_path, row, seed)
            seconds = time.perf_counter() - start
            if splice:
                save_wav(wav_path, splice_gap(audio, clip))
                gap_start, gap_end = clip.gap_start, clip.gap_end
            else:
                save_wav(wav_path, audio)
                gap_start, gap_end = info["gap_start"], info["gap_end"]

            runs_writer.writerow({
                "clip_id": row["clip_id"],
                "seed": seed,
                "gap_start": gap_start,
                "gap_end": gap_end,
                "gap_sec": round((gap_end - gap_start) / SAMPLE_RATE, 3),
                "seconds": round(seconds, 2),
                **{column: info[column] for column in extra_columns},
                "wav": str(wav_path.relative_to(out_dir)),
            })
            for step in info.get("steps", []):
                if steps_writer is None:
                    steps_file, steps_writer = open_csv(method_dir / "steps.csv", ["clip_id", "seed"] + list(step))
                steps_writer.writerow({"clip_id": row["clip_id"], "seed": seed, **step})
            runs_file.flush()   # keep the csv files up to date in case the batch gets stopped
            if steps_file is not None:
                steps_file.flush()
            print(f"  seed {seed}: {seconds:.1f} s")

    runs_file.close()
    if steps_file is not None:
        steps_file.close()
    print("saved to", method_dir)
    return method_dir
