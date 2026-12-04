# Builds the demo page's audio and data from the hybrid test run (outputs/cuda/hybrid), from the repo root:
#   .venv/bin/python website/scripts/build_demo.py
# Writes website/public/audio/*.mp3 and website/src/data/demo.json. Examples: the first pair per tempo x key cell
# whose songs all allow derivatives (licences from the Jamendo API, cached in songs.json), both cue modes, seed 0.
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
SITE = REPO / "website"
sys.path.insert(0, str(REPO))
from thirddeck.eval.metrics import target_beat_times  # noqa: E402

RUN = REPO / "outputs/cuda/hybrid"
SCORES = REPO / "results/hybrid/jamendo_l4/quick_scores.csv"
PAIRS = ["tempo_near_key_near_03", "tempo_near_key_far_05", "tempo_far_key_near_01", "tempo_far_key_far_05"]
MODES = ["full", "party"]
METHODS = [  # (id, folder in the run, label, short note)
    ("b0", "B0", "Crossfade (B0)", "Both songs time-stretched onto the tempo ramp and crossfaded. No AI."),
    ("b2", "B2", "SA3 baseline (B2)", "Stable Audio 3 regenerates a crossfade buried in 85% noise (Levy et al.)"),
    ("stage1", "B2+loud+key", "Stage 1: loud + key", "B2, nudged by our loudness and key losses at every step"),
    ("final", "DITTO+loud+key-kw0.1+B0init+s0.3", "Final: loud + key via DITTO",
     "Our loudness and key losses again, started from the crossfade at 30% noise. DITTO tunes SA3's noise to lower them."),
]
BINS = 600
SCRATCH = ("tempo_far_key_near_01_full", 2.0, 3.6)  # clip, seconds into G, length


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def peaks(wav):
    audio, sr = sf.read(wav, always_2d=True)
    mono = np.abs(audio.mean(axis=1))
    edges = np.linspace(0, len(mono), BINS + 1).astype(int)
    return np.array([mono[a:b].max() for a, b in zip(edges[:-1], edges[1:])]), len(mono) / sr, sr


def main():
    songs = json.loads((SITE / "scripts/songs.json").read_text())
    clips = {r["clip_id"]: r for r in read_csv(REPO / "configs/jamendo_clips.csv")}
    scores = {(r["method"], r["clip_id"]): r for r in read_csv(SCORES) if r["seed"] == "0"}
    audio_dir = SITE / "public/audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for old in audio_dir.glob("*.mp3"):
        old.unlink()

    examples = []
    for pair in PAIRS:
        for mode in MODES:
            clip_id = f"{pair}_{mode}"
            info = clips[clip_id]
            song_ids = [Path(info[k]).stem for k in ("song_a", "song_b")]
            for s in song_ids:
                assert "nd" not in songs[s]["licence"].split("/")[0], f"{s} does not allow derivatives"
            gaps, lanes, raw = set(), [], []
            for mid, folder, label, note in METHODS:
                run = next(r for r in read_csv(RUN / folder / "runs.csv") if r["clip_id"] == clip_id and r["seed"] == "0")
                wav = RUN / folder / f"{clip_id}_s0.wav"
                p, duration, sr = peaks(wav)
                gaps.add((int(run["gap_start"]), int(run["gap_end"]), sr))
                raw.append(p)
                out = audio_dir / f"{clip_id}_{mid}.mp3"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-codec:a", "libmp3lame", "-b:a", "160k",
                                str(out)], check=True)
                s = scores[(folder, clip_id)]
                lanes.append({"id": mid, "file": out.name, "duration": round(duration, 3),
                              "beat_f1": float(s["beat_f1"]), "key_acc": float(s["key_acc"]),
                              "dropout": int(float(s["dropout"]))})
            assert len(gaps) == 1, f"{clip_id}: methods disagree on the gap {gaps}"
            gap_start, gap_end, sr = gaps.pop()
            g0, g1 = gap_start / sr, gap_end / sr
            beats = g0 + target_beat_times(g1 - g0, float(info["bpm_a"]), float(info["bpm_b"]))
            assert len(beats) == 32 and g0 <= beats[0] and beats[-1] < g1, f"{clip_id}: beats outside G"
            top = max(p.max() for p in raw)   # one scale per clip, so quieter methods and dropouts show as they are
            for lane, p in zip(lanes, raw):
                lane["peaks"] = [round(float(v / top), 3) for v in p]
            examples.append({
                "id": clip_id, "pair": pair, "mode": mode,
                "tempo": "far" if pair.startswith("tempo_far") else "near",
                "key": "far" if "key_far" in pair else "near",
                "gap": [round(g0, 3), round(g1, 3)], "beats": [round(float(b), 3) for b in beats],
                "a": {**songs[song_ids[0]], "id": song_ids[0], "bpm": round(float(info["bpm_a"]), 1), "key": info["key_a"]},
                "b": {**songs[song_ids[1]], "id": song_ids[1], "bpm": round(float(info["bpm_b"]), 1), "key": info["key_b"]},
                "lanes": lanes,
            })
            print(clip_id, f"G {g0:.2f}-{g1:.2f} s", " ".join(f"{l['id']}:{l['beat_f1']:.2f}/{l['key_acc']:.2f}" for l in lanes))

    # the hero's scratch easter egg: two turns (3.6 s) from inside the final method's G
    clip_id, offset, length = SCRATCH
    start = next(e for e in examples if e["id"] == clip_id)["gap"][0] + offset
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", str(length),
                    "-i", str(RUN / METHODS[-1][1] / f"{clip_id}_s0.wav"), "-codec:a", "libmp3lame", "-b:a", "128k",
                    str(audio_dir / "scratch.mp3")], check=True)

    methods = [{"id": m, "label": label, "note": note} for m, _, label, note in METHODS]
    (SITE / "src/data").mkdir(exist_ok=True)
    (SITE / "src/data/demo.json").write_text(json.dumps({"methods": methods, "examples": examples}))
    assert all((audio_dir / l["file"]).exists() for e in examples for l in e["lanes"])
    print(len(examples), "examples,", sum(len(e["lanes"]) for e in examples), "mp3s")


if __name__ == "__main__":
    main()
