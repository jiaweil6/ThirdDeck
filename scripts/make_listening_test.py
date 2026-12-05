# Cuts blind A/B excerpts for the poster-session listening test, from the repo root:
#   .venv/bin/python scripts/make_listening_test.py
# 16 trials: the final method against the crossfade (B0) and against SA3 alone (B2), on the 8 licence-checked
# examples of the demo page, seed 1 (not on the page; B0 has no seed). Each excerpt is 3 s before the transition G,
# G, and 3 s after, faded at the ends and matched in loudness, since listeners prefer the louder clip. A voice (macOS
# `say`) says "start" over song A, ending as G starts, and "end" over song B just after it; G itself is untouched.
# Writes outputs/listening_test/: clips/tNN_{a,b}.mp3 to upload, do_not_upload/answer_key.csv, and a zip of both.
import csv
import json
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "outputs/cuda/hybrid"
OUT = REPO / "outputs/listening_test"
FINAL = "DITTO+loud+key-kw0.1+B0init+s0.3"
OTHERS = {"b0": "B0", "b2": "B2"}
SEED = 1
CONTEXT, FADE, TARGET_LUFS = 3.0, 0.05, -20.0
VOICE, VOICE_PEAK, DUCK_DB = "Samantha", 0.6, -8.0   # cue voice, its peak level, music level under it


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_row(folder, clip_id):
    seed = "0" if folder == "B0" else str(SEED)  # B0 is deterministic and ran once
    return next(r for r in read_csv(RUN / folder / "runs.csv") if r["clip_id"] == clip_id and r["seed"] == seed)


def clock(t):
    """Seconds as m:ss, rounded to the nearest second, as an audio player shows it."""
    t = round(t)
    return f"{t // 60}:{t % 60:02d}"


def cue(word, sr, tmp):
    """A spoken cue word at the clips' rate, stereo, silence trimmed, peak at VOICE_PEAK."""
    aiff, wav = tmp.with_suffix(".aiff"), tmp.with_suffix(".cue.wav")
    subprocess.run(["say", "-v", VOICE, "-o", str(aiff), word], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(aiff), "-ar", str(sr), "-ac", "2", "-af",
                    "silenceremove=start_periods=1:start_threshold=-50dB,areverse,"
                    "silenceremove=start_periods=1:start_threshold=-50dB,areverse", str(wav)], check=True)
    v, _ = sf.read(wav, always_2d=True)
    aiff.unlink()
    wav.unlink()
    return v * (VOICE_PEAK / np.abs(v).max())


def add_cues(x, sr, gs, ge, cues):
    """Mix "start" so it ends just before sample gs and "end" just after ge, ducking the music under each word."""
    start, end = cues
    spans = [(gs - int(0.05 * sr) - len(start), start), (ge + int(0.1 * sr), end)]
    n = int(0.03 * sr)
    for at, v in spans:
        assert at >= 0 and at + len(v) <= len(x), "cue does not fit in the context"
        assert at + len(v) <= gs or at >= ge, "cue would overlap the transition"
        duck = np.ones(len(x))
        lo, hi = max(at - n, 0), min(at + len(v) + n, len(x))
        duck[lo:hi] = 10 ** (DUCK_DB / 20)
        ramp = np.linspace(1, 10 ** (DUCK_DB / 20), n)
        duck[lo:lo + n] = ramp[: duck[lo:lo + n].size]
        duck[hi - n:hi] = ramp[::-1][: duck[hi - n:hi].size]
        x = x * duck[:, None]
        x[at:at + len(v)] += v
    return x


def loudness(path):
    """Integrated loudness (LUFS) from ffmpeg's EBU R128 meter."""
    log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", log)[-1])


def excerpt(folder, clip_id, out_mp3, tmp_wav, cues):
    row = run_row(folder, clip_id)
    audio, sr = sf.read(RUN / folder / Path(row["wav"]).name, always_2d=True)
    assert sr == 44100, "the cues are made at 44.1 kHz"
    g0, g1 = int(row["gap_start"]), int(row["gap_end"])
    a, b = max(0, g0 - int(CONTEXT * sr)), min(len(audio), g1 + int(CONTEXT * sr))
    x = audio[a:b].copy()
    n = int(FADE * sr)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))[:, None]
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    sf.write(tmp_wav, x, sr)
    gain_db = TARGET_LUFS - loudness(tmp_wav)
    peak = np.abs(x).max() * 10 ** (gain_db / 20)
    if peak > 0.97:  # never clip: give up a little loudness instead
        gain_db -= 20 * np.log10(peak / 0.97)
    y = add_cues(x * 10 ** (gain_db / 20), sr, g0 - a, g1 - a, cues)
    if np.abs(y).max() > 0.99:
        y *= 0.99 / np.abs(y).max()
    sf.write(tmp_wav, y, sr)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", "192k",
                    str(out_mp3)], check=True)
    return {"gap": (g0, g1), "start_sec": round(a / sr, 3), "end_sec": round(b / sr, 3), "gain_db": round(gain_db, 2),
            "g_from": (g0 - a) / sr, "g_to": (g1 - a) / sr}


def main():
    demo = json.loads((REPO / "website/src/data/demo.json").read_text())
    examples = demo["examples"]
    scores = {(r["method"], r["clip_id"], r["seed"]): r for r in read_csv(REPO / "results/hybrid/jamendo_l4/quick_scores.csv")}
    rng = np.random.default_rng(423)

    trials = []
    for key, folder in OTHERS.items():
        final_first = set(rng.permutation(len(examples))[: len(examples) // 2])  # final is clip A in half of them
        for i, ex in enumerate(examples):
            pair = [FINAL, folder] if i in final_first else [folder, FINAL]
            trials.append({"comparison": f"final_vs_{key}", "example": ex, "methods": pair})
    order = rng.permutation(len(trials))  # trial numbers say nothing about the comparison

    clips = OUT / "clips"
    key_dir = OUT / "do_not_upload"
    for d in (clips, key_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()
    tmp = OUT / "tmp.wav"
    cues = (cue("start", 44100, tmp), cue("end", 44100, tmp))
    rows = []
    for number, idx in enumerate(order, start=1):
        t = trials[idx]
        ex = t["example"]
        info = {}
        for side, folder in zip("ab", t["methods"]):
            info[side] = excerpt(folder, ex["id"], clips / f"t{number:02d}_{side}.mp3", tmp, cues)
        assert info["a"]["gap"] == info["b"]["gap"], f"{ex['id']}: methods disagree on the gap"
        row = {"trial": f"t{number:02d}", "comparison": t["comparison"], "clip_id": ex["id"], "mode": ex["mode"],
               "tempo": ex["tempo"], "key": ex["key"], "song_a": f"{ex['a']['title']} ({ex['a']['artist']})",
               "song_b": f"{ex['b']['title']} ({ex['b']['artist']})"}
        for side, folder in zip("ab", t["methods"]):
            seed = "0" if folder == "B0" else str(SEED)
            s = scores[(folder, ex["id"], seed)]
            row.update({f"method_{side}": "final" if folder == FINAL else folder, f"seed_{side}": seed,
                        f"beat_f1_{side}": s["beat_f1"], f"key_acc_{side}": s["key_acc"], f"dropout_{side}": s["dropout"],
                        f"gain_db_{side}": info[side]["gain_db"]})
        row.update({"excerpt_start_sec": info["a"]["start_sec"], "excerpt_end_sec": info["a"]["end_sec"],
                    "transition_shown": f"{clock(info['a']['g_from'])} – {clock(info['a']['g_to'])}"})
        rows.append(row)
    tmp.unlink()

    with open(key_dir / "answer_key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with zipfile.ZipFile(OUT / "thirddeck_listening_test.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(clips.glob("*.mp3")) + [key_dir / "answer_key.csv"]:
            z.write(p, p.relative_to(OUT))
    final_a = sum(r["method_a"] == "final" for r in rows)
    print(f"{len(rows)} trials, {len(list(clips.glob('*.mp3')))} clips; final is clip A in {final_a} of {len(rows)}")


if __name__ == "__main__":
    main()
