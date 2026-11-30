# Song labels in the team doc's template (labels/songs/<track_id>.json), from Lehao's features.json plus what it
# doesn't have yet: beat and downbeat times (Beat This!, same settings as his), a tempo from the whole beat grid,
# and an edma key (Essentia). Sections and their loudness are his.
# Needs .venv-b1 (torch, Beat This!, Essentia):
#   .venv-b1/bin/python scripts/make_labels.py data/jamendo/features.json --audio data/jamendo

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import load_audio  # noqa: E402

warnings.filterwarnings("ignore")
from beat_this.inference import File2Beats  # noqa: E402


def grid_bpm(beats):
    """Tempo from the mean of the beat gaps near the median gap, so it isn't stuck on Beat This!'s 20 ms frames.
    Returns (bpm, steady): steady is the share of gaps within 10% of the median."""
    gaps = np.diff(beats)
    median = np.median(gaps)
    near = gaps[np.abs(gaps - median) < 0.1 * median]
    if len(near) == 0:
        return 60 / median, 0.0
    return 60 / near.mean(), len(near) / len(gaps)


def main():
    parser = argparse.ArgumentParser(description="Make song labels from Lehao's features.json.")
    parser.add_argument("features")
    parser.add_argument("--audio", required=True, help="folder the features.json audio paths are relative to")
    parser.add_argument("--out", default=REPO_DIR / "labels" / "songs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import essentia.standard as es  # here so crop_reference.py can import this file without Essentia

    beat_tracker = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    key_extractor = es.KeyExtractor(profileType="edma", sampleRate=44100)
    with open(args.features) as f:
        tracks = json.load(f)

    for track in tracks:
        track_id = track["track_id"]
        path = Path(args.audio) / track["audio_path"].replace("\\", "/")
        beats, downbeats = beat_tracker(str(path))
        key, scale, strength = key_extractor(load_audio(path).mean(axis=0))
        bpm, steady = grid_bpm(beats)
        labels = {
            "track_id": track_id,
            "path": str(path.resolve().relative_to(REPO_DIR)),
            "duration_sec": track["duration_seconds"],
            "tags": track["tags"],
            "bpm": round(float(bpm), 3),
            "steady_beat": round(float(steady), 3),   # low means no clear beat (ambient, breaks)
            "beats": [round(float(b), 3) for b in beats],
            "downbeats": [round(float(b), 3) for b in downbeats],
            "key": {"key": key, "scale": scale, "strength": round(float(strength), 3)},
            "key_lehao": track["features"]["key"],   # his bgate key, kept for comparison
            "sections": [{"start": part["start_seconds"], "end": part["end_seconds"], "label": part["label"],
                          "loudness_lufs": part["features"]["loudness_lufs"]} for part in track["parts_of_song"]],
        }
        with open(out / f"{track_id}.json", "w") as f:
            json.dump(labels, f)
        print(f"{track_id}: {labels['bpm']:.2f} BPM (his {track['features']['tempo_bpm']:.2f}), "
              f"{key} {scale} (his {track['features']['key']['key']} {track['features']['key']['scale']})")


if __name__ == "__main__":
    main()
