# Crops each real DJ transition to the 32 beats around its middle, so the realism reference set has the same
# length as our gaps. Clips shorter than 32 beats are kept whole. Tempo comes from Beat This! (as in make_labels.py).
# Needs Beat This! (.venv-b1, or the Delta env from setup_sa3_cuda.sh):
#   .venv-b1/bin/python scripts/crop_reference.py data/djmix_ref/raw --out data/djmix_ref/g32
# Writes the cropped wavs and crops.csv: file, bpm, steady_beat, seconds kept, whether it was cropped.

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_DIR), str(REPO_DIR / "scripts")]
from make_labels import File2Beats, grid_bpm  # noqa: E402
from thirddeck.audio import load_audio, save_wav  # noqa: E402
from thirddeck.data.clips import GAP_BEATS, SAMPLE_RATE  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Crop reference transitions to 32 beats around their middle.")
    parser.add_argument("folder", help="folder of transition wavs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    beat_tracker = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    rows = []
    for path in sorted(Path(args.folder).glob("*.wav")):
        audio = load_audio(path)
        beats, _ = beat_tracker(str(path))
        bpm, steady = grid_bpm(beats) if len(beats) > 2 else (float("nan"), 0.0)
        if bpm > 200:   # Beat This! counted eighth notes on 7 of the 300 refs (230-280 BPM)
            bpm /= 2
        keep = int(GAP_BEATS * 60 / bpm * SAMPLE_RATE) if np.isfinite(bpm) else audio.shape[1]
        cropped = keep < audio.shape[1]
        if cropped:
            start = (audio.shape[1] - keep) // 2
            audio = audio[:, start:start + keep]
        save_wav(out / path.name, audio)
        rows.append({"file": path.name, "bpm": round(float(bpm), 2), "steady_beat": round(float(steady), 2),
                     "seconds": round(audio.shape[1] / SAMPLE_RATE, 2), "cropped": cropped})
        print(rows[-1])

    with open(out / "crops.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
