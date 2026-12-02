# The eval pipeline's key accuracy with madmom's CNN key recogniser in place of Essentia. Same bars, same targets.
# Also scores each half of the gap as one segment. Recovered from the session that made results/stage1/jamendo_mlx/madmom_key_scores_*.csv.
#   .venv-b1/bin/python scripts/score_madmom_key.py outputs/mlx/jamendo B2+loud+key
# Run from the repo root with .venv-b1.
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from madmom.features.key import CNNKeyRecognitionProcessor, key_prediction_to_label  # noqa: E402
from thirddeck.audio import load_audio  # noqa: E402
from thirddeck.eval import pipeline as p  # noqa: E402
from thirddeck.eval.metrics import key_identity  # noqa: E402

experiment, methods = Path(sys.argv[1]).resolve(), sys.argv[2:]
recogniser = CNNKeyRecognitionProcessor()


def madmom_key(audio, standard=None):
    mono = np.mean(audio, axis=0).astype(np.float32)
    return key_identity(key_prediction_to_label(recogniser(mono)))


p._estimate_key = madmom_key   # _key_bar_scores calls this for every bar
rows = []
for method in methods:
    for metadata in p._read_method(experiment / method, experiment):
        run = metadata["run"]
        audio = load_audio(metadata["audio_path"])
        gap = audio[:, metadata["gap_start"]:metadata["gap_end"]]
        item = {**metadata, "audio": audio, "gap": gap}
        targets = p._key_targets(item, None, 12.0)   # from the clip list's key_a and key_b
        correct, total = p._key_bar_scores(item, None, targets)
        half = gap.shape[1] // 2
        halves = [madmom_key(gap[:, :half]) == targets[0], madmom_key(gap[:, half:]) == targets[-1]]
        rows.append({"method": method, "clip_id": run["clip_id"], "seed": run["seed"],
                     "madmom_key_accuracy": round(correct / total, 6), "madmom_halves_correct": sum(halves)})
        print(method, len(rows), flush=True)
    print(method, "done", flush=True)

with open(experiment / f"madmom_key_scores_{'_'.join(methods).replace('+', 'p')}.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("saved", experiment / "madmom_key_scores.csv")
