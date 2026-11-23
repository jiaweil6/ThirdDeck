# Realism score of every method in an experiment folder against a folder of real DJ transitions, with the
# evaluation pipeline's PaSST embeddings and realism_membership (thirddeck/eval). Only the gaps are scored, read
# from each method's runs.csv. Needs .venv-b1 with hear21passt:
#   .venv-b1/bin/python scripts/score_realism.py outputs/mlx/jamendo --reference data/djmix_ref/g32
# Saves <folder>/realism_scores.csv, one row per run: realistic is 1 if the gap falls inside the reference
# manifold. The realism score of a method is the mean.

import argparse
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
warnings.filterwarnings("ignore")
from thirddeck.audio import load_audio  # noqa: E402
from thirddeck.eval.metrics import realism_membership  # noqa: E402
from thirddeck.eval.pipeline import _PaSSTEmbeddings  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Realism score of every method against real DJ transitions.")
    parser.add_argument("folder", help="experiment folder, the --out of the run scripts")
    parser.add_argument("--reference", required=True, help="folder of real transition wavs (gaps only)")
    parser.add_argument("--neighbors", type=int, default=3, help="k of the realism score")
    args = parser.parse_args()
    folder = Path(args.folder)

    embed = _PaSSTEmbeddings()
    references = sorted(Path(args.reference).glob("*.wav"))
    reference = np.stack([embed(load_audio(path)) for path in references])
    print(len(references), "reference transitions", flush=True)

    rows = []
    for runs_path in sorted(folder.glob("*/runs.csv")):
        method = runs_path.parent.name
        with open(runs_path, newline="") as f:
            runs = list(csv.DictReader(f))
        gaps = [load_audio(folder / run["wav"])[:, int(run["gap_start"]):int(run["gap_end"])] for run in runs]
        realistic = realism_membership(np.stack([embed(gap) for gap in gaps]), reference, k=args.neighbors)
        rows += [{"method": method, "clip_id": run["clip_id"], "seed": run["seed"], "realistic": int(r)}
                 for run, r in zip(runs, realistic)]
        print(f"{method:12s} {len(runs):4d} runs  realism {realistic.mean():.3f}", flush=True)

    with open(folder / "realism_scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", folder / "realism_scores.csv")


if __name__ == "__main__":
    main()
