# FAD-inf of every method in an experiment folder against a folder of real DJ transitions, with the evaluation
# pipeline's fadtk call (thirddeck/eval). Only the gaps are scored, cut from each method's runs.csv the same way
# score_realism.py does. Needs its own .venv-fad, since fadtk would upgrade .venv-b1's torch and break B1:
#   uv venv --python 3.11 .venv-fad && uv pip install --python .venv-fad/bin/python "fadtk>=1.1.0,<2" scipy \
#       torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0   # newer torchaudio needs torchcodec to load audio
#   .venv-fad/bin/python scripts/score_fad.py outputs/mlx/jamendo --reference data/djmix_split/fad_ref_g32
# Saves <folder>/fad_scores.csv, one row per method. Lower is closer to the real transitions.

import argparse
import csv
import os
import sys
import tempfile
import warnings
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
warnings.filterwarnings("ignore")
# so the pipeline finds this env's fadtk without activating it
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
from thirddeck.audio import load_audio, save_wav  # noqa: E402
from thirddeck.eval.pipeline import _fad_inf, _reference_files  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="FAD-inf of every method against real DJ transitions.")
    parser.add_argument("folder", help="experiment folder, the --out of the run scripts")
    parser.add_argument("--reference", required=True, help="folder of real transition wavs (gaps only)")
    parser.add_argument("--fad-model", default="clap-laion-music", choices=["clap-laion-music", "clap-laion-audio"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    folder = Path(args.folder)
    references = _reference_files(Path(args.reference))

    rows = []
    with tempfile.TemporaryDirectory(prefix="thirddeck-fad-") as temp:
        # staged once, so fadtk embeds the reference once and reuses it for every method
        staged_ref = Path(temp) / "reference"
        staged_ref.mkdir()
        for i, path in enumerate(references):
            save_wav(staged_ref / f"reference_{i:06d}.wav", load_audio(path))
        print(len(references), "reference transitions", flush=True)

        for runs_path in sorted(folder.glob("*/runs.csv")):
            method = runs_path.parent.name
            with open(runs_path, newline="") as f:
                runs = list(csv.DictReader(f))
            staged = Path(temp) / f"method_{len(rows):02d}"
            staged.mkdir()
            for i, run in enumerate(runs):
                gap = load_audio(folder / run["wav"])[:, int(run["gap_start"]):int(run["gap_end"])]
                save_wav(staged / f"sample_{i:06d}.wav", gap)
            try:
                score = round(_fad_inf(staged_ref, staged, args.fad_model, args.workers), 6)
            except ValueError as error:  # too few embedding frames for FAD-inf
                print(f"{method}: skipped, {error}", flush=True)
                score = None
            rows.append({"method": method, "runs": len(runs), "fad_inf": score, "fad_model": args.fad_model,
                         "reference": str(Path(args.reference)), "reference_transitions": len(references)})
            print(f"{method:12s} {len(runs):4d} runs  FAD-inf {score}", flush=True)

    with open(folder / "fad_scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", folder / "fad_scores.csv")


if __name__ == "__main__":
    main()
