# A0: B2 started from pure noise instead of the noised crossfade, i.e. plain SA3 inpainting. It tests whether
# B2's crossfade start helps. In the pilot it did: 7 of 16 A0 runs had at least 0.5 s of silence, 2 of 16 B2 runs.
#
# Run from the repo root with the venv from scripts/setup_sa3_mlx.sh:
#   .venv/bin/python scripts/run_a0.py configs/pilot_clips.csv --seeds 0 1 2 --out outputs/pilot
# Output layout is in thirddeck/batch.py. runs.csv also gets SA3's timings, see TIMING_COLUMNS in thirddeck/sa3.py.

import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.batch import batch_args, run_method  # noqa: E402
from thirddeck.data.clips import DEFAULT_PROMPT  # noqa: E402
from thirddeck.sa3 import CFG, STEPS, TIMING_COLUMNS, generate, sa3_commit, timing_columns  # noqa: E402

METHOD = "A0"
SIGMA = 1.0   # pure noise, so SA3 doesn't use the crossfade at all (it only sees the context)


def generate_a0(clip, clip_path, row, seed):
    audio, timings = generate(clip, clip_path, row["prompt"], seed, SIGMA)
    return audio, timing_columns(timings)


def main():
    args = batch_args("Run A0 on a list of clips.").parse_args()
    settings = {"sigma": SIGMA, "steps": STEPS, "cfg": CFG, "default_prompt": DEFAULT_PROMPT,
                "sa3_commit": sa3_commit()}
    run_method(METHOD, generate_a0, args, settings, extra_columns=TIMING_COLUMNS)


if __name__ == "__main__":
    main()
