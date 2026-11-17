# B2, our main baseline: the Levy et al. 2023 transition recipe on SA3 Medium. The gap starts as 15% crossfade
# and 85% noise (their k = 0.85) and gets regenerated with no extra losses. Stage 1 is this plus guidance.
#
# Only the first step is at sigma 0.85. SA3's schedule then goes back up and down again (0.85, 0.98, 0.96,
# 0.91, ..., see build_pingpong_schedule), so the crossfade carries over through the model's first estimate.
# Levy et al. also run their whole schedule after the mixed start (their Algorithm 1).
#
# Run from the repo root with the venv from scripts/setup_sa3_mlx.sh:
#   .venv/bin/python scripts/run_b2.py configs/pilot_clips.csv --seeds 0 1 2 --out outputs/pilot
# Output layout is in thirddeck/batch.py. runs.csv also gets SA3's timings, see TIMING_COLUMNS in thirddeck/sa3.py.

import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.batch import batch_args, run_method  # noqa: E402
from thirddeck.data.clips import DEFAULT_PROMPT  # noqa: E402
from thirddeck.sa3 import CFG, STEPS, TIMING_COLUMNS, generate, sa3_commit, timing_columns  # noqa: E402

METHOD = "B2"
SIGMA = 0.85   # starting noise level, Levy et al.'s k


def generate_b2(clip, clip_path, row, seed):
    audio, timings = generate(clip, clip_path, row["prompt"], seed, SIGMA)
    return audio, timing_columns(timings)


def main():
    args = batch_args("Run B2 on a list of clips.").parse_args()
    settings = {"sigma": SIGMA, "steps": STEPS, "cfg": CFG, "default_prompt": DEFAULT_PROMPT,
                "sa3_commit": sa3_commit()}
    run_method(METHOD, generate_b2, args, settings, extra_columns=TIMING_COLUMNS)


if __name__ == "__main__":
    main()
