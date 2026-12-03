# B2, our main baseline: the Levy et al. 2023 transition recipe on SA3 Medium. The gap starts as 15% crossfade
# and 85% noise (their k = 0.85) and gets regenerated with no extra losses. Stage 1 is this plus guidance.
#
# Only the first step is at sigma 0.85. SA3's schedule then goes back up and down again (0.85, 0.98, 0.96,
# 0.91, ..., see build_pingpong_schedule), so the crossfade carries over through the model's first estimate.
# Levy et al. also run their whole schedule after the mixed start (their Algorithm 1).
#
# Run from the repo root, with the venv from scripts/setup_sa3_mlx.sh on a Mac or setup_sa3_cuda.sh on a GPU:
#   .venv/bin/python scripts/run_b2.py configs/pilot_clips.csv --seeds 0 1 2 --out outputs/pilot
# Output layout is in thirddeck/batch.py. runs.csv also gets SA3's timings, see TIMING_COLUMNS in thirddeck/sa3_common.py.

import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.batch import batch_args, run_method  # noqa: E402
from thirddeck.data.clips import DEFAULT_PROMPT  # noqa: E402
from thirddeck.sa3_common import (  # noqa: E402
    CFG, STEPS, TIMING_COLUMNS, add_backend_arg, add_lora_arg, add_start_args, load_backend, sa3_commit, start_path,
    start_suffix, timing_columns, use_lora)

METHOD = "B2"
SIGMA = 0.85   # starting noise level, Levy et al.'s k


def main():
    parser = batch_args("Run B2 on a list of clips.")
    add_backend_arg(parser)
    add_lora_arg(parser)
    add_start_args(parser, SIGMA)
    args = parser.parse_args()
    sa3 = load_backend(args.backend)
    method = METHOD + start_suffix(args, SIGMA) + use_lora(args)

    def generate_b2(clip, clip_path, row, seed):
        audio, timings = sa3.generate(clip, start_path(args, row, clip_path), row["prompt"], seed, args.sigma)
        return audio, timing_columns(timings)

    settings = {"sigma": args.sigma, "steps": STEPS, "cfg": CFG, "default_prompt": DEFAULT_PROMPT,
                "sa3_commit": sa3_commit(), "backend": args.backend, "lora": args.lora, "init": args.init}
    run_method(method, generate_b2, args, settings, extra_columns=TIMING_COLUMNS)


if __name__ == "__main__":
    main()
