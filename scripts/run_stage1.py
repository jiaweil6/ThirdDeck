# B2+loud: Stage 1 with only the loudness loss so far. B2's start, plus a guidance step at the first 7 of the
# 8 steps that pushes up any 400 ms window of the gap quieter than the context's median minus --delta-db.
# See thirddeck/guidance/sampler.py for what the guidance does.
#
# Run from the repo root with the venv from scripts/setup_sa3_mlx.sh. Use the same --out and seeds as
# run_b2.py so each B2+loud output has a B2 output with the same seed next to it:
#   .venv/bin/python scripts/run_stage1.py configs/pilot_clips.csv --seeds 0 1 2 --out outputs/pilot
#   .venv/bin/python scripts/run_stage1.py configs/pilot_clips.csv --xi 0.1 --delta-db 3 --out outputs/pilot-xi0.1
# Then scripts/score_loudness.py scores B2, A0 and B2+loud the same way.
#
# Output layout is in thirddeck/batch.py. runs.csv also gets SA3's timings (TIMING_COLUMNS in thirddeck/sa3.py) and
#   guidance_seconds   time spent on guidance, the decode + gradient at each guided step
# steps.csv has one row per guided step: the loss before the nudge and how long the step took.

import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.batch import batch_args, run_method  # noqa: E402
from thirddeck.data.clips import DEFAULT_PROMPT  # noqa: E402
from thirddeck.guidance.losses import DELTA_DB, WINDOW_SEC  # noqa: E402
from thirddeck.guidance.sampler import CONTEXT_FRAMES, GUIDED_STEPS, XI, guided_generate  # noqa: E402
from thirddeck.sa3 import CFG, STEPS, TIMING_COLUMNS, sa3_commit, timing_columns  # noqa: E402

METHOD = "B2+loud"
SIGMA = 0.85   # same start as B2


def main():
    parser = batch_args("Run B2+loud (Stage 1, loudness loss) on a list of clips.")
    parser.add_argument("--xi", type=float, default=XI, help="guidance step size, RMS change per latent entry")
    parser.add_argument("--delta-db", type=float, default=DELTA_DB,
                        help="threshold = context median loudness minus this many dB")
    args = parser.parse_args()

    def generate_b2_loud(clip, clip_path, row, seed):
        audio, timings, step_log = guided_generate(clip, clip_path, row["prompt"], seed, sigma=SIGMA,
                                                   xi=args.xi, delta_db=args.delta_db)
        info = timing_columns(timings)
        info["guidance_seconds"] = round(sum(step["seconds"] for step in step_log), 2)
        info["steps"] = step_log
        return audio, info

    settings = {"sigma": SIGMA, "xi": args.xi, "delta_db": args.delta_db, "guided_steps": GUIDED_STEPS,
                "loudness_window_sec": WINDOW_SEC, "context_frames": CONTEXT_FRAMES, "steps": STEPS,
                "cfg": CFG, "default_prompt": DEFAULT_PROMPT, "sa3_commit": sa3_commit()}
    run_method(METHOD, generate_b2_loud, args, settings, extra_columns=TIMING_COLUMNS + ["guidance_seconds"])


if __name__ == "__main__":
    main()
