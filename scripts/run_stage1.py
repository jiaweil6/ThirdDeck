# Stage 1: B2's start, plus a guidance step at the first 7 of the 8 steps. B2+loud pushes up any 400 ms window of
# the gap quieter than the context's median minus --delta-db. With --key it's B2+loud+key, which also pulls each
# bar's key from A's to B's. The clip list then needs key_a and key_b columns, like "A minor".
# See thirddeck/guidance/sampler.py for what the guidance does.
#
# Run from the repo root with the venv from scripts/setup_sa3_mlx.sh. Use the same --out and seeds as
# run_b2.py so each B2+loud output has a B2 output with the same seed next to it:
#   .venv/bin/python scripts/run_stage1.py configs/pilot_clips.csv --seeds 0 1 2 --out outputs/pilot
#   .venv/bin/python scripts/run_stage1.py configs/pilot_clips.csv --xi 0.1 --delta-db 3 --out outputs/pilot-xi0.1
#   .venv/bin/python scripts/run_stage1.py configs/pilot_clips.csv --key --seeds 0 1 2 --out outputs/pilot
# Then scripts/score_loudness.py scores B2, A0 and B2+loud the same way.
#
# Output layout is in thirddeck/batch.py. runs.csv also gets SA3's timings (TIMING_COLUMNS in thirddeck/sa3.py) and
#   guidance_seconds   time spent on guidance, the decode + gradient at each guided step
# steps.csv has one row per guided step: each loss before the nudge and how long the step took.

import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.batch import batch_args, run_method  # noqa: E402
from thirddeck.data.clips import DEFAULT_PROMPT  # noqa: E402
from thirddeck.guidance.losses import BAR_BEATS, CHROMA_FFT, CHROMA_LOW_HZ, DELTA_DB, KAPPA, WINDOW_SEC  # noqa: E402
from thirddeck.guidance.sampler import CONTEXT_FRAMES, GUIDED_STEPS, XI, guided_generate  # noqa: E402
from thirddeck.sa3 import CFG, STEPS, TIMING_COLUMNS, sa3_commit, timing_columns  # noqa: E402

SIGMA = 0.85        # same start as B2
KEY_WEIGHT = 1.0    # lambda_3, with lambda_1 = 1. Placeholder until it's tuned on validation pairs


def main():
    parser = batch_args("Run B2+loud (Stage 1, loudness loss) on a list of clips.")
    parser.add_argument("--xi", type=float, default=XI, help="guidance step size, RMS change per latent entry")
    parser.add_argument("--delta-db", type=float, default=DELTA_DB,
                        help="threshold = context median loudness minus this many dB")
    parser.add_argument("--key", action="store_true", help="add the key loss")
    parser.add_argument("--key-weight", type=float, default=KEY_WEIGHT)
    parser.add_argument("--kappa", type=float, default=KAPPA, help="softmax temperature of the key loss")
    parser.add_argument("--key-schedule", choices=["step", "linear"], default="step",
                        help="switch keys at the middle bar, or fade between them")
    parser.add_argument("--key-low-hz", type=float, default=CHROMA_LOW_HZ,
                        help="lowest frequency the key loss's chroma uses. Pitch below ~100 Hz is coarse at this FFT size")
    parser.add_argument("--key-smooth", action="store_true", help="smoother chroma for a denser key gradient")
    parser.add_argument("--key-steps", type=int, nargs="+", help="guided steps the key loss applies at, default all")
    parser.add_argument("--key-xi", type=float,
                        help="give the key loss its own nudge with this step size, instead of adding it to loudness")
    args = parser.parse_args()

    def generate_stage1(clip, clip_path, row, seed):
        key = None
        if args.key:
            key = {"key_a": row["key_a"], "key_b": row["key_b"], "bpm_a": row["bpm_a"], "bpm_b": row["bpm_b"],
                   "weight": args.key_weight, "kappa": args.kappa, "schedule": args.key_schedule,
                   "low_hz": args.key_low_hz, "smooth": args.key_smooth, "steps": args.key_steps,
                   "xi": args.key_xi}
        audio, timings, step_log = guided_generate(clip, clip_path, row["prompt"], seed, sigma=SIGMA,
                                                   xi=args.xi, delta_db=args.delta_db, key=key)
        info = timing_columns(timings)
        info["guidance_seconds"] = round(sum(step["seconds"] for step in step_log), 2)
        info["steps"] = step_log
        return audio, info

    settings = {"sigma": SIGMA, "xi": args.xi, "delta_db": args.delta_db, "guided_steps": GUIDED_STEPS,
                "loudness_window_sec": WINDOW_SEC, "context_frames": CONTEXT_FRAMES, "steps": STEPS,
                "cfg": CFG, "default_prompt": DEFAULT_PROMPT, "sa3_commit": sa3_commit()}
    method = "B2+loud"
    if args.key:
        method += "+key"
        settings.update(key_weight=args.key_weight, kappa=args.kappa, key_schedule=args.key_schedule,
                        key_low_hz=args.key_low_hz, key_smooth=args.key_smooth, key_steps=args.key_steps,
                        key_xi=args.key_xi, bar_beats=BAR_BEATS, chroma_fft=CHROMA_FFT)
    run_method(method, generate_stage1, args, settings, extra_columns=TIMING_COLUMNS + ["guidance_seconds"])


if __name__ == "__main__":
    main()
