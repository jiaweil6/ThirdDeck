# DITTO (Novack et al. 2024) on a list of clips: B2's start, then Adam on SA3's noises (the start noise and the 7
# re-noise draws) against the Stage 1 losses of the final sample, summed with weight 1. See thirddeck/guidance/ditto.py.
# Same output layout as run_stage1.py, so score_quick.py and the eval pipeline read it. CUDA only.
#   python scripts/run_ditto.py configs/jamendo_val_clips.csv --key-low-hz 100 --out outputs/cuda/val-ditto
#   python scripts/run_ditto.py configs/jamendo_val_clips.csv --beat --key-low-hz 100 --out outputs/cuda/val-ditto
# steps.csv gets one row per Adam iteration: each loss, the gradient norm, the time and peak memory.

import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.batch import batch_args, run_method  # noqa: E402
from thirddeck.data.clips import DEFAULT_PROMPT  # noqa: E402
from thirddeck.guidance import losses_torch  # noqa: E402
from thirddeck.guidance.ditto import make_ditto_sampler  # noqa: E402
from thirddeck.guidance.guides import XI, make_guides  # noqa: E402
from thirddeck.guidance.losses import CHROMA_LOW_HZ, DELTA_DB, KAPPA  # noqa: E402
from thirddeck.sa3_common import (  # noqa: E402
    CFG, STEPS, TIMING_COLUMNS, add_start_args, sa3_commit, start_path, start_suffix, timing_columns)
from thirddeck.sa3_torch import generate, load_model  # noqa: E402

SIGMA = 0.85   # B2's start


def main():
    parser = batch_args("Run DITTO with the Stage 1 losses on a list of clips.")
    parser.add_argument("--iters", type=int, default=20, help="Adam iterations on the noises")
    parser.add_argument("--lr", type=float, default=0.01, help="Adam step size")
    parser.add_argument("--delta-db", type=float, default=DELTA_DB)
    parser.add_argument("--kappa", type=float, default=KAPPA)
    parser.add_argument("--key-low-hz", type=float, default=CHROMA_LOW_HZ)
    parser.add_argument("--key-weight", type=float, default=1.0, help="key loss weight; Adam ignores scale, so 0.1 = loudness 10x")
    parser.add_argument("--beat", action="store_true", help="add the beat loss")
    add_start_args(parser, SIGMA)
    args = parser.parse_args()

    model, _ = load_model()
    model.requires_grad_(False)   # gradients only for the noises
    if args.beat:
        from thirddeck.guidance import beat as beat_module

    def generate_ditto(clip, clip_path, row, seed):
        key = {"key_a": row["key_a"], "key_b": row["key_b"], "bpm_a": row["bpm_a"], "bpm_b": row["bpm_b"],
               "weight": args.key_weight, "kappa": args.kappa, "schedule": "step", "low_hz": args.key_low_hz, "smooth": True,
               "steps": None, "xi": None}   # loudness + key as one summed loss
        beat = None
        if args.beat:
            beat = {"bpm_a": row["bpm_a"], "bpm_b": row["bpm_b"], "xi": XI, "steps": None,
                    "width_sec": beat_module.PULSE_WIDTH_SEC,
                    "phase_sec": beat_module.cue_offset_sec(row["a_cue_out_sec"])}
        guides, _ = make_guides(clip, XI, args.delta_db, key, losses_torch, beat=beat)
        iter_log = []
        audio, timings = generate(clip, start_path(args, row, clip_path), row["prompt"], seed, args.sigma,
                                  sampler=make_ditto_sampler(guides, args.iters, args.lr, iter_log))
        info = timing_columns(timings)
        info["first_loss"] = iter_log[0]["loss"]
        info["last_loss"] = iter_log[-1]["loss"]
        info["peak_gb"] = max(row["peak_gb"] for row in iter_log)
        info["steps"] = iter_log
        return audio, info

    settings = {"sigma": args.sigma, "init": args.init, "iters": args.iters, "lr": args.lr, "delta_db": args.delta_db, "kappa": args.kappa,
                "key_schedule": "step", "key_low_hz": args.key_low_hz, "key_smooth": True, "key_weight": args.key_weight,
                "steps": STEPS, "cfg": CFG, "default_prompt": DEFAULT_PROMPT, "sa3_commit": sa3_commit(),
                "backend": "torch", "lora": None}
    method = "DITTO+loud+key" if args.key_weight == 1 else f"DITTO+loud+key-kw{args.key_weight:g}"
    if args.beat:
        method += "+beat"
        settings.update(beat_width_sec=beat_module.PULSE_WIDTH_SEC, beat_anchor="cue", beat_checkpoint="final0")
    method += start_suffix(args, SIGMA)
    run_method(method, generate_ditto, args, settings,
               extra_columns=TIMING_COLUMNS + ["first_loss", "last_loss", "peak_gb"])


if __name__ == "__main__":
    main()
