# SA3 settings both backends share: MLX on the Mac (thirddeck/sa3.py) and PyTorch on CUDA (thirddeck/sa3_torch.py).
# load_backend() picks one, so the run scripts don't import MLX or torch until they know which.

import importlib
import platform
import subprocess
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
SA3_DIR = REPO_DIR / "external" / "stable-audio-3"

DECODER = "same-l"   # the decoder SA3 uses for Medium
STEPS = 8            # released model is tuned for 8
CFG = 1.0            # no classifier-free guidance, same as the pilot runs

# SA3's timings, as runs.csv columns, all in seconds:
#   dit_load_seconds   loading the DiT. MLX caches one DiT per clip length, torch loads it once
#   sample_seconds     the 8 sampling steps
#   decode_seconds     latents -> audio
TIMING_COLUMNS = ["dit_load_seconds", "sample_seconds", "decode_seconds"]

BACKENDS = {"mlx": "thirddeck.sa3", "torch": "thirddeck.sa3_torch"}


def default_backend():
    return "mlx" if platform.system() == "Darwin" and platform.machine() == "arm64" else "torch"


def load_backend(name=None):
    """The SA3 wrapper module for "mlx" or "torch". None = MLX on Apple Silicon, torch elsewhere."""
    return importlib.import_module(BACKENDS[name or default_backend()])


def add_backend_arg(parser):
    parser.add_argument("--backend", choices=list(BACKENDS), default=default_backend(),
                        help="mlx (Apple Silicon) or torch (CUDA). Default: mlx on a Mac, torch elsewhere")


def add_start_args(parser, sigma):
    parser.add_argument("--sigma", type=float, default=sigma,
                        help="starting noise level; lower keeps more of the start audio (the schedule starts lower too)")
    parser.add_argument("--init", help="method folder (e.g. outputs/mlx/jamendo/B0) whose <clip_id>_s0.wav starts the "
                                       "gap instead of the plain crossfade; it must match the clip outside the gap")


def start_path(args, row, clip_path):
    """The audio SA3 starts the gap from: the clip's own crossfade, or args.init's output for this clip.
    SA3 only reads the audio from this path; splice puts the original context back."""
    return Path(args.init) / f"{row['clip_id']}_s0.wav" if args.init else clip_path


def start_suffix(args, sigma):
    """Method name suffix for a non-default start, e.g. "+B0init+s0.4"; "" for the default."""
    return (f"+{Path(args.init).name}init" if args.init else "") + (f"+s{args.sigma:g}" if args.sigma != sigma else "")


def add_lora_arg(parser):
    parser.add_argument("--lora", help="Stage 2 LoRA checkpoint (.ckpt) to sample with, torch backend only")


def use_lora(args):
    """Have the torch backend load args.lora. Returns the method name suffix, "" without a LoRA."""
    if not args.lora:
        return ""
    if args.backend != "torch":
        raise SystemExit("--lora needs --backend torch")
    load_backend("torch").LORA = args.lora
    return "+LoRA"


def sa3_commit():
    """Short hash of the SA3 checkout, saved with every run's settings."""
    return subprocess.run(["git", "-C", str(SA3_DIR), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def timing_columns(timings):
    """SA3's timings dict (milliseconds) -> the TIMING_COLUMNS values in seconds."""
    return {"dit_load_seconds": round(timings.get("dit_load_ms", 0) / 1000, 2),
            "sample_seconds": round(timings.get("sample_ms", 0) / 1000, 2),
            "decode_seconds": round(timings.get("decode_ms", 0) / 1000, 2)}
