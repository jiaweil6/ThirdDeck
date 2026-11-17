# Our wrapper around SA3 Medium's MLX pipeline (optimized/mlx in the SA3 repo). The baseline runs and
# Stage 1 both go through generate() here, so every method gets the same SA3 settings.
#
# Importing this puts SA3's MLX code on sys.path. SA3 lives in external/stable-audio-3 (gitignored),
# cloned at a pinned commit by scripts/setup_sa3_mlx.sh. Needs Apple Silicon.

import subprocess
import sys
from pathlib import Path

import mlx.core as mx

REPO_DIR = Path(__file__).resolve().parent.parent
SA3_DIR = REPO_DIR / "external" / "stable-audio-3"
MLX_DIR = SA3_DIR / "optimized" / "mlx"
if not MLX_DIR.is_dir():
    raise ImportError(f"SA3 not found at {SA3_DIR}, run scripts/setup_sa3_mlx.sh")
sys.path[:0] = [str(MLX_DIR), str(MLX_DIR / "scripts")]

import sa3_gradio  # noqa: E402
from sa3_gradio import get_decoder, run_generation  # noqa: E402
from models.defs.sa3_pipeline import patched_decode  # noqa: E402

from thirddeck.data.clips import SAMPLE_RATE  # noqa: E402

DECODER = "same-l"   # the decoder SA3 uses for Medium
STEPS = 8            # released model is tuned for 8
CFG = 1.0            # no classifier-free guidance, same as the pilot runs

# SA3's own timings, as runs.csv columns, all in seconds:
#   dit_load_seconds   loading the DiT. SA3 caches one DiT per clip length (the RoPE length is baked in
#                      at load), so this is nonzero for every new clip length
#   sample_seconds     the 8 sampling steps
#   decode_seconds     latents -> audio
TIMING_COLUMNS = ["dit_load_seconds", "sample_seconds", "decode_seconds"]


def sa3_commit():
    """Short hash of the SA3 checkout, saved with every run's settings."""
    return subprocess.run(["git", "-C", str(SA3_DIR), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def timing_columns(timings):
    """SA3's timings dict (milliseconds) -> the TIMING_COLUMNS values in seconds."""
    return {"dit_load_seconds": round(timings.get("dit_load_ms", 0) / 1000, 2),
            "sample_seconds": round(timings.get("sample_ms", 0) / 1000, 2),
            "decode_seconds": round(timings.get("decode_ms", 0) / 1000, 2)}


def generate(clip, clip_path, prompt, seed, sigma, sampler=None):
    """Regenerate the gap of `clip` with SA3 Medium.

    sigma = 1.0 starts the gap from pure noise (A0). With sigma < 1 the clip is also passed as the
    a2a init, so the first step starts from latents * (1 - sigma) + noise * sigma, a noised version
    of the crossfade (B2). Either way the model sees the context through SA3's inpainting
    conditioning, and SA3 pastes the clip's context latents back after the last step.

    sampler: a stand-in for SA3's sample_flow_pingpong, used for this call only. Stage 1 passes its
    guided sampler here (thirddeck/guidance/sampler.py). None = SA3's own.

    clip_path must be clip.audio saved as a wav, since run_generation reads audio from disk.
    Returns SA3's (2, n) float32 output cut to the clip's length, and SA3's timings dict.
    """
    n_samples = clip.audio.shape[1]
    extra = {}
    if sigma < 1.0:
        extra["a2a_audio_path"] = str(clip_path)

    original_sampler = sa3_gradio.sample_flow_pingpong
    if sampler is not None:
        sa3_gradio.sample_flow_pingpong = sampler   # run_generation looks it up when it's called
    try:
        audio, timings = run_generation(
            dit_name="medium", decoder_name=DECODER, prompt=prompt, negative_prompt="",
            # SA3 takes ceil() of the length in frames, so without the -1e-6 float error can add a frame
            seconds=n_samples / SAMPLE_RATE - 1e-6,
            steps=STEPS, seed=seed, cfg=CFG, apg=1.0, sigma_max=sigma,
            inpaint_audio_path=str(clip_path), inpaint_range_sec=clip.gap_range_sec, **extra)
    finally:
        sa3_gradio.sample_flow_pingpong = original_sampler
    return audio[:, :n_samples], timings


def decode_latents(latents):
    """(1, 256, T) latents -> (2, T * 4096) float32 audio, with the same decoder and dispatch as run_generation."""
    decoder, chunk_fn, (chunk, overlap) = get_decoder(DECODER)
    latents = latents.astype(mx.float32)
    n_frames = latents.shape[-1]
    if n_frames > chunk + 2 * overlap:
        patches = chunk_fn(decoder, latents, chunk, overlap)
    elif n_frames % 2 == 0:
        patches = decoder(latents)
    elif n_frames > 6:
        patches = chunk_fn(decoder, latents, 2, 2)
    else:
        latents_even = mx.concatenate([latents, latents[..., -1:]], axis=-1)
        patches = decoder(latents_even)[..., : n_frames * 16]
    return patched_decode(patches, patch_size=256, channels=2)[0]
