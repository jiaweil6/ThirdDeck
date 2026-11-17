# Checks that we can take gradients through SA3's MLX decoder, which Stage 1 guidance needs.
#
# Stage 1 steps on the denoised estimate x0_hat of the gap: decode x0_hat to audio, score it with our
# losses, and move x0_hat against the gradient, taken through the decoder only (no gradient through
# the DiT). SA3 Medium's PyTorch model needs FlashAttention 2, which is NVIDIA only, so on the Mac
# this has to work in MLX. The guided sampler itself is in thirddeck/guidance/sampler.py.
#
# The pilot clip's encoded latents stand in for x0_hat. Checks:
#   1. decoding only the gap plus CONTEXT_FRAMES on each side matches the full-clip decode,
#      so guidance only has to decode (and backprop through) the gap
#   2. the loudness loss has a finite, nonzero gradient with respect to the gap latents
#   3. that gradient matches a finite-difference estimate
#   4. mx.vjp gives the same gradient when dL/d(audio) is computed outside MLX. That's the route
#      for the torch losses (Beat This!, chroma): torch gives dL/d(audio), MLX takes it the rest of the way
#   5. one guidance step (proposal eq. guidance, xi = 0.03) lowers the loss
# Then it times decode, decode + gradient, and reports peak memory.
#
# Run from the repo root with the venv from scripts/setup_sa3_mlx.sh:
#   .venv/bin/python scripts/check_mlx_grad.py

import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import load_audio  # noqa: E402
from thirddeck.data.clips import SAMPLE_RATE, SAMPLES_PER_LATENT, build_clip, read_clip_list  # noqa: E402
from thirddeck.sa3 import DECODER, decode_latents  # noqa: E402  (also puts SA3 on sys.path)
from thirddeck.guidance.losses import loudness_db, loudness_loss, loudness_threshold  # noqa: E402
from thirddeck.guidance.sampler import CONTEXT_FRAMES  # noqa: E402
from sa3_mlx import patch_audio  # noqa: E402
from sa3_gradio import get_encoder  # noqa: E402

CLIP_LIST = REPO_DIR / "configs" / "pilot_clips.csv"   # uses the first row
DELTA_DB = 0.0   # 0 here so about half the windows are below the threshold and the gradient isn't zero
                 # just because nothing is quiet. The sampler's default (6 dB) is in thirddeck/guidance/sampler.py
XI = 0.03        # guidance step size, the middle of the proposal's {0.01, 0.03, 0.1}


def max_relative_error(a, b):
    return float(mx.max(mx.abs(a - b)) / (mx.max(mx.abs(b)) + 1e-12))


def peak_memory_gb():
    get_peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return get_peak() / 1e9


def reset_peak_memory():
    reset = getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory
    reset()


def main():
    row = read_clip_list(CLIP_LIST)[0]
    song_a = load_audio(REPO_DIR / row["song_a"])
    song_b = load_audio(REPO_DIR / row["song_b"])
    clip = build_clip(song_a, song_b, row["a_cue_out_sec"], row["b_cue_in_sec"], row["bpm_a"], row["bpm_b"])
    gap_start_frame = clip.gap_start // SAMPLES_PER_LATENT
    gap_end_frame = clip.gap_end // SAMPLES_PER_LATENT
    n_gap_frames = gap_end_frame - gap_start_frame
    print(f"clip '{row['clip_id']}': {clip.mask.shape[0]} frames, gap = frames {gap_start_frame} to {gap_end_frame}")

    # Encode the clip the same way run_generation does (same-l pads to a multiple of 16 patches,
    # which every whole number of frames already is).
    encoder, _ = get_encoder(DECODER)
    patches = patch_audio(clip.audio[None], patch_size=256)
    latents = encoder(mx.array(patches))[..., : clip.mask.shape[0]].astype(mx.float32)
    mx.eval(latents)

    left_context = latents[..., gap_start_frame - CONTEXT_FRAMES:gap_start_frame]
    right_context = latents[..., gap_end_frame:gap_end_frame + CONTEXT_FRAMES]
    x0_gap = latents[..., gap_start_frame:gap_end_frame]   # stand-in for the DiT's x0_hat of the gap

    def decode_gap(gap_latents):
        """Gap latents (1, 256, n_gap_frames) -> gap audio (2, n_gap_frames * 4096), context latents fixed."""
        window = mx.concatenate([left_context, gap_latents, right_context], axis=-1)
        audio = decode_latents(window)
        return audio[:, CONTEXT_FRAMES * SAMPLES_PER_LATENT:(CONTEXT_FRAMES + n_gap_frames) * SAMPLES_PER_LATENT]

    threshold_db = loudness_threshold(clip.audio, clip.gap_start, clip.gap_end, DELTA_DB)

    def loss_fn(gap_latents):
        return loudness_loss(decode_gap(gap_latents), threshold_db)

    results = {}

    # 1. gap-only decode vs full-clip decode
    full_audio = decode_latents(latents)[:, clip.gap_start:clip.gap_end]
    gap_audio = decode_gap(x0_gap)
    error_db = 20 * np.log10(float(mx.sqrt(mx.mean((gap_audio - full_audio) ** 2)))
                             / float(mx.sqrt(mx.mean(full_audio ** 2))))
    results["1. gap-only decode matches full decode"] = (error_db < -60, f"difference {error_db:.1f} dB below the signal")

    # 2. gradient exists
    loss, grad = mx.value_and_grad(loss_fn)(x0_gap)
    mx.eval(loss, grad)
    grad_norm = float(mx.sqrt(mx.sum(grad * grad)))
    finite = bool(mx.all(mx.isfinite(grad)))
    windows_below = int(mx.sum(loudness_db(gap_audio) < threshold_db))
    n_windows = loudness_db(gap_audio).shape[0]
    results["2. gradient is finite and nonzero"] = (finite and grad_norm > 0,
                                                    f"loss {float(loss):.3f} dB, {windows_below}/{n_windows} windows "
                                                    f"below {threshold_db:.1f} dB, |grad| {grad_norm:.3g}")

    # 3. finite differences: central difference along the gradient direction and two random directions
    step = 1e-3 * float(mx.sqrt(mx.sum(x0_gap * x0_gap)))
    rng = np.random.default_rng(0)
    directions = {"gradient": grad / grad_norm}
    for i in range(2):
        v = mx.array(rng.standard_normal(x0_gap.shape).astype(np.float32))
        directions[f"random {i}"] = v / mx.sqrt(mx.sum(v * v))
    fd_lines, fd_ok = [], True
    for name, v in directions.items():
        numeric = (float(loss_fn(x0_gap + step * v)) - float(loss_fn(x0_gap - step * v))) / (2 * step)
        analytic = float(mx.sum(grad * v))
        relative = abs(numeric - analytic) / (abs(analytic) + 1e-12)
        fd_ok = fd_ok and (relative < 0.05 if name == "gradient" else relative < 0.2)
        fd_lines.append(f"{name}: analytic {analytic:.4g}, numeric {numeric:.4g} ({100 * relative:.1f}% off)")
    results["3. gradient matches finite differences"] = (fd_ok, "; ".join(fd_lines))

    # 4. vjp with dL/d(audio) handed in from outside MLX (numpy here, torch later)
    audio_grad = mx.grad(lambda audio: loudness_loss(audio, threshold_db))(gap_audio)
    audio_grad_from_outside = mx.array(np.array(audio_grad))
    _, (vjp_grad,) = mx.vjp(decode_gap, [x0_gap], [audio_grad_from_outside])
    vjp_error = max_relative_error(vjp_grad, grad)
    results["4. vjp route gives the same gradient"] = (vjp_error < 1e-4, f"max relative difference {vjp_error:.2g}")

    # 5. one guidance step: x0 <- x0 - xi * sqrt(D) * g / |g|, so xi is the RMS change per latent entry
    n_entries = x0_gap.size
    x0_stepped = x0_gap - XI * np.sqrt(n_entries) * grad / grad_norm
    loss_after = float(loss_fn(x0_stepped))
    results["5. one guidance step lowers the loss"] = (loss_after < float(loss),
                                                       f"{float(loss):.3f} -> {loss_after:.3f} dB with xi = {XI}")

    # timing, after the calls above have warmed everything up
    def best_of_3(fn):
        times = []
        for _ in range(3):
            start = time.perf_counter()
            mx.eval(fn())
            times.append(time.perf_counter() - start)
        return min(times)

    reset_peak_memory()
    decode_seconds = best_of_3(lambda: decode_gap(x0_gap))
    decode_memory = peak_memory_gb()
    reset_peak_memory()
    grad_seconds = best_of_3(lambda: mx.value_and_grad(loss_fn)(x0_gap))
    grad_memory = peak_memory_gb()

    print()
    for name, (ok, detail) in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    print()
    gap_sec = n_gap_frames * SAMPLES_PER_LATENT / SAMPLE_RATE
    print(f"gap of {gap_sec:.2f} s ({n_gap_frames} frames + {2 * CONTEXT_FRAMES} context frames):")
    print(f"  decode only        {decode_seconds:.2f} s, peak memory {decode_memory:.1f} GB")
    print(f"  decode + gradient  {grad_seconds:.2f} s, peak memory {grad_memory:.1f} GB")
    print(f"  Stage 1 does this at 7 of the 8 steps: ~{7 * grad_seconds:.1f} s per guided sample on top of B2")
    sys.exit(0 if all(ok for ok, _ in results.values()) else 1)


if __name__ == "__main__":
    main()
