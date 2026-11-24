# Checks the CUDA port (thirddeck/sa3_torch.py, guidance/sampler_torch.py) on a GPU node, like
# scripts/check_mlx_grad.py does for MLX. Uses the first clip of configs/jamendo_val8_clips.csv.
#   0. our schedule (copied from the MLX pipeline) is the one SA3's PyTorch model uses
#   1. decoding only the gap plus CONTEXT_FRAMES on each side matches the full-clip decode
#   2. the loudness and key losses have a finite, nonzero gradient with respect to the gap latents
#   3. that gradient matches finite differences
#   4. one guidance step lowers the loss
#   5. B2 gives the same output twice for the same seed
#   6. Stage 1 with xi = 0 gives B2's output exactly, and with xi > 0 it doesn't
# Then timings and peak GPU memory.
#
# Run from the repo root on a GPU node, after scripts/setup_sa3_cuda.sh:
#   python scripts/check_cuda.py

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import load_audio, save_wav  # noqa: E402
from thirddeck.data.clips import SAMPLE_RATE, SAMPLES_PER_LATENT, build_clip, read_clip_list  # noqa: E402
from thirddeck.guidance import losses_torch  # noqa: E402
from thirddeck.guidance.guides import CONTEXT_FRAMES, XI  # noqa: E402
from thirddeck.guidance.sampler_torch import guided_generate  # noqa: E402
from thirddeck.sa3_common import STEPS  # noqa: E402
from thirddeck.sa3_torch import decode_latents, encode_audio, generate, load_model, logsnr_schedule  # noqa: E402
from stable_audio_3.inference.sampling import build_schedule  # noqa: E402

CLIP_LIST = REPO_DIR / "configs" / "jamendo_val8_clips.csv"
DELTA_DB = 0.0   # 0 so about half the windows are below the threshold and the gradient isn't zero


def main():
    model, load_seconds = load_model()
    print(f"loaded SA3 Medium in {load_seconds:.1f} s on {torch.cuda.get_device_name(0)}")
    row = read_clip_list(CLIP_LIST)[0]
    clip = build_clip(load_audio(REPO_DIR / row["song_a"]), load_audio(REPO_DIR / row["song_b"]),
                      row["a_cue_out_sec"], row["b_cue_in_sec"], row["bpm_a"], row["bpm_b"])
    n_frames = clip.mask.shape[0]
    g0, g1 = clip.gap_start // SAMPLES_PER_LATENT, clip.gap_end // SAMPLES_PER_LATENT
    print(f"clip '{row['clip_id']}': {n_frames} frames, gap = frames {g0} to {g1}")

    latents = encode_audio(clip.audio, n_frames)
    left, right = latents[..., g0 - CONTEXT_FRAMES:g0], latents[..., g1:g1 + CONTEXT_FRAMES]
    x0_gap = latents[..., g0:g1]   # stand-in for the DiT's x0_hat of the gap

    def decode_gap(gap):
        audio = decode_latents(torch.cat([left, gap, right], dim=-1))
        return audio[:, CONTEXT_FRAMES * SAMPLES_PER_LATENT:(CONTEXT_FRAMES + g1 - g0) * SAMPLES_PER_LATENT]

    threshold_db = losses_torch.loudness_threshold(clip.audio, clip.gap_start, clip.gap_end, DELTA_DB)
    gap_sec = (clip.gap_end - clip.gap_start) / SAMPLE_RATE
    target = losses_torch.key_target(row["key_a"], row["key_b"], losses_torch.n_bars(gap_sec, row["bpm_a"], row["bpm_b"]))

    def loss_fn(gap):
        audio = decode_gap(gap)
        return (losses_torch.loudness_loss(audio, threshold_db)
                + losses_torch.key_loss(audio, target, row["bpm_a"], row["bpm_b"], smooth=True))

    def loud_fn(gap):   # smooth enough for finite differences, the key loss's peak picking isn't
        return losses_torch.loudness_loss(decode_gap(gap), threshold_db)

    results = {}
    theirs = build_schedule(STEPS, 0.85, dist_shift=model.sampling_dist_shift, effective_seq_len=n_frames, device="cuda")
    schedule_diff = float((theirs.flatten() - logsnr_schedule(STEPS, 0.85)).abs().max())
    results["0. schedule matches SA3's own"] = (schedule_diff < 1e-5, f"max difference {schedule_diff:.2g}")

    with torch.no_grad():
        full = decode_latents(latents)[:, clip.gap_start:clip.gap_end]
        gap_audio = decode_gap(x0_gap)
    error_db = 20 * np.log10(float((gap_audio - full).pow(2).mean().sqrt() / full.pow(2).mean().sqrt()))
    # -71 dB on CPU (float32). With flash-attn on the GPU attention runs in fp16, so expect about -52 dB
    results["1. gap-only decode matches full decode"] = (error_db < -45, f"difference {error_db:.1f} dB below the signal")

    gap = x0_gap.clone().requires_grad_(True)
    loss = loss_fn(gap)
    (grad,) = torch.autograd.grad(loss, gap)
    grad_norm = float(grad.norm())
    results["2. gradient is finite and nonzero"] = (bool(torch.isfinite(grad).all()) and grad_norm > 0,
                                                    f"loss {float(loss):.3f}, |grad| {grad_norm:.3g}")

    gap = x0_gap.clone().requires_grad_(True)
    (loud_grad,) = torch.autograd.grad(loud_fn(gap), gap)
    loud_norm = float(loud_grad.norm())
    step = 1e-3 * float(x0_gap.norm())
    with torch.no_grad():
        numeric = (float(loud_fn(x0_gap + step * loud_grad / loud_norm))
                   - float(loud_fn(x0_gap - step * loud_grad / loud_norm))) / (2 * step)
    relative = abs(numeric - loud_norm) / loud_norm
    results["3. loudness gradient matches finite differences"] = (
        relative < 0.05, f"analytic {loud_norm:.4g}, numeric {numeric:.4g} ({100 * relative:.1f}% off)")
    direction = grad / grad_norm

    with torch.no_grad():
        loss_after = float(loss_fn(x0_gap - XI * np.sqrt(x0_gap.numel()) * direction))
    results["4. one guidance step lowers the loss"] = (loss_after < float(loss),
                                                       f"{float(loss):.3f} -> {loss_after:.3f} with xi = {XI}")

    with tempfile.TemporaryDirectory() as tmp:
        clip_path = Path(tmp) / "clip.wav"
        save_wav(clip_path, clip.audio)
        b2_a, timings = generate(clip, clip_path, row["prompt"], 0, 0.85)
        b2_b, _ = generate(clip, clip_path, row["prompt"], 0, 0.85)
        results["5. B2 is repeatable"] = (np.array_equal(b2_a, b2_b), f"max difference {np.abs(b2_a - b2_b).max():.2g}")

        torch.cuda.reset_peak_memory_stats()
        zero, _, _ = guided_generate(clip, clip_path, row["prompt"], 0, xi=0.0)
        start = time.perf_counter()
        nudged, _, steps = guided_generate(clip, clip_path, row["prompt"], 0)
        stage1_seconds = time.perf_counter() - start
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
    results["6. Stage 1 at xi = 0 is B2, at xi > 0 it isn't"] = (
        np.array_equal(zero, b2_a) and not np.array_equal(nudged, b2_a),
        f"xi = 0 max difference {np.abs(zero - b2_a).max():.2g}, xi = {XI} max difference {np.abs(nudged - b2_a).max():.2g}")

    print()
    for name, (ok, detail) in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    print()
    print(f"B2: sample {timings['sample_ms'] / 1000:.2f} s, decode {timings['decode_ms'] / 1000:.2f} s")
    print(f"Stage 1 (B2+loud): {stage1_seconds:.1f} s, of which guidance {sum(s['seconds'] for s in steps):.1f} s, "
          f"peak GPU memory {peak_gb:.1f} GB")
    sys.exit(0 if all(ok for ok, _ in results.values()) else 1)


if __name__ == "__main__":
    main()
