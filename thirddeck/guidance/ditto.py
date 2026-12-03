# DITTO (Novack et al. 2024) on SA3's PyTorch sampler: instead of nudging each step's denoised estimate like
# sampler_torch.py, optimize the noise itself, the start noise and the 7 re-noise draws, with Adam on the
# Stage 1 losses of the final sample. The gradient goes back through all 8 DiT steps (each one checkpointed, so
# only one step's activations are kept at a time) and the decoder, so no step's correction is erased by re-noising.
#
# A drop-in for sa3_torch.pingpong, passed to sa3_torch.generate as `sampler`. Iteration 0 is B2's own sample:
# the start noise is recovered from B2's start, and the re-noise draws come from the same generator pingpong uses.

import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from thirddeck.data.clips import SAMPLES_PER_LATENT
from thirddeck.guidance.guides import CONTEXT_FRAMES
from thirddeck.sa3_torch import decode_latents, sync


def draw_noises(x, sigmas, seed, clip_latents):
    """B2's noises as float32 tensors: the start noise, recovered from x = clip * (1 - s0) + noise * s0, then the
    re-noise draws in pingpong's order."""
    s0 = float(sigmas[0])
    start = (x.float() - clip_latents.float() * (1.0 - s0)) / s0
    generator = torch.Generator(device=x.device).manual_seed(seed)
    n_draws = sum(1 for i in range(len(sigmas) - 2) if float(sigmas[i + 1]) > 0.0)
    renoise = [torch.randn(x.shape, generator=generator, device=x.device).to(x.dtype).float()
               for _ in range(n_draws)]
    return [start] + renoise


def run_sampler(model_fn, noises, sigmas, clip_latents, keep, dtype):
    """pingpong with the given noises, differentiable in them. -> pasted-back latents, (1, 256, T)."""
    s0 = sigmas[0]
    x = (clip_latents.float() * (1.0 - s0) + noises[0] * s0).to(dtype)
    num_steps = sigmas.shape[0] - 1
    draw = 1
    for i in range(num_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        t = sigma * torch.ones(x.shape[0], dtype=dtype, device=x.device)
        v = checkpoint(model_fn, x, t, use_reentrant=False)
        denoised = x - sigma.to(dtype) * v
        if i < num_steps - 1 and float(sigma_next) > 0.0:
            x = (1.0 - sigma_next).to(dtype) * denoised + sigma_next.to(dtype) * noises[draw].to(dtype)
            draw += 1
        else:
            x = denoised
    keep = keep.to(dtype)
    return clip_latents.to(dtype) * keep + x * (1.0 - keep)


def gap_loss(latents, keep, loss_fns):
    """Sum of the loss_fns on the decoded gap, decoded with CONTEXT_FRAMES of context like nudge_gap.
    -> (loss, parts)"""
    gap_frames = np.flatnonzero(keep[0, 0].cpu().numpy() == 0)
    gap_start, gap_end = int(gap_frames[0]), int(gap_frames[-1]) + 1
    audio = decode_latents(latents[..., gap_start - CONTEXT_FRAMES:gap_end + CONTEXT_FRAMES].float())
    start = CONTEXT_FRAMES * SAMPLES_PER_LATENT
    gap_audio = audio[:, start:start + (gap_end - gap_start) * SAMPLES_PER_LATENT]
    total, parts = 0.0, {}
    for loss_fn in loss_fns:
        loss, loss_parts = loss_fn(gap_audio)
        total = total + loss
        parts.update(loss_parts)
    return total, parts


def make_ditto_sampler(guides, iters, lr, iter_log):
    """A pingpong stand-in that runs `iters` Adam steps on the noises, then samples with the final noises.

    guides: from make_guides. Each guide's loss at the last step is summed with weight 1 (Adam doesn't care about
    the per-guide xi). iter_log gets one row per iteration: loss parts, gradient norm, noise std, time, peak memory.
    """
    def ditto(model_fn, x, sigmas, seed=0, paste_back=None):
        clip_latents, keep = paste_back
        last = sigmas.shape[0] - 2
        loss_fns = [fn for fn in (loss_at(last) for loss_at, _ in guides) if fn is not None]
        noises = [n.requires_grad_(True) for n in draw_noises(x, sigmas, seed, clip_latents)]
        optimizer = torch.optim.Adam(noises, lr=lr)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        for it in range(iters):
            sync()
            start = time.perf_counter()
            with torch.enable_grad():   # generate() runs under no_grad
                latents = run_sampler(model_fn, noises, sigmas, clip_latents, keep, x.dtype)
                loss, parts = gap_loss(latents, keep, loss_fns)
                grads = torch.autograd.grad(loss, noises)   # only the noises, never the frozen weights
            finite = all(bool(torch.isfinite(g).all()) for g in grads)
            if finite:
                for n, g in zip(noises, grads):
                    n.grad = g
                optimizer.step()
            sync()
            iter_log.append({
                "iter": it, "loss": round(float(loss.detach()), 4),
                **{name: round(float(torch.as_tensor(v).detach()), 4) for name, v in parts.items()},
                "grad_norm": round(float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads))), 6),
                "grad_finite": finite,
                "noise_std": round(float(torch.stack([n.detach().std() for n in noises]).mean()), 4),
                "seconds": round(time.perf_counter() - start, 2),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0,
            })
            print(iter_log[-1], flush=True)
        return run_sampler(model_fn, [n.detach() for n in noises], sigmas, clip_latents, keep, x.dtype)

    return ditto
