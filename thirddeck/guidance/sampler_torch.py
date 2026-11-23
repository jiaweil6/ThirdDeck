# Stage 1 guided sampling on CUDA: the same guidance as sampler.py (MLX), on SA3's PyTorch model.
# At the first GUIDED_STEPS steps, each step's denoised estimate of the gap is decoded with the clip's own
# context on both sides, scored, and moved against the gradient (taken through the decoder only):
#     gap = gap - xi * sqrt(D) * g / |g|
# Hooked into thirddeck.sa3_torch.pingpong, so everything else is B2's sampler.

import time

import numpy as np
import torch

from thirddeck.data.clips import SAMPLES_PER_LATENT
from thirddeck.guidance import losses_torch
from thirddeck.guidance.guides import CONTEXT_FRAMES, GUIDED_STEPS, XI, make_guides  # noqa: F401
from thirddeck.guidance.losses import DELTA_DB
from thirddeck.sa3_torch import decode_latents, generate, pingpong, sync


def nudge_gap(denoised, context_latents, keep_mask, loss_fn, xi):
    """One guidance step on the gap of `denoised` (1, 256, T). Same as nudge_gap in sampler.py.

    Returns the nudged `denoised` (same dtype) and the parts of the loss before the nudge.
    """
    gap_frames = np.flatnonzero(keep_mask[0, 0].cpu().numpy() == 0)
    gap_start, gap_end = int(gap_frames[0]), int(gap_frames[-1]) + 1
    n_gap_samples = (gap_end - gap_start) * SAMPLES_PER_LATENT

    left = context_latents[..., gap_start - CONTEXT_FRAMES:gap_start].float()
    right = context_latents[..., gap_end:gap_end + CONTEXT_FRAMES].float()
    gap = denoised[..., gap_start:gap_end].float().detach().requires_grad_(True)

    with torch.enable_grad():
        audio = decode_latents(torch.cat([left, gap, right], dim=-1))
        start = CONTEXT_FRAMES * SAMPLES_PER_LATENT
        loss, parts = loss_fn(audio[:, start:start + n_gap_samples])
        (grad,) = torch.autograd.grad(loss, gap, allow_unused=True)
    parts = {name: round(float(torch.as_tensor(value).detach()), 4) for name, value in parts.items()}
    if grad is None or float(grad.norm()) == 0.0:   # nothing to fix
        return denoised, parts

    step = xi * np.sqrt(gap.numel()) * grad / grad.norm()
    new_gap = (gap.detach() - step).to(denoised.dtype)
    return torch.cat([denoised[..., :gap_start], new_gap, denoised[..., gap_end:]], dim=-1), parts


def make_guided_sampler(guides, guided_steps, step_log, log_columns):
    """pingpong with the nudge at the first guided_steps steps. Same guides and step log as sampler.py."""
    def guided_pingpong(model_fn, x, sigmas, seed=0, paste_back=None):
        context_latents, keep_mask = paste_back

        def after_denoise(i, sigma, denoised):
            if i >= guided_steps:
                return denoised
            sync()
            start = time.perf_counter()
            row = {"step": i, "sigma": round(float(sigma), 4), **{name: "" for name in log_columns}}
            for loss_at, guide_xi in guides:
                loss_fn = loss_at(i)
                if loss_fn is not None:
                    denoised, parts = nudge_gap(denoised, context_latents, keep_mask, loss_fn, guide_xi)
                    row.update(parts)
            sync()
            row["seconds"] = round(time.perf_counter() - start, 2)
            step_log.append(row)
            return denoised

        return pingpong(model_fn, x, sigmas, seed=seed, paste_back=paste_back, after_denoise=after_denoise)

    return guided_pingpong


def guided_generate(clip, clip_path, prompt, seed, sigma=0.85, xi=XI, delta_db=DELTA_DB,
                    guided_steps=GUIDED_STEPS, key=None, beat=None):
    """B2 plus guidance on CUDA. Same arguments and returns as guided_generate in sampler.py."""
    guides, log_columns = make_guides(clip, xi, delta_db, key, losses_torch, beat)
    step_log = []
    sampler = make_guided_sampler(guides, guided_steps, step_log, log_columns)
    audio, timings = generate(clip, clip_path, prompt, seed, sigma, sampler=sampler)
    return audio, timings, step_log
