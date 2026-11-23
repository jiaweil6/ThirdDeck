# Stage 1 guided sampling on SA3 Medium in MLX (proposal, "Stage 1: guided sampling").
#
# It's B2 with one change. SA3's ping-pong sampler does this at each of its 8 steps:
#     denoised = x - sigma * v(x, sigma)
#     x = (1 - sigma_next) * denoised + sigma_next * fresh noise
# At the first GUIDED_STEPS steps we nudge `denoised` before it gets re-noised: decode its gap to audio,
# compute the loss, take the gradient with respect to the gap latents (through the decoder only), and
#     gap = gap - xi * sqrt(D) * g / |g|
# where D is the number of latent entries in the gap, so xi is the RMS change per entry.
# With xi = 0 the output is B2's, byte for byte. With xi > 0 two runs of the same seed aren't byte
# identical: the guidance step isn't bit-for-bit repeatable on the GPU. On the pilot clip the runs came
# out about 92 dB apart (max difference ~1e-4), with the same losses, so compare runs by ear and by the
# numbers, not with cmp. B2 and A0 on their own are repeatable.
#
# Only the gap gets nudged. The context is held by SA3's inpainting conditioning while sampling, and the
# sampler pastes the clip's context latents back after the last step.
#
# guided_pingpong below is SA3's sample_flow_pingpong (models/defs/sa3_pipeline.py, SA3 commit 790793b)
# with the nudge added and the variables renamed. run_generation has no hook for it, so guided_generate()
# hands it to thirddeck.sa3.generate(), which swaps it in for that one call.

import time

import mlx.core as mx
import numpy as np

from thirddeck.data.clips import SAMPLE_RATE, SAMPLES_PER_LATENT
from thirddeck.guidance.losses import (
    CHROMA_LOW_HZ, DELTA_DB, key_loss, key_target, loudness_loss, loudness_threshold, n_bars)
from thirddeck.sa3 import decode_latents, generate

CONTEXT_FRAMES = 8     # fixed latents decoded on each side of the gap. Matches the overlap SA3's chunked
                       # decode uses for same-l; scripts/check_mlx_grad.py checks the gap-only decode
                       # against the full decode
GUIDED_STEPS = 7       # the first 7 of the 8 steps. The last step's output is the result, so it isn't nudged
XI = 0.03              # middle of the proposal's {0.01, 0.03, 0.1}


def nudge_gap(denoised, context_latents, keep_mask, loss_fn, xi):
    """One guidance step on the gap of `denoised` (1, 256, T).

    keep_mask is SA3's (1, 1, T) inpainting mask, 1 = keep, 0 = generate. loss_fn returns (loss, parts).
    Returns the nudged `denoised` (same dtype) and the parts of the loss before the nudge.
    """
    keep = np.array(keep_mask[0, 0])
    gap_frames = np.flatnonzero(keep == 0)
    gap_start, gap_end = int(gap_frames[0]), int(gap_frames[-1]) + 1
    n_gap_samples = (gap_end - gap_start) * SAMPLES_PER_LATENT

    # The decoder sees the current guess of the gap between the clip's own context latents,
    # which is what the output ends up with after the paste-back.
    left = context_latents[..., gap_start - CONTEXT_FRAMES:gap_start].astype(mx.float32)
    right = context_latents[..., gap_end:gap_end + CONTEXT_FRAMES].astype(mx.float32)
    gap = denoised[..., gap_start:gap_end].astype(mx.float32)

    def gap_loss(gap_latents):
        window = mx.concatenate([left, gap_latents, right], axis=-1)
        audio = decode_latents(window)
        start = CONTEXT_FRAMES * SAMPLES_PER_LATENT
        return loss_fn(audio[:, start:start + n_gap_samples])

    (loss, parts), grad = mx.value_and_grad(gap_loss)(gap)
    grad_norm = mx.sqrt(mx.sum(grad * grad))
    mx.eval(loss, parts, grad_norm)
    parts = {name: round(float(value), 4) for name, value in parts.items()}
    if float(grad_norm) == 0.0:   # nothing to fix
        return denoised, parts

    step = xi * np.sqrt(gap.size) * grad / grad_norm
    new_gap = (gap - step).astype(denoised.dtype)
    denoised = mx.concatenate([denoised[..., :gap_start], new_gap, denoised[..., gap_end:]], axis=-1)
    return denoised, parts


def make_guided_sampler(guides, guided_steps, step_log, log_columns):
    """A drop-in for SA3's sample_flow_pingpong that nudges the gap at the first guided_steps steps.

    guides: list of (loss_at, xi). loss_at(step) gives that step's loss_fn, or None to skip it. Each guide
    nudges in turn with its own step size xi.
    Appends one dict per guided step to step_log: step, sigma, the log_columns losses before their nudge
    (blank when a guide skipped the step), seconds.
    """
    def guided_pingpong(model_fn, x, sigmas, seed=0, paste_back=None, on_step=None, before_step=None):
        context_latents, keep_mask = paste_back   # always set here, since we only use it for inpainting
        key = mx.random.key(seed)
        num_steps = sigmas.shape[0] - 1
        for i in range(num_steps):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]
            sigma_batch = sigma * mx.ones((x.shape[0],), dtype=x.dtype)
            if before_step is not None:
                before_step(i)
            v = model_fn(x, sigma_batch)
            denoised = x - sigma.astype(x.dtype) * v

            # the only change from SA3's sampler
            if i < guided_steps:
                mx.eval(denoised)
                start = time.perf_counter()
                row = {"step": i, "sigma": round(float(sigma), 4), **{name: "" for name in log_columns}}
                for loss_at, guide_xi in guides:
                    loss_fn = loss_at(i)
                    if loss_fn is not None:
                        denoised, parts = nudge_gap(denoised, context_latents, keep_mask, loss_fn, guide_xi)
                        row.update(parts)
                mx.eval(denoised)
                row["seconds"] = round(time.perf_counter() - start, 2)
                step_log.append(row)

            if i < num_steps - 1 and float(sigma_next) > 0.0:
                key, sub = mx.random.split(key)
                noise = mx.random.normal(x.shape, dtype=x.dtype, key=sub)
                x = (1.0 - sigma_next).astype(x.dtype) * denoised + sigma_next.astype(x.dtype) * noise
            else:
                x = denoised
            mx.eval(x)
            if on_step is not None:
                on_step(i + 1, num_steps)

        # paste the clip's context back, as SA3 does
        keep = keep_mask.astype(x.dtype)
        x = context_latents.astype(x.dtype) * keep + x * (1.0 - keep)
        mx.eval(x)
        return x

    return guided_pingpong


def guided_generate(clip, clip_path, prompt, seed, sigma=0.85, xi=XI, delta_db=DELTA_DB,
                    guided_steps=GUIDED_STEPS, key=None):
    """B2 plus loudness guidance: thirddeck.sa3.generate() with the guided sampler swapped in.

    key adds the key loss: a dict with key_a, key_b, bpm_a, bpm_b, weight (lambda_3), kappa, schedule and,
    optionally, low_hz (the lowest frequency its chroma uses), smooth (the smoother chroma), steps (which guided
    steps it applies at, default all) and xi (its own step size, nudged separately from loudness; default None
    adds it to the loudness loss with weight).
    xi = 0 still computes every gradient but doesn't move anything, so it should give B2 back exactly.
    Returns SA3's (2, n) float32 output cut to the clip's length, SA3's timings dict, and the per-step
    guidance log.
    """
    threshold_db = loudness_threshold(clip.audio, clip.gap_start, clip.gap_end, delta_db)
    if key is not None:
        gap_sec = (clip.gap_end - clip.gap_start) / SAMPLE_RATE
        bars = n_bars(gap_sec, key["bpm_a"], key["bpm_b"])
        target = key_target(key["key_a"], key["key_b"], bars, key["schedule"])

    def loud_only(gap_audio):
        loud = loudness_loss(gap_audio, threshold_db)
        return loud, {"loud_db": loud}

    def key_ce(gap_audio):
        return key_loss(gap_audio, target, key["bpm_a"], key["bpm_b"], key["kappa"],
                        key.get("low_hz", CHROMA_LOW_HZ), key.get("smooth", False))

    def loud_and_key(gap_audio):
        loud, ce = loudness_loss(gap_audio, threshold_db), key_ce(gap_audio)
        return loud + key["weight"] * ce, {"loud_db": loud, "key": ce}

    def key_only(gap_audio):
        ce = key_ce(gap_audio)
        return ce, {"key": ce}

    def key_on(step):
        return key is not None and (key.get("steps") is None or step in key["steps"])

    if key is None:
        guides = [(lambda step: loud_only, xi)]
    elif key.get("xi") is None:
        guides = [(lambda step: loud_and_key if key_on(step) else loud_only, xi)]
    else:
        guides = [(lambda step: loud_only, xi), (lambda step: key_only if key_on(step) else None, key["xi"])]

    step_log = []
    sampler = make_guided_sampler(guides, guided_steps, step_log, ["loud_db"] + (["key"] if key else []))
    audio, timings = generate(clip, clip_path, prompt, seed, sigma, sampler=sampler)
    return audio, timings, step_log
