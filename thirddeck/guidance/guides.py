# Stage 1 settings and loss setup that the MLX sampler (sampler.py) and the torch sampler (sampler_torch.py)
# share, so both backends guide with the same losses. `losses` is the backend's loss module.

from thirddeck.data.clips import SAMPLE_RATE
from thirddeck.guidance.losses import CHROMA_LOW_HZ, key_target, loudness_threshold, n_bars

CONTEXT_FRAMES = 8     # fixed latents decoded on each side of the gap. Matches the overlap SA3's chunked
                       # MLX decode uses for same-l; scripts/check_mlx_grad.py and check_cuda.py check the
                       # gap-only decode against the full decode
GUIDED_STEPS = 7       # the first 7 of the 8 steps. The last step's output is the result, so it isn't nudged
XI = 0.03              # middle of the proposal's {0.01, 0.03, 0.1}


def make_guides(clip, xi, delta_db, key, losses, beat=None):
    """The guides for one clip: a list of (loss_at, xi), plus the loss names the step log gets.

    loss_at(step) gives that step's loss_fn(gap_audio) -> (loss, parts), or None to skip the step.
    key, beat: see guided_generate in sampler.py. losses: thirddeck.guidance.losses or losses_torch.
    They nudge in the order loudness, beat, key.
    """
    threshold_db = loudness_threshold(clip.audio, clip.gap_start, clip.gap_end, delta_db)
    if key is not None:
        gap_sec = (clip.gap_end - clip.gap_start) / SAMPLE_RATE
        bars = n_bars(gap_sec, key["bpm_a"], key["bpm_b"])
        target = key_target(key["key_a"], key["key_b"], bars, key["schedule"])

    def loud_only(gap_audio):
        loud = losses.loudness_loss(gap_audio, threshold_db)
        return loud, {"loud_db": loud}

    def key_ce(gap_audio):
        return losses.key_loss(gap_audio, target, key["bpm_a"], key["bpm_b"], key["kappa"],
                               key.get("low_hz", CHROMA_LOW_HZ), key.get("smooth", False))

    def loud_and_key(gap_audio):
        loud, ce = losses.loudness_loss(gap_audio, threshold_db), key_ce(gap_audio)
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
    log_columns = ["loud_db"] + (["key"] if key else [])

    if beat is not None:
        # imported here so runs without the beat loss don't need torch
        from thirddeck.guidance.beat import PULSE_WIDTH_SEC, BeatLoss, default_device
        beat_loss = BeatLoss(clip, beat["bpm_a"], beat["bpm_b"], beat.get("phase_sec", 0.0),
                             beat.get("width_sec", PULSE_WIDTH_SEC), device=default_device())
        # the MLX sampler takes the gradient from BeatLoss itself, the torch one backpropagates through it
        beat_fn = beat_loss.torch_guide if losses.__name__.endswith("losses_torch") else beat_loss
        beat_steps = beat.get("steps")
        guides.insert(1, (lambda step: beat_fn if beat_steps is None or step in beat_steps else None, beat["xi"]))
        log_columns += ["beat", "beat_cos", "downbeat_cos"]
    return guides, log_columns
