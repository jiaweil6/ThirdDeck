# Stage 1 losses in torch, for guidance on CUDA. Line for line the same math as losses.py (the MLX/numpy
# versions), which the scoring scripts keep using. tests/test_losses_torch.py checks the two agree.
# Inputs are torch tensors on any device; the numpy helpers (thresholds, targets, templates) come from losses.py.

import numpy as np
import torch

from thirddeck.guidance.losses import (  # noqa: F401  (re-exported for the torch sampler)
    CHROMA_FFT, CHROMA_HIGH_HZ, CHROMA_HOP, CHROMA_LOW_HZ, DELTA_DB, KAPPA, SAMPLE_RATE, WHITENING_FLOOR_DB,
    WINDOW_SEC, bar_matrix, envelope_weights, harmonic_table, key_target, key_templates, loudness_threshold, n_bars)


def _tensor(array, like):
    return torch.as_tensor(np.asarray(array), dtype=like.dtype, device=like.device)


def loudness_db(audio):
    """Loudness of each WINDOW_SEC window, in dB: RMS of the mono mix. (2, n) -> (n_windows,)"""
    window_len = int(WINDOW_SEC * SAMPLE_RATE)
    mono = audio.mean(dim=0)
    n_windows = mono.shape[0] // window_len
    windows = mono[: n_windows * window_len].reshape(n_windows, window_len)
    rms = torch.sqrt((windows * windows).mean(dim=1) + 1e-10)
    return 20 * torch.log10(rms)


def loudness_loss(gap_audio, threshold_db):
    """Proposal eq. loud: mean over windows of max(0, threshold - loudness), in dB."""
    return torch.clamp(threshold_db - loudness_db(gap_audio), min=0.0).mean()


def hpcp_frames(magnitude, low_hz=CHROMA_LOW_HZ, smooth=False):
    """Essentia's HPCP of each frame, from the magnitude spectrum (frames, bins) -> (frames, 12), C = 0."""
    bin_hz = SAMPLE_RATE / CHROMA_FFT
    power = magnitude * magnitude
    weights = _tensor(envelope_weights(), magnitude)
    rows = weights.shape[1]
    envelope = torch.sqrt((power * power) @ weights / (power @ weights + 1e-30) + 1e-30)

    mag = magnitude[:, :rows + 1]
    left, centre, right = mag[:, :rows - 1], mag[:, 1:rows], mag[:, 2:rows + 1]
    k = np.arange(1, rows, dtype=np.float32)
    in_range = torch.as_tensor((k * bin_hz >= low_hz) & (k * bin_hz <= CHROMA_HIGH_HZ), device=magnitude.device)
    peak = (centre > left) & (centre >= right) & (centre >= 1e-4) & in_range
    zero = torch.zeros_like(centre)
    candidates = torch.where(peak, centre, zero)
    loudest = torch.sort(candidates, dim=1).values[:, -60:-59]   # Essentia keeps the 60 loudest peaks
    peak = peak & (candidates >= loudest)

    # parabola through the peak in dB
    a, b, c = [20 * torch.log10(x) for x in (left, centre, right)]
    curve = torch.where(peak, a - 2 * b + c, -torch.ones_like(a))
    offset = torch.where(peak, 0.5 * (a - c) / curve, zero)
    freq = (_tensor(k, magnitude) + offset) * bin_hz
    height = 10 ** ((b - 0.25 * (a - c) * offset) / 20)

    ratio = height / envelope[:, 1:rows]
    capped = torch.tanh(ratio) if smooth else torch.clamp(ratio, max=1.0)
    white = capped * 10 ** (-freq / 4000) * (ratio >= 10 ** (WHITENING_FLOOR_DB / 20))
    energy = torch.where(peak, white * white, zero)

    pitch = 12 * torch.log2(torch.clamp(freq, min=1.0) / 440.0) + 9   # A440 is pitch class 9
    classes = []
    for pc in range(12):
        total = 0.0
        for semitone, strength in harmonic_table():
            distance = torch.abs((pitch - semitone - pc + 6) % 12 - 6)
            total = total + torch.where(distance <= 0.5, torch.cos(np.pi * distance), zero) * strength ** 2
        classes.append((energy * total).sum(dim=1))
    return torch.stack(classes, dim=1)


def bar_chroma(gap_audio, bpm_a, bpm_b, low_hz=CHROMA_LOW_HZ, smooth=False):
    """Each bar's mean HPCP, the energy in each pitch class. (2, n) -> (S, 12)"""
    mono = gap_audio.mean(dim=0)
    halves = mono[: (mono.shape[0] // CHROMA_HOP) * CHROMA_HOP].reshape(-1, CHROMA_HOP)
    window = np.hanning(CHROMA_FFT).astype(np.float32)
    frames = torch.cat([halves[:-1], halves[1:]], dim=1) * _tensor(window, mono)
    n_frames = frames.shape[0]
    spectrum = torch.fft.rfft(frames, dim=-1)
    magnitude = torch.sqrt(spectrum.real ** 2 + spectrum.imag ** 2 + 1e-30) * (2 / window.sum())
    chroma = hpcp_frames(magnitude, low_hz, smooth)
    return _tensor(bar_matrix(n_frames, mono.shape[0] / SAMPLE_RATE, bpm_a, bpm_b), chroma) @ chroma


def key_log_probs(chroma, kappa=KAPPA, threshold=True):
    """log q_s: each bar's correlation with the 24 templates, softmaxed at temperature kappa. -> (S, 24)"""
    templates = key_templates()
    templates = templates - templates.mean(axis=1, keepdims=True)
    templates = templates / np.linalg.norm(templates, axis=1, keepdims=True)
    chroma = chroma / (chroma.max(dim=1, keepdim=True).values + 1e-20)
    if threshold:
        chroma = chroma * (chroma >= 0.2)
    centred = chroma - chroma.mean(dim=1, keepdim=True)
    centred = centred / torch.sqrt((centred * centred).sum(dim=1, keepdim=True) + 1e-20)
    logits = (centred @ _tensor(templates.T.astype(np.float32), centred)) / kappa
    logits = logits - logits.max(dim=1, keepdim=True).values
    return logits - torch.log(torch.exp(logits).sum(dim=1, keepdim=True))


def key_loss(gap_audio, target, bpm_a, bpm_b, kappa=KAPPA, low_hz=CHROMA_LOW_HZ, smooth=False):
    """Proposal eq. key: mean over bars of CE(target_s, q_s)."""
    log_q = key_log_probs(bar_chroma(gap_audio, bpm_a, bpm_b, low_hz, smooth), kappa, threshold=not smooth)
    return (-(_tensor(target, log_q) * log_q).sum(dim=1)).mean()
