# Stage 1 losses, computed in MLX on decoded audio so the gradient can go back through SA3's decoder.
#
# Only the loudness loss so far. Beat This! and the chroma for the key loss are in torch, so those
# will compute dL/d(audio) in torch and hand it to mx.vjp (see check 4 in scripts/check_mlx_grad.py).

import mlx.core as mx
import numpy as np

from thirddeck.data.clips import SAMPLE_RATE

WINDOW_SEC = 0.4   # loudness window from the proposal


def loudness_db(audio):
    """Loudness of each WINDOW_SEC window, in dB: RMS of the mono mix. (2, n) -> (n_windows,)

    Works on mx and np arrays, so the threshold from the original context uses the same formula as the loss.
    """
    xp = mx if isinstance(audio, mx.array) else np
    window_len = int(WINDOW_SEC * SAMPLE_RATE)
    mono = audio.mean(axis=0)
    n_windows = mono.shape[0] // window_len
    windows = mono[: n_windows * window_len].reshape(n_windows, window_len)
    rms = xp.sqrt(xp.mean(windows * windows, axis=1) + 1e-10)
    return 20 * xp.log10(rms)


def loudness_threshold(clip, delta_db):
    """The proposal's tau: median window loudness of the clip's context (both sides), minus delta_db.

    Uses the original audio, so it doesn't move during sampling.
    """
    context = np.concatenate([clip.audio[:, :clip.gap_start], clip.audio[:, clip.gap_end:]], axis=1)
    return float(np.median(loudness_db(context))) - delta_db


def loudness_loss(gap_audio, threshold_db):
    """Proposal eq. loud: mean over windows of max(0, threshold - loudness), in dB.

    Zero (and so a zero gradient) when no window is below the threshold.
    """
    return mx.mean(mx.maximum(threshold_db - loudness_db(gap_audio), 0.0))
