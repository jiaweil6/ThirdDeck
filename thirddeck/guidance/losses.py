# Stage 1 losses, computed in MLX on decoded audio so the gradient can go back through SA3's decoder.
#
# Only the loudness loss so far. Beat This! and the chroma for the key loss are in torch, so those
# will compute dL/d(audio) in torch and hand it to mx.vjp (see check 4 in scripts/check_mlx_grad.py).

import mlx.core as mx
import numpy as np

from thirddeck.data.clips import SAMPLE_RATE

WINDOW_SEC = 0.4   # loudness window from the proposal
DELTA_DB = 6.0     # threshold = context median - DELTA_DB. Placeholder until it's tuned on validation pairs.
                   # On the pilot clip, B2 has 14 to 27 of 48 gap windows below this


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


def loudness_threshold(audio, gap_start, gap_end, delta_db):
    """The proposal's tau: median window loudness of the context on both sides of the gap, minus delta_db.

    audio is the clip (2, n), gap_start and gap_end are in samples. Use the original clip, not a
    generated one, so the threshold doesn't move during sampling and is the same for every method.
    """
    context = np.concatenate([audio[:, :gap_start], audio[:, gap_end:]], axis=1)
    return float(np.median(loudness_db(context))) - delta_db


def loudness_loss(gap_audio, threshold_db):
    """Proposal eq. loud: mean over windows of max(0, threshold - loudness), in dB.

    Zero (and so a zero gradient) when no window is below the threshold. Works on mx and np arrays,
    so scripts/score_loudness.py scores outputs with exactly the loss the guidance used.
    """
    xp = mx if isinstance(gap_audio, mx.array) else np
    return xp.mean(xp.maximum(threshold_db - loudness_db(gap_audio), 0.0))
