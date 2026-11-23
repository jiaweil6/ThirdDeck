# Stage 1 losses, computed in MLX on decoded audio so the gradient can go back through SA3's decoder.
# Each works on mx and np arrays, so the scoring scripts use exactly the loss the guidance used.
#
# Loudness and key so far. Beat This! is in torch, so the beat loss will compute dL/d(audio) in torch and
# hand it to mx.vjp (see check 4 in scripts/check_mlx_grad.py). The CUDA versions are in losses_torch.py.

import numpy as np

try:
    import mlx.core as mx
except ImportError:   # no MLX off Apple Silicon. The numpy versions still work
    class mx:
        array = type(None)

from thirddeck.data.clips import SAMPLE_RATE, beats_elapsed, time_at_beat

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


# Key loss (proposal eq. key)

KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
# Essentia's edma profiles (src/algorithms/tonal/key.cpp), tonic first
EDMA_MAJOR = [1.00, 0.29, 0.50, 0.40, 0.60, 0.56, 0.32, 0.80, 0.31, 0.45, 0.42, 0.39]
EDMA_MINOR = [1.00, 0.31, 0.44, 0.58, 0.33, 0.49, 0.29, 0.78, 0.43, 0.29, 0.53, 0.32]
# The chroma follows Essentia's KeyExtractor (extractor/keyextractor.cpp), so the loss sees keys the way the
# labels and the key metric do: spectral peaks from 25 Hz to 3.5 kHz, whitened, then an HPCP with 4 harmonics
CHROMA_FFT = 4096
CHROMA_HOP = CHROMA_FFT // 2
CHROMA_LOW_HZ, CHROMA_HIGH_HZ = 25.0, 3500.0
WHITENING_FLOOR_DB = -30.0   # peaks this far below the spectral envelope don't count
BAR_BEATS = 4
KAPPA = 0.1        # softmax temperature. Placeholder until it's tuned on validation pairs


def key_index(name):
    """"A minor" -> 0 to 23. Majors are 0 to 11 and minors 12 to 23, by tonic from C."""
    tonic, scale = name.split()
    return KEY_NAMES.index(FLATS.get(tonic, tonic)) + (12 if scale == "minor" else 0)


def key_templates():
    """(24, 12): every major key then every minor key, each profile rotated to its tonic."""
    major, minor = np.array(EDMA_MAJOR), np.array(EDMA_MINOR)
    return np.stack([np.roll(major, t) for t in range(12)] + [np.roll(minor, t) for t in range(12)])


def harmonic_table(n_harmonics=4):
    """Essentia's HPCP harmonic weights: (semitones below the peak, strength). A peak also counts for the pitch
    it would be the 3rd or 5th harmonic of."""
    table = {}
    for i in range(n_harmonics + 1):
        semitone = 12 * np.log2(i + 1)
        strength = 1 / max(1.0, semitone / 12 * 0.5)
        semitone = round(semitone % 12, 5) % 12
        table[semitone] = table.get(semitone, 0.0) + strength
    return sorted(table.items())


def envelope_weights():
    """(bins, rows): Essentia's whitening window for each bin up to CHROMA_HIGH_HZ, an asymmetric band about an
    octave wide."""
    freqs = np.fft.rfftfreq(CHROMA_FFT, 1 / SAMPLE_RATE)
    bin_hz = freqs[1]
    rows = int(CHROMA_HIGH_HZ / bin_hz) + 2
    weights = np.zeros((len(freqs), rows), np.float32)
    for j in range(rows):
        f = freqs[j]
        b = max(0, int(round((f - max(50.0, 0.34 * f)) / bin_hz)))
        e = min(len(freqs), max(b + 1, int(round((f + max(50.0, 0.58 * f)) / bin_hz))))
        centre, half = (b + e) / 2, e - (b + e) / 2
        weights[b:e, j] = (1 - np.abs(np.arange(b, e) - centre) / half) ** 4
    return weights


def hpcp_frames(magnitude, low_hz=CHROMA_LOW_HZ, smooth=False):
    """Essentia's HPCP of each frame, from the magnitude spectrum (frames, bins) -> (frames, 12), C = 0.

    The 60 loudest spectral peaks get their frequency and height from a parabola through the peak, get whitened
    against the local envelope, and add to the pitch classes they and their harmonics' fundamentals fall in.
    smooth caps each peak with tanh instead of at 1, so the loudest peaks still get a gradient.
    """
    xp = mx if isinstance(magnitude, mx.array) else np
    bin_hz = SAMPLE_RATE / CHROMA_FFT
    power = magnitude * magnitude
    weights = xp.array(envelope_weights())
    rows = weights.shape[1]
    envelope = xp.sqrt((power * power) @ weights / (power @ weights + 1e-30) + 1e-30)

    mag = magnitude[:, :rows + 1]
    left, centre, right = mag[:, :rows - 1], mag[:, 1:rows], mag[:, 2:rows + 1]
    k = np.arange(1, rows, dtype=np.float32)
    in_range = xp.array((k * bin_hz >= low_hz) & (k * bin_hz <= CHROMA_HIGH_HZ))
    peak = (centre > left) & (centre >= right) & (centre >= 1e-4) & in_range
    candidates = xp.where(peak, centre, 0.0)
    loudest = xp.sort(candidates, axis=1)[:, -60:-59]   # Essentia keeps the 60 loudest peaks
    peak = peak & (candidates >= loudest)

    # parabola through the peak in dB
    a, b, c = [20 * xp.log10(x) for x in (left, centre, right)]
    curve = xp.where(peak, a - 2 * b + c, -1.0)
    offset = xp.where(peak, 0.5 * (a - c) / curve, 0.0)
    freq = (xp.array(k) + offset) * bin_hz
    height = 10 ** ((b - 0.25 * (a - c) * offset) / 20)

    ratio = height / envelope[:, 1:rows]
    capped = xp.tanh(ratio) if smooth else xp.minimum(ratio, 1.0)
    white = capped * 10 ** (-freq / 4000) * (ratio >= 10 ** (WHITENING_FLOOR_DB / 20))
    energy = xp.where(peak, white * white, 0.0)

    pitch = 12 * xp.log2(xp.maximum(freq, 1.0) / 440.0) + 9   # A440 is pitch class 9
    classes = []
    for pc in range(12):
        total = 0.0
        for semitone, strength in harmonic_table():
            distance = xp.abs((pitch - semitone - pc + 6) % 12 - 6)
            total = total + xp.where(distance <= 0.5, xp.cos(np.pi * distance), 0.0) * strength ** 2
        classes.append(xp.sum(energy * total, axis=1))
    return xp.stack(classes, axis=1)


def n_bars(gap_sec, bpm_a, bpm_b):
    return int(round(beats_elapsed(gap_sec, bpm_a, bpm_b, gap_sec) / BAR_BEATS))


def bar_matrix(n_frames, gap_sec, bpm_a, bpm_b):
    """(S, n_frames): row s averages the chroma frames whose middle falls in bar s of the tempo ramp."""
    bars = n_bars(gap_sec, bpm_a, bpm_b)
    edges = np.minimum(time_at_beat(np.arange(bars + 1) * BAR_BEATS, bpm_a, bpm_b, gap_sec), gap_sec)
    middles = (np.arange(n_frames) * CHROMA_HOP + CHROMA_FFT / 2) / SAMPLE_RATE
    bar = np.clip(np.searchsorted(edges, middles, side="right") - 1, 0, bars - 1)
    matrix = np.zeros((bars, n_frames), np.float32)
    matrix[bar, np.arange(n_frames)] = 1.0
    return matrix / matrix.sum(axis=1, keepdims=True)


def bar_chroma(gap_audio, bpm_a, bpm_b, low_hz=CHROMA_LOW_HZ, smooth=False):
    """Each bar's mean HPCP, the energy in each pitch class. (2, n) -> (S, 12)"""
    xp = mx if isinstance(gap_audio, mx.array) else np
    mono = gap_audio.mean(axis=0)
    # the hop is half a frame, so each frame is two neighbouring half-frame chunks
    halves = mono[: (mono.shape[0] // CHROMA_HOP) * CHROMA_HOP].reshape(-1, CHROMA_HOP)
    window = np.hanning(CHROMA_FFT).astype(np.float32)
    frames = xp.concatenate([halves[:-1], halves[1:]], axis=1) * xp.array(window)
    n_frames = frames.shape[0]
    spectrum = xp.fft.rfft(frames, axis=-1)
    # scaled like Essentia's normalized window, so a full-scale sine peaks at about 1
    magnitude = xp.sqrt(xp.real(spectrum) ** 2 + xp.imag(spectrum) ** 2 + 1e-30) * (2 / window.sum())
    chroma = hpcp_frames(magnitude, low_hz, smooth)
    return xp.array(bar_matrix(n_frames, mono.shape[0] / SAMPLE_RATE, bpm_a, bpm_b)) @ chroma


def key_log_probs(chroma, kappa=KAPPA, threshold=True):
    """log q_s: each bar's correlation with the 24 templates, softmaxed at temperature kappa. -> (S, 24)"""
    xp = mx if isinstance(chroma, mx.array) else np
    templates = key_templates()
    templates = templates - templates.mean(axis=1, keepdims=True)
    templates = templates / np.linalg.norm(templates, axis=1, keepdims=True)
    # Essentia's Key zeroes pitch classes under 0.2 of the loudest before correlating
    chroma = chroma / (chroma.max(axis=1, keepdims=True) + 1e-20)
    if threshold:
        chroma = chroma * (chroma >= 0.2)
    centred = chroma - chroma.mean(axis=1, keepdims=True)
    centred = centred / xp.sqrt(xp.sum(centred * centred, axis=1, keepdims=True) + 1e-20)
    logits = (centred @ xp.array(templates.T.astype(np.float32))) / kappa
    logits = logits - logits.max(axis=1, keepdims=True)
    return logits - xp.log(xp.sum(xp.exp(logits), axis=1, keepdims=True))


def key_target(key_a, key_b, bars, schedule="step"):
    """(S, 24): (1 - alpha_s) y_A + alpha_s y_B. alpha_s rises linearly from 0 to 1, or steps from 0 to 1
    at the middle bar."""
    s = np.arange(bars)
    alpha = s / (bars - 1) if schedule == "linear" else (s >= bars // 2).astype(np.float32)
    eye = np.eye(24, dtype=np.float32)
    return ((1 - alpha)[:, None] * eye[key_index(key_a)] + alpha[:, None] * eye[key_index(key_b)]).astype(np.float32)


def key_loss(gap_audio, target, bpm_a, bpm_b, kappa=KAPPA, low_hz=CHROMA_LOW_HZ, smooth=False):
    """Proposal eq. key: mean over bars of CE(target_s, q_s). smooth uses the tanh cap and skips the 0.2
    threshold, for a denser gradient; scoring should keep the default, which matches Essentia."""
    xp = mx if isinstance(gap_audio, mx.array) else np
    log_q = key_log_probs(bar_chroma(gap_audio, bpm_a, bpm_b, low_hz, smooth), kappa, threshold=not smooth)
    return xp.mean(-xp.sum(xp.array(target) * log_q, axis=1))
