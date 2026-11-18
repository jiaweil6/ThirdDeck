"""Metric primitives for evaluating generated transition gaps."""

import numpy as np
from scipy.spatial import cKDTree


def dropout(audio, sample_rate, threshold_db=-45.0, minimum_sec=0.5, frame_sec=0.01):
    """Whether a gap contains a contiguous RMS interval below the dBFS threshold."""
    audio = np.asarray(audio)
    if audio.ndim != 2 or audio.shape[1] == 0:
        raise ValueError("audio must be a non-empty (channels, samples) array")
    if not np.isfinite(audio).all():
        raise ValueError("audio contains NaN or infinite samples")
    if sample_rate <= 0 or minimum_sec <= 0 or frame_sec <= 0:
        raise ValueError("sample_rate, minimum_sec, and frame_sec must be positive")

    frame_size = max(1, int(round(sample_rate * frame_sec)))
    frame_count = audio.shape[1] // frame_size
    if frame_count == 0:
        return False

    frames = audio[:, :frame_count * frame_size].reshape(audio.shape[0], frame_count, frame_size)
    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=(0, 2)))
    frame_db = 20 * np.log10(np.maximum(frame_rms, 1e-12))
    below = frame_db < threshold_db
    minimum_frames = int(np.ceil(minimum_sec / frame_sec))
    run = 0
    for is_below in below:
        run = run + 1 if is_below else 0
        if run >= minimum_frames:
            return True
    return False


def target_beat_times(gap_sec, bpm_a, bpm_b, n_beats=32, constant_bpm=False):
    """Beat times for a 32-beat transition, with a linear-in-time tempo ramp."""
    if gap_sec <= 0 or bpm_a <= 0 or bpm_b <= 0 or n_beats <= 0:
        raise ValueError("gap_sec, tempos, and n_beats must be positive")

    beats = np.arange(n_beats, dtype=np.float64)
    if constant_bpm or np.isclose(bpm_a, bpm_b):
        return beats * (60.0 / bpm_a)

    slope = (bpm_b - bpm_a) / gap_sec
    if np.isclose(slope, 0.0):
        return beats * (60.0 / bpm_a)
    discriminant = bpm_a ** 2 + 120.0 * slope * beats
    if np.any(discriminant < 0):
        raise ValueError("tempo ramp does not support the requested beat count")
    times = (-bpm_a + np.sqrt(discriminant)) / slope
    if not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("could not construct target beat times")
    return times


def beat_f_measure(predicted, reference, tolerance_sec=0.07):
    """One-to-one beat F-measure with the standard 70 ms tolerance by default."""
    predicted = np.sort(np.asarray(predicted, dtype=np.float64).reshape(-1))
    reference = np.sort(np.asarray(reference, dtype=np.float64).reshape(-1))
    if not np.isfinite(predicted).all() or not np.isfinite(reference).all():
        raise ValueError("beat times must be finite")
    if tolerance_sec <= 0:
        raise ValueError("tolerance_sec must be positive")
    if len(predicted) == 0 and len(reference) == 0:
        return 1.0
    if len(predicted) == 0 or len(reference) == 0:
        return 0.0

    i = j = matches = 0
    while i < len(predicted) and j < len(reference):
        difference = predicted[i] - reference[j]
        if abs(difference) <= tolerance_sec:
            matches += 1
            i += 1
            j += 1
        elif difference < 0:
            i += 1
        else:
            j += 1
    return 2.0 * matches / (len(predicted) + len(reference))


_PITCH_CLASSES = {
    "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4,
    "FB": 4, "E#": 5, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8,
    "A": 9, "A#": 10, "BB": 10, "B": 11, "CB": 11,
}


def key_identity(key, scale=None):
    """Normalize key names, including enharmonic equivalents, for key comparisons."""
    if scale is None:
        parts = str(key).strip().replace(":", " ").split()
        if len(parts) != 2:
            raise ValueError(f"key must include tonic and scale, got {key!r}")
        key, scale = parts
    tonic = str(key).strip().upper()
    normalized_scale = str(scale).strip().lower()
    if tonic not in _PITCH_CLASSES or normalized_scale not in {"major", "minor"}:
        raise ValueError(f"unsupported key: {key!r} {scale!r}")
    return _PITCH_CLASSES[tonic], normalized_scale


def key_accuracy(predicted, targets):
    """Return (number of matching bars, number of scored bars)."""
    if len(predicted) != len(targets):
        raise ValueError("predicted and target key lists must have equal length")
    if not predicted:
        raise ValueError("at least one bar is required for key accuracy")
    def identity(value):
        if (isinstance(value, tuple) and len(value) == 2 and
                isinstance(value[0], (int, np.integer)) and 0 <= value[0] < 12):
            return int(value[0]), str(value[1]).lower()
        return key_identity(*value)

    correct = sum(identity(prediction) == identity(target)
                  for prediction, target in zip(predicted, targets))
    return correct, len(predicted)


def realism_membership(generated_embeddings, reference_embeddings, k=3):
    """Kynkäänniemi precision membership: generated samples inside the reference manifold."""
    generated = np.asarray(generated_embeddings, dtype=np.float64)
    reference = np.asarray(reference_embeddings, dtype=np.float64)
    if generated.ndim != 2 or reference.ndim != 2:
        raise ValueError("embeddings must be two-dimensional arrays")
    if generated.shape[1] != reference.shape[1]:
        raise ValueError("generated and reference embedding dimensions differ")
    if not np.isfinite(generated).all() or not np.isfinite(reference).all():
        raise ValueError("embeddings contain NaN or infinite values")
    if len(generated) == 0 or len(reference) <= k or k < 1:
        raise ValueError("realism precision requires generated samples and more than k references")

    reference_tree = cKDTree(reference)
    radii = reference_tree.query(reference, k=k + 1)[0][:, -1]
    search_radius = float(np.max(radii))
    memberships = []
    for sample in generated:
        candidates = reference_tree.query_ball_point(sample, search_radius)
        if not candidates:
            memberships.append(False)
            continue
        candidates = np.asarray(candidates, dtype=np.intp)
        distances = np.linalg.norm(reference[candidates] - sample, axis=1)
        memberships.append(bool(np.any(distances <= radii[candidates])))
    return np.asarray(memberships, dtype=bool)


def realism_score(generated_embeddings, reference_embeddings, k=3):
    """Kynkäänniemi precision, the share of generated samples in the reference manifold."""
    return float(np.mean(realism_membership(generated_embeddings, reference_embeddings, k=k)))
