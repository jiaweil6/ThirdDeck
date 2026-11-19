# Tests for the key loss (thirddeck/guidance/losses.py) on synthetic chords. Needs MLX, so run with the SA3 venv:
#   .venv/bin/python -m pytest tests/test_key_loss.py

import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.data.clips import SAMPLE_RATE, time_at_beat  # noqa: E402
from thirddeck.guidance.losses import (  # noqa: E402
    CHROMA_FFT, CHROMA_HOP, bar_chroma, bar_matrix, key_index, key_log_probs, key_loss, key_target, n_bars)

C_MAJOR = [261.63, 329.63, 392.00]   # C E G
A_MINOR = [220.00, 261.63, 329.63]   # A C E
FS_MAJOR = [369.99, 466.16, 554.37]  # F# A# C#


def chords(*chord_list, seconds=8.0):
    """(2, n) float32, each chord held for `seconds`, with an octave below to make it less pure."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    mono = np.concatenate([sum(0.1 * np.sin(2 * np.pi * f * t) + 0.05 * np.sin(np.pi * f * t) for f in chord)
                           for chord in chord_list])
    return np.stack([mono, mono]).astype(np.float32)


def test_key_index():
    assert key_index("C major") == 0
    assert key_index("A minor") == 21
    assert key_index("Bb minor") == key_index("A# minor") == 22


def test_bars_follow_the_tempo_ramp():
    # 120 -> 100 BPM: bars get longer, and the bar edges are time_at_beat's
    gap_sec = 32 * 60 / 110
    frames = 1 + (int(gap_sec * SAMPLE_RATE) - CHROMA_FFT) // CHROMA_HOP
    matrix = bar_matrix(frames, gap_sec, 120, 100)
    assert matrix.shape[0] == n_bars(gap_sec, 120, 100) == 8
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0, rtol=1e-6)
    frames_per_bar = (matrix > 0).sum(axis=1)
    assert frames_per_bar[-1] > frames_per_bar[0]
    second_bar_start = time_at_beat(4, 120, 100, gap_sec)
    first_frame = np.flatnonzero(matrix[1])[0]
    assert abs((first_frame * CHROMA_HOP + CHROMA_FFT / 2) / SAMPLE_RATE - second_bar_start) < CHROMA_HOP / SAMPLE_RATE


def test_each_bar_finds_its_chord():
    # C major for 4 bars, then A minor for 4 (120 BPM, 2 s bars)
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    names = [n + " major" for n in names] + [n + " minor" for n in names]
    log_q = key_log_probs(bar_chroma(chords(C_MAJOR, A_MINOR), 120, 120))
    assert [names[i] for i in log_q.argmax(axis=1)] == ["C major"] * 4 + ["A minor"] * 4


def test_targets():
    step = key_target("C major", "A minor", 8)
    assert (step[:4].argmax(axis=1) == 0).all() and (step[4:].argmax(axis=1) == 21).all()
    np.testing.assert_allclose(step.max(axis=1), 1.0)
    linear = key_target("C major", "A minor", 8, schedule="linear")
    np.testing.assert_allclose(linear[:, 0], np.linspace(1, 0, 8), atol=1e-6)
    np.testing.assert_allclose(linear.sum(axis=1), 1.0, atol=1e-6)


def test_right_target_scores_lower():
    audio = chords(C_MAJOR, FS_MAJOR)
    right = key_loss(audio, key_target("C major", "F# major", 8), 120, 120)
    swapped = key_loss(audio, key_target("F# major", "C major", 8), 120, 120)
    assert right < 0.5 * swapped


def test_mlx_matches_numpy_and_descends():
    # MLX gives the numpy value, and a few gradient steps on the audio itself bring the loss down
    audio = chords(FS_MAJOR, FS_MAJOR)
    target = key_target("C major", "C major", 8)
    assert key_loss(mx.array(audio), target, 120, 120).item() == pytest.approx(float(key_loss(audio, target, 120, 120)),
                                                                              rel=1e-4)
    x = mx.array(audio)
    loss_and_grad = mx.value_and_grad(lambda a: key_loss(a, target, 120, 120))
    first, _ = loss_and_grad(x)
    for _ in range(20):
        loss, grad = loss_and_grad(x)
        x = x - 0.02 * grad / mx.sqrt(mx.mean(grad * grad))
    assert bool(mx.all(mx.isfinite(grad)).item())
    assert loss.item() < first.item()
