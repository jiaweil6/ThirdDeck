# Tests for B0 (scripts/run_b0.py) on synthetic songs, where we know where every kick and tone is.
# No SA3 needed, but the rubberband command line tool has to be installed. Run from the repo root:
#   python -m pytest tests

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_DIR), str(REPO_DIR / "scripts")]
from run_b0 import (  # noqa: E402
    ONSET_HOP, TAPER_BEATS, beat_lag, beats_elapsed, mix_b0, split_bands, time_at_beat, warp)
from thirddeck.data.clips import SAMPLE_RATE, build_clip  # noqa: E402

needs_rubberband = pytest.mark.skipif(shutil.which("rubberband") is None or shutil.which("ffmpeg") is None,
                                      reason="needs the rubberband command line tool and ffmpeg")


def kicks(times, n_samples, pitch_hz=60.0):
    """Mono kick drums (decaying sine, 150 ms) at the given times in seconds."""
    out = np.zeros(n_samples, np.float32)
    t = np.arange(int(0.15 * SAMPLE_RATE)) / SAMPLE_RATE
    kick = (0.3 * np.sin(2 * np.pi * pitch_hz * t) * np.exp(-t / 0.04)).astype(np.float32)
    for time in times:
        i = int(round(time * SAMPLE_RATE))
        if 0 <= i < n_samples:
            out[i:i + len(kick)] += kick[:n_samples - i]
    return out


def tone(hz, n_samples, amplitude=0.2):
    return (amplitude * np.sin(2 * np.pi * hz * np.arange(n_samples) / SAMPLE_RATE)).astype(np.float32)


def power_at(audio, hz, width_hz=0.5):
    """Power of the mono mix within +-width_hz of hz, Hann window."""
    mono = audio.mean(axis=0)
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / SAMPLE_RATE)
    return spectrum[np.abs(freqs - hz) <= width_hz].sum()


def band(mono, low_hz, high_hz):
    """Keep only low_hz to high_hz of a mono signal (FFT mask)."""
    spectrum = np.fft.rfft(mono)
    freqs = np.fft.rfftfreq(len(mono), 1 / SAMPLE_RATE)
    spectrum[(freqs < low_hz) | (freqs > high_hz)] = 0
    return np.fft.irfft(spectrum, n=len(mono))


def kick_starts(mono, threshold=0.3):
    """Times (s) where the signal first goes above threshold * peak, at least 0.2 s apart."""
    above = np.flatnonzero(np.abs(mono) > threshold * np.abs(mono).max())
    return above[np.insert(np.diff(above) > 0.2 * SAMPLE_RATE, 0, True)] / SAMPLE_RATE


def two_songs(n_seconds=60, a_pitch=300.0, b_pitch=300.0, b_late=0.0, tones=False):
    """A: kicks every 0.5 s (120 BPM). B: kicks every 0.6 s (100 BPM), b_late seconds after B's beat grid.
    With tones, A also has a 47 Hz bassline and a 1 kHz tone, B a 91 Hz bassline and a 3 kHz tone."""
    n = n_seconds * SAMPLE_RATE
    a = kicks(np.arange(0, n_seconds, 0.5), n, a_pitch)
    b = kicks(b_late + np.arange(0, n_seconds, 0.6), n, b_pitch)
    if tones:
        a = a + tone(47, n) + tone(1000, n, 0.05)
        b = b + tone(91, n) + tone(3000, n, 0.05)
    return np.stack([a, a]), np.stack([b, b])


def test_split_bands():
    n = 4 * SAMPLE_RATE
    audio = np.stack([tone(50, n) + tone(2000, n)] * 2)
    lows, highs = split_bands(audio)
    np.testing.assert_allclose(lows + highs, audio, atol=1e-6)   # nothing lost or added
    middle = slice(SAMPLE_RATE, 3 * SAMPLE_RATE)                   # away from the FFT's wrap-around at the ends
    assert power_at(lows[:, middle], 50) > 1000 * power_at(highs[:, middle], 50)
    assert power_at(highs[:, middle], 2000) > 1000 * power_at(lows[:, middle], 2000)


def test_ramp():
    # 120 -> 100 BPM over 17 s: (120 + 100) / 2 BPM on average, so 17 * 110 / 60 beats
    assert beats_elapsed(17.0, 120, 100, 17.0) == pytest.approx(17 * 110 / 60)
    for t in [0.0, 1.0, 8.5, 17.0]:
        assert time_at_beat(beats_elapsed(t, 120, 100, 17.0), 120, 100, 17.0) == pytest.approx(t)
    assert time_at_beat(10, 120, 120, 17.0) == pytest.approx(5.0)   # same tempo: just 60 / bpm per beat


@needs_rubberband
def test_warp_puts_beats_where_asked():
    # kicks every 0.6 s, warped so kick k lands on beat k of a 120 -> 100 BPM ramp; within 5 ms
    times = 0.3 + np.arange(30) * 0.6
    audio = np.stack([kicks(times, 20 * SAMPLE_RATE)] * 2)
    ramp_sec = 29 * 120 / 220                     # 29 beats at the average tempo
    targets = 0.3 + time_at_beat(np.arange(30), 120, 100, ramp_sec)
    out_len = int((targets[-1] + 1.0) * SAMPLE_RATE)
    warped = warp(audio, times * SAMPLE_RATE, targets * SAMPLE_RATE, out_len)
    assert warped.shape == (2, out_len)
    starts = kick_starts(warped[0])
    assert len(starts) == 30
    assert np.max(np.abs(starts - targets)) < 0.005


def test_beat_lag():
    # B's kicks are 40 ms late against A's, found within one onset hop
    max_shift = int(round(0.25 * SAMPLE_RATE / ONSET_HOP)) * ONSET_HOP
    n = 16 * SAMPLE_RATE
    a_part = np.stack([kicks(np.arange(0, 16, 0.5), n)] * 2)
    b_region = np.stack([kicks(max_shift / SAMPLE_RATE + 0.040 + np.arange(0, 16, 0.5), n + 2 * max_shift)] * 2)
    lag, correlation = beat_lag(a_part, b_region, max_shift)
    assert abs(lag / SAMPLE_RATE * 1000 - 40) <= ONSET_HOP / SAMPLE_RATE * 1000
    assert correlation > 0.5   # clean kicks line up almost perfectly


def test_no_lag_without_a_beat():
    # steady noise has no beat to line up, so the best correlation stays low
    rng = np.random.default_rng(0)
    max_shift = int(round(0.25 * SAMPLE_RATE / ONSET_HOP)) * ONSET_HOP
    a_part = (0.1 * rng.standard_normal((2, 16 * SAMPLE_RATE))).astype(np.float32)
    b_region = (0.1 * rng.standard_normal((2, 16 * SAMPLE_RATE + 2 * max_shift))).astype(np.float32)
    _, correlation = beat_lag(a_part, b_region, max_shift)
    assert correlation < 0.1


@needs_rubberband
def test_b0_only_changes_the_gap():
    song_a, song_b = two_songs()
    audio, _ = mix_b0(song_a, song_b, a_cue_out_sec=30.0, b_cue_in_sec=30.0, bpm_a=120, bpm_b=100)
    clip = build_clip(song_a, song_b, 30.0, 30.0, 120, 100)
    # both songs untouched outside the transition, so B keeps its own tempo
    assert audio.shape == clip.audio.shape
    np.testing.assert_array_equal(audio[:, :clip.gap_start], clip.audio[:, :clip.gap_start])
    np.testing.assert_array_equal(audio[:, clip.gap_end:], clip.audio[:, clip.gap_end:])

    # inside, the kicks follow the 120 -> 100 BPM ramp: 0.5 s apart at the start, ~0.6 s at the end
    gap_sec = (clip.gap_end - clip.gap_start) / SAMPLE_RATE
    starts = kick_starts(audio[0, clip.gap_start:clip.gap_end])
    expected = time_at_beat(np.arange(len(starts)), 120, 100, gap_sec)
    assert np.max(np.abs(starts - expected)) < 0.015
    assert np.diff(starts)[0] == pytest.approx(0.5, abs=0.01)
    assert np.diff(starts)[-1] == pytest.approx(0.6, abs=0.02)


@needs_rubberband
def test_b0_lines_up_beats_when_the_cue_is_off():
    # B's kicks (pitched at 2 kHz so we can pick them out) are 30 ms after B's cue points. Lined up, they land on
    # the ramp's beats like A's; without lining up they're ~25-30 ms late
    song_a, song_b = two_songs(b_pitch=2000.0, b_late=0.030)
    clip = build_clip(song_a, song_b, 30.0, 30.0, 120, 100)
    gap_sec = (clip.gap_end - clip.gap_start) / SAMPLE_RATE
    total_beats = beats_elapsed(gap_sec, 120, 100, gap_sec)

    def b_kick_errors(audio):
        b_only = band(audio[0, clip.gap_start:clip.gap_end], 1500, 3000)
        starts = kick_starts(b_only, threshold=0.2)
        # from beat 8 (B faded in enough to detect) to where the shift starts fading out at the end
        beats = np.arange(8, np.ceil(total_beats - TAPER_BEATS))
        expected = time_at_beat(beats, 120, 100, gap_sec)
        nearest = np.array([starts[np.argmin(np.abs(starts - e))] for e in expected])
        return nearest - expected

    aligned, info = mix_b0(song_a, song_b, 30.0, 30.0, 120, 100)
    unaligned, _ = mix_b0(song_a, song_b, 30.0, 30.0, 120, 100, align_beats=False)
    assert 15 < info["beat_lag_ms"] < 40 and info["beat_correlation"] > 0.5
    assert np.max(np.abs(b_kick_errors(aligned))) < 0.010
    assert np.mean(b_kick_errors(unaligned)) > 0.020


@needs_rubberband
def test_b0_bass_swap_and_crossfade():
    song_a, song_b = two_songs(tones=True)
    audio, info = mix_b0(song_a, song_b, 30.0, 30.0, 120, 100)
    clip = build_clip(song_a, song_b, 30.0, 30.0, 120, 100)
    gap_sec = (clip.gap_end - clip.gap_start) / SAMPLE_RATE

    # bass swap on beat 16 of the ramp: only A's bassline before, only B's after
    swap = int(info["bass_swap_sec"] * SAMPLE_RATE)
    assert swap == pytest.approx(clip.gap_start + time_at_beat(16, 120, 100, gap_sec) * SAMPLE_RATE, abs=SAMPLE_RATE // 100)
    before = audio[:, swap - 3 * SAMPLE_RATE:swap - SAMPLE_RATE]
    after = audio[:, swap + SAMPLE_RATE:swap + 3 * SAMPLE_RATE]
    assert power_at(before, 47) > 1000 * power_at(before, 91)
    assert power_at(after, 91) > 1000 * power_at(after, 47)

    # highs crossfade: A's 1 kHz tone at the start of the transition, B's 3 kHz tone at the end. Measured over
    # +-20 Hz because Rubber Band resets the phase at each kick, which spreads a steady tone over ~+-20 Hz
    start = audio[:, clip.gap_start:clip.gap_start + SAMPLE_RATE]
    end = audio[:, clip.gap_end - SAMPLE_RATE:clip.gap_end]
    assert power_at(start, 1000, 20) > 100 * power_at(start, 3000, 20)
    assert power_at(end, 3000, 20) > 100 * power_at(end, 1000, 20)
