# Tests for thirddeck/audio.py (no SA3 needed). Run from the repo root:
#   python -m pytest tests
# The resampling test is skipped if ffmpeg isn't there.

import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import load_audio, save_wav  # noqa: E402
from thirddeck.data.clips import SAMPLE_RATE  # noqa: E402


def write_raw_wav(path, pcm, sample_rate):
    """Write int16 samples (n, channels) as a wav with the wave module, to make test files save_wav can't."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def test_round_trip(tmp_path):
    # 16-bit only loses what's below one step, 1 / 32767
    audio = np.random.default_rng(0).uniform(-0.9, 0.9, (2, SAMPLE_RATE)).astype(np.float32)
    save_wav(tmp_path / "x.wav", audio)
    loaded = load_audio(tmp_path / "x.wav")
    assert loaded.shape == audio.shape and loaded.dtype == np.float32
    assert np.max(np.abs(loaded - audio)) <= 1 / 32767 + 1e-7


def test_clipping_and_nan(tmp_path):
    save_wav(tmp_path / "loud.wav", np.array([[1.5, -2.0, 0.5]] * 2, dtype=np.float32))
    np.testing.assert_allclose(load_audio(tmp_path / "loud.wav")[0, :2], [1.0, -1.0])
    with pytest.raises(ValueError, match="NaN"):
        save_wav(tmp_path / "bad.wav", np.array([[0.0, np.nan]] * 2, dtype=np.float32))


def test_mono_becomes_stereo(tmp_path):
    pcm = (np.linspace(-0.5, 0.5, 1000) * 32767).astype(np.int16)[:, None]
    write_raw_wav(tmp_path / "mono.wav", pcm, SAMPLE_RATE)
    loaded = load_audio(tmp_path / "mono.wav")
    assert loaded.shape == (2, 1000)
    np.testing.assert_array_equal(loaded[0], loaded[1])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_other_sample_rates_get_resampled(tmp_path):
    # a 48 kHz wav goes through ffmpeg and comes back at 44.1 kHz, like song2.mp3 in the pilot
    t = np.arange(48000) / 48000
    pcm = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    write_raw_wav(tmp_path / "48k.wav", np.stack([pcm, pcm], axis=1), 48000)
    loaded = load_audio(tmp_path / "48k.wav")
    assert loaded.shape[0] == 2
    assert abs(loaded.shape[1] - SAMPLE_RATE) <= 64   # one second, give or take ffmpeg's edges
