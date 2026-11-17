# Tests for thirddeck/data/clips.py (no SA3 needed). Run from the repo root:
#   python -m pytest tests
# The pilot-song test is skipped if data/pilot/ or ffmpeg isn't there.

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.data.clips import (  # noqa: E402
    DEFAULT_PROMPT, SAMPLE_RATE, SAMPLES_PER_LATENT, build_clip, gap_seconds, read_clip_list,
    seconds_to_samples, splice_gap)

PILOT_DIR = REPO_DIR / "data" / "pilot"


def fake_song(seconds, seed):
    """(2, n) float32 noise, quiet enough that build_clip's clipping never kicks in."""
    rng = np.random.default_rng(seed)
    return (0.3 * rng.standard_normal((2, int(seconds * SAMPLE_RATE)))).astype(np.float32)


def load_song(path):
    """Decode with ffmpeg to (2, n) float32 at 44.1 kHz. song2.mp3 is 48 kHz, so it gets resampled."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2",
                          "-ar", str(SAMPLE_RATE), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()


def check_clip(clip, song_a, song_b, a_cue_out_sec, b_cue_in_sec):
    """Checks that hold for any clip: frame-aligned lengths, mask matches the gap, context copied as is."""
    n = clip.audio.shape[1]
    assert clip.audio.dtype == np.float32
    assert n % SAMPLES_PER_LATENT == 0
    assert clip.gap_start % SAMPLES_PER_LATENT == 0
    assert clip.gap_end % SAMPLES_PER_LATENT == 0
    assert clip.mask.shape == (n // SAMPLES_PER_LATENT,)

    # SA3's rule for its keep mask, copied from run_generation in sa3_gradio.py
    start_sec, end_sec = clip.gap_range_sec
    s0 = int(round(start_sec * SAMPLE_RATE / SAMPLES_PER_LATENT))
    s1 = int(round(end_sec * SAMPLE_RATE / SAMPLES_PER_LATENT))
    sa3_mask = np.ones(n // SAMPLES_PER_LATENT, dtype=np.float32)
    sa3_mask[s0:s1] = 0.0
    np.testing.assert_array_equal(clip.mask, sa3_mask)

    # outside the gap the clip is the original audio, sample for sample
    a_cue_out = seconds_to_samples(a_cue_out_sec)
    b_cue_in = seconds_to_samples(b_cue_in_sec)
    context_len = clip.gap_start
    np.testing.assert_array_equal(clip.audio[:, :clip.gap_start],
                                  np.clip(song_a[:, a_cue_out - context_len:a_cue_out], -1, 1))
    np.testing.assert_array_equal(clip.audio[:, clip.gap_end:],
                                  np.clip(song_b[:, b_cue_in:b_cue_in + context_len], -1, 1))


def test_lengths_and_mask():
    song_a, song_b = fake_song(60, seed=0), fake_song(60, seed=1)
    clip = build_clip(song_a, song_b, a_cue_out_sec=30, b_cue_in_sec=30, bpm_a=120, bpm_b=120)
    check_clip(clip, song_a, song_b, 30, 30)

    # 32 beats at 120 BPM is 16 s = 172.27 frames, rounds to 172
    assert (clip.gap_end - clip.gap_start) == 172 * SAMPLES_PER_LATENT
    assert int((clip.mask == 0).sum()) == 172
    # 12 s of context = 129.2 frames, rounds to 129 on each side
    assert clip.gap_start == 129 * SAMPLES_PER_LATENT
    assert clip.mask.shape == (129 + 172 + 129,)


def test_tempo_ramp():
    # 120 -> 128 BPM: 32 beats at the average, 124 BPM, = 15.48 s = 166.7 frames, rounds to 167
    assert gap_seconds(120, 128) == pytest.approx(32 * 60 / 124)
    assert gap_seconds(128, 120) == gap_seconds(120, 128)
    song_a, song_b = fake_song(60, seed=0), fake_song(60, seed=1)
    clip = build_clip(song_a, song_b, a_cue_out_sec=30, b_cue_in_sec=30, bpm_a=120, bpm_b=128)
    check_clip(clip, song_a, song_b, 30, 30)
    assert int((clip.mask == 0).sum()) == 167


def test_crossfade_ends():
    # The gap should start as pure A (right after its cue-out) and end as pure B (right before its cue-in).
    song_a, song_b = fake_song(60, seed=0), fake_song(60, seed=1)
    clip = build_clip(song_a, song_b, a_cue_out_sec=30, b_cue_in_sec=30, bpm_a=120, bpm_b=120)
    a_cue_out = seconds_to_samples(30)
    b_cue_in = seconds_to_samples(30)
    np.testing.assert_allclose(clip.audio[:, clip.gap_start], song_a[:, a_cue_out], atol=1e-6)
    np.testing.assert_allclose(clip.audio[:, clip.gap_end - 1], song_b[:, b_cue_in - 1], atol=1e-6)


def test_not_enough_lead_in_from_b():
    # 32 beats at 90 BPM needs ~21.4 s of B before the cue-in
    song_a, song_b = fake_song(60, seed=0), fake_song(60, seed=1)
    with pytest.raises(ValueError, match="cue-in"):
        build_clip(song_a, song_b, a_cue_out_sec=30, b_cue_in_sec=15, bpm_a=90, bpm_b=90)


def test_splice_gap():
    # generated audio inside the gap, original outside it, apart from the 20 ms fades at the seams
    song_a, song_b = fake_song(60, seed=0), fake_song(60, seed=1)
    clip = build_clip(song_a, song_b, a_cue_out_sec=30, b_cue_in_sec=30, bpm_a=120, bpm_b=120)
    generated = fake_song(clip.audio.shape[1] / SAMPLE_RATE, seed=2)
    out = splice_gap(generated, clip)
    fade_len = int(0.02 * SAMPLE_RATE)
    np.testing.assert_array_equal(out[:, clip.gap_start:clip.gap_end], generated[:, clip.gap_start:clip.gap_end])
    np.testing.assert_array_equal(out[:, :clip.gap_start - fade_len], clip.audio[:, :clip.gap_start - fade_len])
    np.testing.assert_array_equal(out[:, clip.gap_end + fade_len:], clip.audio[:, clip.gap_end + fade_len:])


def test_read_clip_list(tmp_path):
    header = "clip_id,song_a,song_b,a_cue_out_sec,b_cue_in_sec,bpm_a,bpm_b,prompt\n"
    clip_list = tmp_path / "clips.csv"
    clip_list.write_text(header
                         + "one,a.mp3,b.mp3,153,22,106.7,90.5,\n"
                         + 'two,a.mp3,b.mp3,60,30,120,124,"filtered breakdown, airy pads"\n')
    rows = read_clip_list(clip_list)
    assert rows[0]["a_cue_out_sec"] == 153.0 and rows[0]["bpm_b"] == 90.5
    assert rows[0]["prompt"] == DEFAULT_PROMPT                     # blank prompt gets the default
    assert rows[1]["prompt"] == "filtered breakdown, airy pads"   # commas inside quotes survive

    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text(header + "one,a.mp3,b.mp3,153,22,90,90,\n" * 2)
    with pytest.raises(ValueError, match="unique"):
        read_clip_list(duplicate)

    # the real pilot list parses too
    assert read_clip_list(REPO_DIR / "configs" / "pilot_clips.csv")[0]["clip_id"] == "pilot"


@pytest.mark.skipif(not (PILOT_DIR / "song1.mp3").exists() or shutil.which("ffmpeg") is None,
                    reason="needs data/pilot/song1.mp3, song2.mp3 and ffmpeg")
def test_pilot_songs():
    # Cue points from the zero-shot notebook, tempos are librosa estimates (A ~106.7, B ~90.5 BPM)
    song_a = load_song(PILOT_DIR / "song1.mp3")
    song_b = load_song(PILOT_DIR / "song2.mp3")
    clip = build_clip(song_a, song_b, a_cue_out_sec=153, b_cue_in_sec=22, bpm_a=106.7, bpm_b=90.5)
    check_clip(clip, song_a, song_b, 153, 22)

    # 32 beats at the average 98.6 BPM = 19.47 s = 209.7 frames, rounds to 210 (19.50 s)
    assert int((clip.mask == 0).sum()) == 210
    assert clip.audio.shape == (2, (129 + 210 + 129) * SAMPLES_PER_LATENT)
