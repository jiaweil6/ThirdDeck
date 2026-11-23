# Tests for the beat loss (thirddeck/guidance/beat.py) on synthetic drum clicks. Needs torch and Beat This!, so run
# with the SA3 venv:
#   .venv/bin/python -m pytest tests/test_beat_loss.py

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("beat_this")

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from beat_this.inference import Audio2Frames  # noqa: E402

from thirddeck.data.clips import SAMPLE_RATE, SAMPLES_PER_LATENT, TransitionClip, time_at_beat  # noqa: E402
from thirddeck.guidance.beat import FPS, BeatLoss, beat_logits, cue_offset_sec, target_pulse  # noqa: E402

BPM = 120.0
GAP_SEC = 32 * 60 / BPM   # 16 s, rounded to whole latent frames in make_clip


def clicks(seconds, beat_times):
    """(2, n) float32 drum track: a kick on every beat, a brighter one on every 4th."""
    n = int(seconds * SAMPLE_RATE)
    mono = np.zeros(n, np.float32)
    t = np.arange(int(0.15 * SAMPLE_RATE)) / SAMPLE_RATE
    rng = np.random.default_rng(0)
    for i, time in enumerate(beat_times):
        start = int(time * SAMPLE_RATE)
        if 0 <= start < n:
            pitch = 120.0 if i % 4 == 0 else 60.0
            hit = np.exp(-t * 30) * np.sin(2 * np.pi * pitch * t) + 0.1 * np.exp(-t * 80) * rng.standard_normal(len(t))
            end = min(n, start + len(hit))
            mono[start:end] += 0.5 * hit[:end - start]
    return np.stack([mono, mono])


def make_clip(gap_shift_sec=0.0):
    """12 s of clicks, a 32-beat gap, 12 s of clicks, all at BPM. The gap's clicks are shifted by gap_shift_sec."""
    context = 12 * SAMPLE_RATE // SAMPLES_PER_LATENT * SAMPLES_PER_LATENT
    gap = int(round(GAP_SEC * SAMPLE_RATE / SAMPLES_PER_LATENT)) * SAMPLES_PER_LATENT
    total = (2 * context + gap) / SAMPLE_RATE
    period = 60 / BPM
    gap_start = context / SAMPLE_RATE
    grid = np.arange(-40, 80) * period + gap_start
    audio = clicks(total, grid)
    in_gap = (grid >= gap_start) & (grid < gap_start + gap / SAMPLE_RATE)
    audio[:, context:context + gap] = clicks(total, grid[in_gap] + gap_shift_sec)[:, context:context + gap]
    mask = np.ones(audio.shape[1] // SAMPLES_PER_LATENT, np.float32)
    mask[context // SAMPLES_PER_LATENT:(context + gap) // SAMPLES_PER_LATENT] = 0
    return TransitionClip(audio=audio, mask=mask, gap_start=context, gap_end=context + gap)


def gap_of(clip):
    return clip.audio[:, clip.gap_start:clip.gap_end]


def test_pulse_peaks_on_the_ramp():
    # 120 -> 100 BPM, beat 0 at 1 s into the excerpt
    gap_sec = 32 * 60 / 110
    beat, downbeat = target_pulse(int((gap_sec + 2) * FPS), 1.0, gap_sec, 120, 100)
    times = 1.0 + time_at_beat(np.arange(32), 120, 100, gap_sec)
    frames = np.round(times * FPS).astype(int)
    assert np.all(beat[frames] > 0.5)
    peaks = np.flatnonzero((downbeat[1:-1] > downbeat[:-2]) & (downbeat[1:-1] >= downbeat[2:]) & (downbeat[1:-1] > 0.5))
    assert len(peaks) == 8


def test_cue_offset_is_within_half_a_frame():
    assert cue_offset_sec(278.6) == pytest.approx(-0.0395, abs=1e-4)
    half_frame = SAMPLES_PER_LATENT / 2 / SAMPLE_RATE
    for cue in np.random.default_rng(0).uniform(20, 300, 50):
        assert abs(cue_offset_sec(cue)) <= half_frame + 1e-9


def test_logits_match_beat_this():
    # our resampler is torchaudio's, Beat This!'s own is soxr, so they agree closely but not exactly
    audio = make_clip().audio[:, :20 * SAMPLE_RATE]
    ours, _ = beat_logits(torch.tensor(audio))
    ref, _ = Audio2Frames("final0")(audio.T.astype(np.float64), SAMPLE_RATE)
    assert len(ours) == len(ref)
    ours, ref = torch.sigmoid(ours).detach().numpy(), torch.sigmoid(ref).numpy()
    assert np.corrcoef(ours, ref)[0, 1] > 0.99


def test_on_grid_beats_score_better():
    on_grid = make_clip()
    off_grid = make_clip(gap_shift_sec=0.25)   # half a beat late
    loss_on, parts_on, _ = BeatLoss(on_grid, BPM, BPM, device="cpu")(gap_of(on_grid))
    loss_off, _, _ = BeatLoss(off_grid, BPM, BPM, device="cpu")(gap_of(off_grid))
    assert loss_on < loss_off
    assert parts_on["beat_cos"] > 0.5


def test_gradient_step_lowers_loss():
    clip = make_clip(gap_shift_sec=0.05)
    loss_fn = BeatLoss(clip, BPM, BPM, device="cpu")
    gap = gap_of(clip)
    loss, _, grad = loss_fn(gap)
    assert grad.shape == gap.shape
    stepped = gap - 1e-3 * np.sqrt(gap.size) * grad / np.linalg.norm(grad)
    assert loss_fn(stepped)[0] < loss


def test_torch_guide_matches():
    clip = make_clip()
    loss_fn = BeatLoss(clip, BPM, BPM, device="cpu")
    loss, parts = loss_fn.torch_guide(torch.tensor(gap_of(clip)))
    assert float(loss) == pytest.approx(loss_fn(gap_of(clip))[0], abs=1e-4)
    assert set(parts) == {"beat", "beat_cos", "downbeat_cos"}
