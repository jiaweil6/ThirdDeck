# Checks the torch losses (CUDA guidance) give the same values as losses.py (numpy, what scoring uses), and the
# same gradients as the MLX versions when MLX is there. Runs on CPU:
#   .venv/bin/python -m pytest tests/test_losses_torch.py

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.data.clips import SAMPLE_RATE  # noqa: E402
from thirddeck.guidance import losses, losses_torch  # noqa: E402

C_MAJOR = [261.63, 329.63, 392.00]
A_MINOR = [220.00, 261.63, 329.63]
BPM_A, BPM_B = 124.0, 118.0


def music(seed=0, seconds=16.0):
    """(2, n) float32: C major then A minor chords, plus noise, with one quiet stretch so loudness has work to do."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds / 2 * SAMPLE_RATE)) / SAMPLE_RATE
    mono = np.concatenate([sum(0.1 * np.sin(2 * np.pi * f * t) + 0.05 * np.sin(np.pi * f * t) for f in chord)
                           for chord in (C_MAJOR, A_MINOR)])
    mono = mono + 0.02 * rng.standard_normal(mono.shape[0])
    mono[SAMPLE_RATE * 3:SAMPLE_RATE * 5] *= 0.05
    audio = np.stack([mono, 0.9 * mono]).astype(np.float32)
    return audio


def key_args(audio):
    bars = losses.n_bars(audio.shape[1] / SAMPLE_RATE, BPM_A, BPM_B)
    return losses.key_target("C major", "A minor", bars), BPM_A, BPM_B


@pytest.mark.parametrize("smooth", [False, True])
def test_values_match_numpy(smooth):
    audio = music()
    threshold = float(np.median(losses.loudness_db(audio)))
    target = key_args(audio)
    x = torch.from_numpy(audio)

    np.testing.assert_allclose(losses_torch.loudness_db(x).numpy(), losses.loudness_db(audio), rtol=1e-4, atol=1e-3)
    assert float(losses_torch.loudness_loss(x, threshold)) == pytest.approx(
        float(losses.loudness_loss(audio, threshold)), rel=1e-4, abs=1e-4)

    chroma_np = losses.bar_chroma(audio, BPM_A, BPM_B, smooth=smooth)
    chroma_torch = losses_torch.bar_chroma(x, BPM_A, BPM_B, smooth=smooth).numpy()
    np.testing.assert_allclose(chroma_torch, chroma_np, rtol=2e-3, atol=1e-6 * chroma_np.max())
    assert float(losses_torch.key_loss(x, *target, smooth=smooth)) == pytest.approx(
        float(losses.key_loss(audio, *target, smooth=smooth)), rel=2e-3)


def test_gradient_is_finite_and_nonzero():
    audio = music()
    threshold = float(np.median(losses.loudness_db(audio)))
    x = torch.from_numpy(audio).requires_grad_(True)
    loss = losses_torch.loudness_loss(x, threshold) + losses_torch.key_loss(x, *key_args(audio), smooth=True)
    (grad,) = torch.autograd.grad(loss, x)
    assert torch.isfinite(grad).all() and float(grad.norm()) > 0


@pytest.mark.parametrize("smooth", [False, True])
def test_gradients_match_mlx(smooth):
    mx = pytest.importorskip("mlx.core")
    audio = music(seed=1)
    threshold = float(np.median(losses.loudness_db(audio)))
    target = key_args(audio)

    def mlx_loss(a):
        return losses.loudness_loss(a, threshold) + losses.key_loss(a, *target, smooth=smooth)

    mlx_grad = np.array(mx.grad(mlx_loss)(mx.array(audio)))
    x = torch.from_numpy(audio).requires_grad_(True)
    loss = losses_torch.loudness_loss(x, threshold) + losses_torch.key_loss(x, *target, smooth=smooth)
    (torch_grad,) = torch.autograd.grad(loss, x)
    torch_grad = torch_grad.numpy()

    cosine = float((mlx_grad * torch_grad).sum() / (np.linalg.norm(mlx_grad) * np.linalg.norm(torch_grad)))
    assert cosine > 0.999
    assert np.linalg.norm(torch_grad) == pytest.approx(np.linalg.norm(mlx_grad), rel=1e-2)
