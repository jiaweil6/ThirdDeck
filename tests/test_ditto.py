# DITTO sampler on CPU with a toy model and decoder, so it runs without SA3 or a GPU: with no iterations it must
# give pingpong's sample exactly, and Adam on the noises must lower the loss.

import sys
import types

import torch

# stand-ins for the SA3 package, so thirddeck.sa3_torch (pingpong) imports without it
stub = types.ModuleType("stable_audio_3")
stub.StableAudioModel = None
configs = types.ModuleType("stable_audio_3.model_configs")
configs.all_models = {}
sys.modules.setdefault("stable_audio_3", stub)
sys.modules.setdefault("stable_audio_3.model_configs", configs)

from thirddeck.data.clips import SAMPLES_PER_LATENT  # noqa: E402
from thirddeck.guidance import ditto  # noqa: E402
from thirddeck.guidance.guides import CONTEXT_FRAMES  # noqa: E402
from thirddeck.sa3_torch import pingpong  # noqa: E402

T, GAP = 40, (12, 28)


def toy_decode(latents):
    # (1, C, T) -> (2, T * SAMPLES_PER_LATENT): channel mean held for each frame
    return latents.mean(dim=1).repeat_interleave(SAMPLES_PER_LATENT, dim=-1).expand(2, -1)


def setup():
    torch.manual_seed(0)
    weight = torch.randn(4, 4) * 0.1
    model_fn = lambda x, t: torch.einsum("ij,bjt->bit", weight, x) + t[:, None, None] * 0.1  # noqa: E731
    clip = torch.randn(1, 4, T)
    keep = torch.ones(1, 1, T)
    keep[..., GAP[0]:GAP[1]] = 0.0
    sigmas = torch.tensor([0.85, 0.7, 0.5, 0.3, 0.15, 0.0])
    x = clip * (1 - sigmas[0]) + torch.randn(1, 4, T) * sigmas[0]
    return model_fn, clip, keep, sigmas, x


def test_no_iterations_is_pingpong(monkeypatch):
    monkeypatch.setattr(ditto, "decode_latents", toy_decode)
    model_fn, clip, keep, sigmas, x = setup()
    want = pingpong(model_fn, x, sigmas, seed=3, paste_back=(clip, keep))
    got = ditto.make_ditto_sampler([], 0, 0.01, [])(model_fn, x, sigmas, seed=3, paste_back=(clip, keep))
    assert torch.allclose(got, want, atol=1e-5)


def test_adam_lowers_the_loss(monkeypatch):
    monkeypatch.setattr(ditto, "decode_latents", toy_decode)
    model_fn, clip, keep, sigmas, x = setup()
    n_gap = (GAP[1] - GAP[0]) * SAMPLES_PER_LATENT
    target = torch.full((2, n_gap), 0.5)

    def loss_fn(gap_audio):
        assert gap_audio.shape == (2, n_gap)
        loss = ((gap_audio - target) ** 2).mean()
        return loss, {"mse": loss.detach()}

    log = []
    ditto.make_ditto_sampler([(lambda step: loss_fn, None)], 30, 0.05, log)(
        model_fn, x, sigmas, seed=3, paste_back=(clip, keep))
    assert len(log) == 30 and all(row["grad_finite"] for row in log)
    assert log[-1]["loss"] < 0.5 * log[0]["loss"]
    assert CONTEXT_FRAMES <= GAP[0] and GAP[1] + CONTEXT_FRAMES <= T
