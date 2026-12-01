# Our wrapper around SA3 Medium's PyTorch model, for CUDA. Same interface as thirddeck/sa3.py (MLX).
#
# It follows the MLX run_generation we used on the Mac step by step, not SA3's own StableAudioModel.generate,
# which pads the clip by 6 s and skips the final paste-back. Same here as in MLX: latents exactly as long as
# the clip, the log-SNR schedule, the a2a start, the inpainting mask, the ping-pong sampler and the paste-back.
# Two differences: the random numbers (torch's, not MLX's) and the final decode, which is one pass here
# instead of MLX's 128-frame chunks. So outputs match the MLX runs in method, not sample for sample.
#
# SA3 lives in external/stable-audio-3, installed by scripts/setup_sa3_cuda.sh. Needs an NVIDIA GPU and
# access to the gated stabilityai/stable-audio-3-medium weights on Hugging Face.

import math
import time

import numpy as np
import torch

from thirddeck.audio import load_audio
from thirddeck.data.clips import SAMPLE_RATE, SAMPLES_PER_LATENT
from thirddeck.sa3_common import (  # noqa: F401  (re-exported for the scripts)
    CFG, DECODER, STEPS, TIMING_COLUMNS, sa3_commit, timing_columns)

try:
    from stable_audio_3 import StableAudioModel
    from stable_audio_3.model_configs import all_models
except ImportError as e:
    raise ImportError("SA3 isn't installed, run scripts/setup_sa3_cuda.sh") from e

DEVICE = "cuda"
DTYPE = torch.float16     # the DiT's dtype, same as MLX. The decoder runs in float32, also same as MLX
ANCHOR_LOGSNR, LOGSNR_END = -6.2, 2.0   # SA3's sampling schedule, see logsnr_schedule

_model = None
LORA = None   # Stage 2 LoRA checkpoint to load with the model, set by sa3_common.use_lora


def prepare_decoder(pretransform):
    """Codec in float32, deterministic, with gradients through all of it."""
    pretransform.to(torch.float32)
    # SAME-L adds random noise on every encode and decode, to its tokens (mask_noise) and to the latents
    # (the bottleneck's noise_regularize). The MLX port does neither, so turn both off: same codec as our
    # Mac runs, repeatable outputs and a clean guidance gradient
    for module in pretransform.modules():
        if hasattr(module, "mask_noise"):
            module.mask_noise = 0.0
        if hasattr(module, "noise_regularize"):
            module.noise_regularize = False
    # the patch -> audio step inside SAME-L runs under no_grad unless this is set, which would zero
    # Stage 1's gradient
    inner = getattr(pretransform.model, "pretransform", None)
    if inner is not None:
        inner.enable_grad = True


def read_through(path, chunk_bytes=64 << 20):
    """Read a file once, front to back, so it's in the page cache. SA3 memory-maps its weights and pages them in
    a few KB at a time, which takes over 20 minutes on Delta's network storage (/work/hdd). One sequential
    read first makes that fast."""
    with open(path, "rb") as f:
        while f.read(chunk_bytes):
            pass


def load_model():
    """SA3 Medium on the GPU, loaded once. Returns (model, seconds it took, 0 if it was already loaded)."""
    global _model
    if _model is not None:
        return _model, 0.0
    start = time.perf_counter()
    _, weights_path = all_models["medium"].resolve()
    read_through(weights_path)
    print(f"read the weights in {time.perf_counter() - start:.0f} s", flush=True)
    sa3 = StableAudioModel.from_pretrained("medium", device=DEVICE, model_half=True)
    if LORA:
        sa3.load_lora([LORA])   # trained on medium-base; SA3's docs say it applies to the post-trained medium
    model = sa3.model
    prepare_decoder(model.pretransform)
    _model = model
    return model, time.perf_counter() - start


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def logsnr_schedule(steps, sigma_max):
    """build_pingpong_schedule from SA3's MLX pipeline: linear t warped to even log-SNR steps, first value sigma_max."""
    t = torch.linspace(sigma_max, 0.0, steps + 1, dtype=torch.float32)
    logsnr = LOGSNR_END - t * (LOGSNR_END - ANCHOR_LOGSNR)
    shifted = torch.sigmoid(-logsnr)
    shifted = torch.where(t <= 0, torch.zeros_like(shifted), shifted)
    shifted = torch.where(t >= 1, torch.ones_like(shifted), shifted)
    shifted[0] = sigma_max
    return shifted.to(DEVICE)


def encode_audio(audio, n_frames):
    """(2, n) float32 numpy -> (1, 256, n_frames) float32 latents, zero-padded to n_frames first like MLX."""
    model, _ = load_model()
    target = n_frames * SAMPLES_PER_LATENT
    audio = audio[:, :target]
    if audio.shape[1] < target:
        audio = np.pad(audio, ((0, 0), (0, target - audio.shape[1])))
    x = torch.from_numpy(np.ascontiguousarray(audio))[None].to(DEVICE, torch.float32)
    pt = model.pretransform
    with torch.no_grad():
        return (pt.model.encode_audio(x, chunked=False) / pt.scale)[..., :n_frames].float()


def decode_latents(latents):
    """(1, 256, T) latents -> (2, T * 4096) float32 audio in one pass. Keeps the autograd graph."""
    model, _ = load_model()
    audio = model.pretransform.decode(latents.to(torch.float32), chunked=False)
    return audio[0, :, : latents.shape[-1] * SAMPLES_PER_LATENT]


def pingpong(model_fn, x, sigmas, seed=0, paste_back=None, after_denoise=None):
    """SA3's sample_flow_pingpong (MLX pipeline), with the paste-back at the end.

    after_denoise(step, sigma, denoised) -> denoised, if given, edits each step's denoised estimate before it
    gets re-noised. Stage 1 uses it for the guidance nudge.
    """
    generator = torch.Generator(device=x.device).manual_seed(seed)
    num_steps = sigmas.shape[0] - 1
    for i in range(num_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        v = model_fn(x, sigma * torch.ones(x.shape[0], dtype=x.dtype, device=x.device))
        denoised = x - sigma.to(x.dtype) * v
        if after_denoise is not None:
            denoised = after_denoise(i, sigma, denoised)
        if i < num_steps - 1 and float(sigma_next) > 0.0:
            noise = torch.randn(x.shape, generator=generator, device=x.device).to(x.dtype)
            x = (1.0 - sigma_next).to(x.dtype) * denoised + sigma_next.to(x.dtype) * noise
        else:
            x = denoised
    if paste_back is not None:
        context_latents, keep = paste_back
        keep = keep.to(x.dtype)
        x = context_latents.to(x.dtype) * keep + x * (1.0 - keep)
    return x


@torch.no_grad()
def generate(clip, clip_path, prompt, seed, sigma, sampler=None):
    """Regenerate the gap of `clip` with SA3 Medium. Same contract as thirddeck.sa3.generate.

    sigma = 1.0 starts the gap from pure noise (A0). With sigma < 1 the first step starts from
    latents * (1 - sigma) + noise * sigma, a noised version of the crossfade (B2).
    sampler: a stand-in for pingpong, same arguments. Stage 1 passes its guided sampler. None = pingpong.
    Returns SA3's (2, n) float32 output cut to the clip's length, and the timings dict (milliseconds).
    """
    timings = {}
    model, load_seconds = load_model()
    timings["dit_load_ms"] = load_seconds * 1000
    n_samples = clip.audio.shape[1]
    seconds = n_samples / SAMPLE_RATE - 1e-6   # as in thirddeck.sa3, so float error can't add a frame
    n_frames = max(1, math.ceil(seconds * SAMPLE_RATE / SAMPLES_PER_LATENT))

    conditioning = model.conditioner([{"prompt": prompt, "seconds_total": seconds}], DEVICE)

    # SA3 reads the clip from disk, so use the saved 16-bit wav, like MLX does
    clip_latents = encode_audio(load_audio(clip_path), n_frames).to(DTYPE)
    start_sec, end_sec = clip.gap_range_sec
    s0 = max(0, int(round(start_sec * SAMPLE_RATE / SAMPLES_PER_LATENT)))
    s1 = min(n_frames, int(round(end_sec * SAMPLE_RATE / SAMPLES_PER_LATENT)))
    keep = torch.ones((1, 1, n_frames), device=DEVICE)
    keep[:, :, s0:s1] = 0.0
    conditioning["inpaint_mask"] = [keep]
    conditioning["inpaint_masked_input"] = [clip_latents.float() * keep]
    cond_inputs = {name: value.to(DTYPE) if torch.is_tensor(value) else value
                   for name, value in model.get_conditioning_inputs(conditioning).items()}

    sigmas = logsnr_schedule(STEPS, sigma)
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    noise = torch.randn((1, model.io_channels, n_frames), generator=generator, device=DEVICE).to(DTYPE)
    if sigma < 1.0:
        noise = clip_latents * (1.0 - sigma) + noise * sigma

    def model_fn(x, t):
        return model.model(x, t, **cond_inputs, cfg_scale=CFG)

    sync()
    start = time.perf_counter()
    latents = (sampler or pingpong)(model_fn, noise, sigmas, seed=seed + 1, paste_back=(clip_latents, keep))
    sync()
    timings["sample_ms"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    audio = decode_latents(latents)
    sync()
    timings["decode_ms"] = (time.perf_counter() - start) * 1000
    return audio[:, :n_samples].cpu().numpy(), timings
