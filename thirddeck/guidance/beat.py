# Stage 1 beat loss (proposal eq. beat), in torch because Beat This! is a torch model.
#
#   L_beat = (1 - cos(p, b)) + (1 - cos(p', b'))
#
# p, p' are Beat This!'s frame-wise beat and downbeat probabilities on G, b, b' the target pulses: G's 32 beats
# on the tempo ramp from A's BPM to B's, a downbeat every BAR_BEATS beats. Beat 0 is A's cue-out downbeat, which
# can sit up to half a latent frame (46 ms) off the start of G, since build_clip rounds the cue to whole frames.
#
# On MLX, BeatLoss returns dL/d(audio) as numpy and nudge_gap hands it to mx.vjp to get through SA3's decoder
# (check 4 in scripts/check_mlx_grad.py checks that route). The torch sampler calls BeatLoss.torch_guide.
# Kept out of losses.py so the loudness and key runs don't need torch.

from functools import lru_cache

import numpy as np
import torch
import torchaudio
from beat_this.inference import load_model
from beat_this.preprocessing import LogMelSpect

from thirddeck.data.clips import GAP_BEATS, SAMPLE_RATE, seconds_to_samples, time_at_beat
from thirddeck.guidance.losses import BAR_BEATS

BEAT_SR = 22050          # Beat This!'s input rate
FPS = 50                 # its frame rate, hop 441 at 22050 Hz
MAX_FRAMES = 1500        # it was trained on 30 s excerpts
BORDER_FRAMES = 6        # zero frames its inference pads on each side
CONTEXT_SEC = 4.0        # real audio from A before G and from B after it, so Beat This! can find the phase.
                         # No gradient goes into it
PULSE_WIDTH_SEC = 0.02   # std of the Gaussian around each target beat, one frame. Placeholder until tuned


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def cue_offset_sec(a_cue_out_sec):
    """Where A's cue-out downbeat is relative to the start of G, in seconds. build_clip rounds the cue to whole
    latent frames, so this is between -46 and +46 ms."""
    return a_cue_out_sec - seconds_to_samples(a_cue_out_sec) / SAMPLE_RATE


@lru_cache(maxsize=None)
def beat_model(device="cpu"):
    """Beat This! final0 (the checkpoint make_labels.py uses) and its spectrogram, with frozen weights."""
    model = load_model("final0", device)
    for param in model.parameters():
        param.requires_grad_(False)
    return model, LogMelSpect(device=device)


def beat_logits(audio, device="cpu"):
    """Beat This!'s beat and downbeat logits for a (2, n) torch tensor at 44.1 kHz. -> two (frames,) tensors

    Same steps as its Audio2Frames, but differentiable: mono mix, resample to 22050 Hz with torchaudio's sinc
    resampler (Audio2Frames uses soxr, which has no gradient), log-mel spectrogram, then one pass of the model with
    BORDER_FRAMES of zeros on each side, as its split_piece pads them. With soxr instead, this gives exactly
    Audio2Frames' logits.
    """
    model, spect = beat_model(device)
    mono = torchaudio.functional.resample(audio.mean(dim=0), SAMPLE_RATE, BEAT_SR)
    out = model(torch.nn.functional.pad(spect(mono), (0, 0, BORDER_FRAMES, BORDER_FRAMES)).unsqueeze(0))
    return out["beat"][0, BORDER_FRAMES:-BORDER_FRAMES], out["downbeat"][0, BORDER_FRAMES:-BORDER_FRAMES]


def target_pulse(n_frames, first_beat_sec, gap_sec, bpm_a, bpm_b, width_sec=PULSE_WIDTH_SEC):
    """(beat, downbeat) pulses, each (n_frames,): a Gaussian bump at each of G's target beats.

    first_beat_sec is where beat 0 is in the excerpt Beat This! sees.
    """
    beats = np.arange(GAP_BEATS)
    times = first_beat_sec + time_at_beat(beats, bpm_a, bpm_b, gap_sec)
    frame_times = np.arange(n_frames) / FPS
    bumps = np.exp(-0.5 * ((frame_times[None, :] - times[:, None]) / width_sec) ** 2)
    return bumps.sum(axis=0).astype(np.float32), bumps[beats % BAR_BEATS == 0].sum(axis=0).astype(np.float32)


def cosine(x, y):
    return torch.sum(x * y) / (torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y) + 1e-8)


class BeatLoss:
    """Beat loss for one clip. Call it on the gap audio (numpy (2, n)) to get (loss, parts, dL/d(gap audio)).

    `external = True` tells the MLX nudge_gap the gradient comes from outside MLX.
    phase_sec: where beat 0 is relative to the start of G, cue_offset_sec(a_cue_out_sec).
    """
    external = True

    def __init__(self, clip, bpm_a, bpm_b, phase_sec=0.0, width_sec=PULSE_WIDTH_SEC, context_sec=CONTEXT_SEC,
                 device="cpu"):
        self.device = device
        gap_sec = (clip.gap_end - clip.gap_start) / SAMPLE_RATE
        # shrink the context if the excerpt would be longer than Beat This!'s 30 s
        context_sec = min(context_sec, (MAX_FRAMES / FPS - gap_sec) / 2 - 0.1)
        context = int(context_sec * SAMPLE_RATE)
        self.left = torch.tensor(clip.audio[:, clip.gap_start - context:clip.gap_start], device=device)
        self.right = torch.tensor(clip.audio[:, clip.gap_end:clip.gap_end + context], device=device)

        silence = torch.zeros(2 * context + clip.gap_end - clip.gap_start, device=device)
        n_frames = beat_model(device)[1](torchaudio.functional.resample(silence, SAMPLE_RATE, BEAT_SR)).shape[0]
        beat, downbeat = target_pulse(n_frames, context / SAMPLE_RATE + phase_sec, gap_sec, bpm_a, bpm_b,
                                      width_sec)
        # score only the frames inside G
        frame_times = np.arange(n_frames) / FPS
        self.in_gap = torch.tensor((frame_times >= context / SAMPLE_RATE)
                                   & (frame_times < context / SAMPLE_RATE + gap_sec), device=device)
        self.beat = torch.tensor(beat, device=device)[self.in_gap]
        self.downbeat = torch.tensor(downbeat, device=device)[self.in_gap]

    def loss(self, gap_audio):
        """L_beat and its two cosines for a (2, n) torch tensor of the gap."""
        audio = torch.cat([self.left, gap_audio, self.right], dim=1)
        beat_logit, downbeat_logit = beat_logits(audio, self.device)
        cos_beat = cosine(torch.sigmoid(beat_logit)[self.in_gap], self.beat)
        cos_downbeat = cosine(torch.sigmoid(downbeat_logit)[self.in_gap], self.downbeat)
        return (1 - cos_beat) + (1 - cos_downbeat), cos_beat, cos_downbeat

    def torch_guide(self, gap_audio):
        """For the torch sampler: (loss, parts) on a torch tensor, with the graph kept for its backward."""
        loss, cos_beat, cos_downbeat = self.loss(gap_audio.float())
        return loss, {"beat": loss.detach(), "beat_cos": cos_beat.detach(), "downbeat_cos": cos_downbeat.detach()}

    def __call__(self, gap_audio):
        gap = torch.tensor(np.asarray(gap_audio, dtype=np.float32), device=self.device, requires_grad=True)
        loss, parts = self.torch_guide(gap)
        loss.backward()
        parts = {name: round(value.item(), 4) for name, value in parts.items()}
        return parts["beat"], parts, gap.grad.cpu().numpy()
