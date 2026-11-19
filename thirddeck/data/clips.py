# Builds the input clip for transition inpainting: CONTEXT_SEC of song A, a gap, CONTEXT_SEC of song B,
# plus the mask that says which latent frames the model should generate. Also reads the clip lists
# (csv) the batch scripts take.
#
# The gap is filled with an equal-power crossfade, and that's the clip we hand SA3. SA3 zeroes the gap
# latents in its conditioning, so what's in the gap only matters when sampling starts from the clip
# (a2a, sigma < 1, i.e. B2 and Stage 1). It isn't B0: the proposal's B0 is a tempo-matched crossfade
# with a bass swap.
#
# All times get rounded to whole latent frames (4096 samples, ~93 ms) so the gap edges in the audio
# and in the mask land on the same frame boundaries SA3 uses.
#
# Audio arrays are (channels, samples) float32 at 44.1 kHz, what thirddeck/audio.py's load_audio returns.
#
# Example, the pilot pair (tempos are librosa estimates, A ~106.7 BPM and B ~90.5 BPM):
#   clip = build_clip(song_a, song_b, a_cue_out_sec=153, b_cue_in_sec=22, bpm_a=106.7, bpm_b=90.5)
#   clip.audio.shape             # (2, 1916928), 43.47 s
#   clip.gap_range_sec           # (11.98, 31.49), pass as inpaint_range_sec to SA3's run_generation
#   int((clip.mask == 0).sum())  # 210 frames to generate

import csv
from dataclasses import dataclass

import numpy as np

# Same values as SA3's optimized/mlx/scripts/sa3_mlx.py. Copied here so this file doesn't need SA3 installed.
SAMPLE_RATE = 44100
SAMPLES_PER_LATENT = 4096

CONTEXT_SEC = 12.0   # how much of each song goes on either side of the gap
GAP_BEATS = 32       # DJ transitions are often 32 beats (Kim et al. 2020)
DEFAULT_PROMPT = "TrackType: Music, VocalType: Instrumental"   # for clip list rows with no prompt. SA3's
                                                               # prompting guide says these tags help quality


def seconds_to_samples(seconds):
    """Round a time in seconds to whole latent frames. Returns a length in samples."""
    n_frames = int(round(seconds * SAMPLE_RATE / SAMPLES_PER_LATENT))
    return n_frames * SAMPLES_PER_LATENT


def gap_seconds(bpm_a, bpm_b, n_beats=GAP_BEATS):
    """How long n_beats take when the tempo ramps from bpm_a to bpm_b.

    If the tempo changes linearly in time, the beats played over a gap of T seconds are
    T * (bpm_a + bpm_b) / 2 / 60, so the gap lasts as long as n_beats at the average tempo.
    For a same-tempo pair this is just n_beats * 60 / bpm.
    """
    average_bpm = (bpm_a + bpm_b) / 2
    return n_beats * 60 / average_bpm


def beats_elapsed(t, bpm_a, bpm_b, gap_sec):
    """Beats played t seconds into G, when the tempo goes linearly from bpm_a to bpm_b over gap_sec."""
    return (bpm_a * t + (bpm_b - bpm_a) * t ** 2 / (2 * gap_sec)) / 60


def time_at_beat(beat, bpm_a, bpm_b, gap_sec):
    """Inverse of beats_elapsed: seconds into G at which `beat` beats have been played."""
    if abs(bpm_b - bpm_a) < 1e-9:
        return 60 * beat / bpm_a
    # solve (bpm_b - bpm_a) / (2 gap_sec) t^2 + bpm_a t - 60 beat = 0 for the positive root
    slope = (bpm_b - bpm_a) / gap_sec
    return (-bpm_a + np.sqrt(bpm_a ** 2 + 2 * slope * 60 * beat)) / slope


@dataclass
class TransitionClip:
    audio: np.ndarray   # (2, n) float32: A context, crossfaded gap, B context
    mask: np.ndarray    # (n / SAMPLES_PER_LATENT,) float32, one value per latent frame. 1 = keep, 0 = generate
    gap_start: int      # in samples, inside the clip
    gap_end: int

    @property
    def gap_range_sec(self):
        """(start, end) of the gap in seconds, the format SA3's run_generation takes as inpaint_range_sec."""
        return self.gap_start / SAMPLE_RATE, self.gap_end / SAMPLE_RATE


def build_clip(song_a, song_b, a_cue_out_sec, b_cue_in_sec, bpm_a, bpm_b, gap_beats=GAP_BEATS,
               context_sec=CONTEXT_SEC):
    """Cut a transition clip out of two songs.

    song_a, song_b: (2, n) float32 at 44.1 kHz
    a_cue_out_sec:  where the gap starts, in seconds on A's timeline
    b_cue_in_sec:   where the gap ends, in seconds on B's timeline
    bpm_a, bpm_b:   each song's tempo. Both songs keep their own tempo and the gap ramps from A's to B's,
                    so its length comes from gap_seconds(). For a same-tempo pair pass the same value twice.

    The cue points follow Kim et al. 2020: A starts fading out at its cue-out and B is fully in at its cue-in.
    Over the gap, A keeps playing past its cue-out while B plays the part just before its cue-in, so A needs
    a gap's worth of audio after the cue-out and B a gap's worth before the cue-in.
    """
    context_len = seconds_to_samples(context_sec)
    gap_len = seconds_to_samples(gap_seconds(bpm_a, bpm_b, gap_beats))
    a_cue_out = seconds_to_samples(a_cue_out_sec)
    b_cue_in = seconds_to_samples(b_cue_in_sec)

    if a_cue_out < context_len:
        raise ValueError(f"A's cue-out at {a_cue_out_sec} s leaves less than {context_sec} s of context before it")
    if a_cue_out + gap_len > song_a.shape[1]:
        raise ValueError(f"A ends before the {gap_len / SAMPLE_RATE:.2f} s crossfade does")
    if b_cue_in < gap_len:
        raise ValueError(f"B's cue-in at {b_cue_in_sec} s is earlier than the {gap_len / SAMPLE_RATE:.2f} s "
                         f"crossfade needs, move it later or use fewer beats")
    if b_cue_in + context_len > song_b.shape[1]:
        raise ValueError(f"B ends less than {context_sec} s after its cue-in")

    a_context = song_a[:, a_cue_out - context_len:a_cue_out]
    b_context = song_b[:, b_cue_in:b_cue_in + context_len]

    # cos/sin gains keep the summed power constant, so there's no level dip in the middle
    t = np.linspace(0.0, 1.0, gap_len, dtype=np.float32)
    fade_out = np.cos(t * np.pi / 2)
    fade_in = np.sin(t * np.pi / 2)
    a_tail = song_a[:, a_cue_out:a_cue_out + gap_len]
    b_lead_in = song_b[:, b_cue_in - gap_len:b_cue_in]
    crossfade = a_tail * fade_out + b_lead_in * fade_in

    audio = np.concatenate([a_context, crossfade, b_context], axis=1)
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)

    gap_start = context_len
    gap_end = context_len + gap_len

    # Same layout as the "keep" mask SA3 builds from inpaint_range_sec (sa3_gradio.py, run_generation).
    # Both gap edges are whole frames here, so the two masks agree exactly.
    mask = np.ones(audio.shape[1] // SAMPLES_PER_LATENT, dtype=np.float32)
    mask[gap_start // SAMPLES_PER_LATENT:gap_end // SAMPLES_PER_LATENT] = 0.0

    return TransitionClip(audio=audio, mask=mask, gap_start=gap_start, gap_end=gap_end)


def splice_gap(generated, clip, fade_ms=20):
    """Take the gap from `generated` and everything else from clip.audio.

    SA3 keeps the context latents fixed, but decoding them doesn't give back the exact
    input audio, so we put the original context back. A short linear crossfade at each
    seam avoids clicks. Same as splice_gap in scripts/sweep_dropouts.py.

    generated: (2, n) float32, SA3's output for this clip, cut to the clip's length
    """
    original = clip.audio
    gap_start, gap_end = clip.gap_start, clip.gap_end
    out = original.copy()
    out[:, gap_start:gap_end] = generated[:, gap_start:gap_end]

    fade_len = int(fade_ms / 1000 * SAMPLE_RATE)
    fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    fade_out = 1 - fade_in

    before = slice(gap_start - fade_len, gap_start)   # original -> generated
    after = slice(gap_end, gap_end + fade_len)        # generated -> original
    out[:, before] = original[:, before] * fade_out + generated[:, before] * fade_in
    out[:, after] = generated[:, after] * fade_out + original[:, after] * fade_in
    return out


def read_clip_list(path):
    """Read a clip list: a csv with one row per clip and these columns

        clip_id                       name of the clip's output folder, has to be unique
        song_a, song_b                paths relative to the repo root
        a_cue_out_sec, b_cue_in_sec   cue points in seconds, see build_clip
        bpm_a, bpm_b                  each song's tempo
        prompt                        text prompt for SA3, blank = DEFAULT_PROMPT

    Returns the rows as dicts, with the numbers parsed and blank prompts filled in.
    configs/pilot_clips.csv is an example.
    """
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ["a_cue_out_sec", "b_cue_in_sec", "bpm_a", "bpm_b"]:
            row[key] = float(row[key])
        row["prompt"] = row.get("prompt") or DEFAULT_PROMPT
    clip_ids = [row["clip_id"] for row in rows]
    if len(set(clip_ids)) != len(clip_ids):
        raise ValueError(f"clip_id has to be unique, {path} has duplicates")
    return rows
