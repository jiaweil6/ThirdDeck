# B0: a tempo-matched crossfade with a bass swap, roughly what streaming apps do. It tests whether making new
# audio beats mixing the existing audio (proposal, baselines). No ML and no randomness, so one seed is enough
# (every seed gives the same output). Everything B0 does is in this file.
#
# B0 only changes the transition G. It fills the gap of the same clip every other method gets (build_clip), so
# A plays at its own tempo up to the gap and B at its own tempo after it, untouched. Inside G:
# 1. Both songs follow one tempo ramp, from A's BPM at the start of G to B's at the end, the same ramp build_clip
#    sizes the gap for. Rubber Band warps A's tail and B's lead-in onto it with one key frame per beat, so their
#    beats land at the same times all the way through, and each song meets its own context at its own tempo.
# 2. Line up the beats. Where B's beats fall depends on its cue point, and if that isn't exactly on a beat (the
#    pilot's were picked by ear) B's beats lag or lead A's. We measure that over the part of G where A is still
#    loud and shift B's beats to match, fading the shift out over the last TAPER_BEATS so B still arrives exactly
#    at its cue-in. Only when the match is clear (correlation >= MIN_BEAT_CORRELATION).
# 3. Split both into lows and highs around 100 to 200 Hz. The highs crossfade over all of G (equal power, like
#    build_clip). The lows swap at the middle beat: A's bass up to there, then B's. Two basslines at once sound
#    muddy, which is why DJs swap the bass instead of fading it.
#
# Run from the repo root. Doesn't need SA3 or a Mac, just numpy, ffmpeg and the rubberband command line tool,
# version 3 or later for the R3 engine (brew install rubberband):
#   .venv/bin/python scripts/run_b0.py configs/pilot_clips.csv --out outputs/pilot
# Output layout is in thirddeck/batch.py. B0 fills the same gap of the same clip as B2, A0 and Stage 1, so its
# outputs line up with theirs sample for sample. runs.csv also has
#   beat_lag_ms        how late B's beats were against A's in the transition, before lining them up
#   beat_correlation   how clearly the beats matched. Under 0.1 means no clear beat, so B's beats weren't
#                      shifted; worth listening to those
#   beat_shift         how many beats B's beats got shifted to line up with A's
#   bass_swap_sec      where in the clip the bass swaps from A to B

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import load_audio, save_wav  # noqa: E402
from thirddeck.batch import batch_args, run_method  # noqa: E402
from thirddeck.data.clips import CONTEXT_SEC, GAP_BEATS, SAMPLE_RATE, build_clip, seconds_to_samples  # noqa: E402

METHOD = "B0"
INFO_COLUMNS = ["beat_lag_ms", "beat_correlation", "beat_shift", "bass_swap_sec"]

CROSSOVER_LOW_HZ = 100.0    # lows: everything below this. Between the two, a smooth (raised cosine) edge,
CROSSOVER_HIGH_HZ = 200.0   # so the split doesn't ring. A DJ mixer's low EQ band sits around here
BASS_SWAP_FADE_SEC = 0.05   # quick fade for the swap, just long enough not to click
ALIGN_PART = 0.75           # measure the beat match over the first 3/4 of G, where A is still loud
ALIGN_SEARCH_BEATS = 0.5    # look for B's beats at most this many beats early or late
MIN_BEAT_CORRELATION = 0.1  # below this the onsets don't match at any shift, so B's beats stay where they are.
                            # On the pilot the best shift got 0.29, the runner-up half a beat away 0.22, and
                            # the median shift 0.03
TAPER_BEATS = 8             # the beat shift fades out over the last 8 beats (2 bars) of G
ROLL_SEC = 1.0              # audio warped on each side of G. Rubber Band's edges land there, and the band
                            # split's FFT wraps around there, both outside G
ONSET_HOP = 256             # onset envelope resolution for the beat alignment, ~5.8 ms
ONSET_FFT = 1024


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


def warp(audio, source_frames, target_frames, out_len):
    """Time-warp (2, n) audio so the sample at source_frames[i] lands at target_frames[i], keeping the pitch.

    Rubber Band's offline mode with a key-frame map (R3 engine), through temporary wav files. The stretch is
    smooth between key frames, and the audio before the first and after the last key frame is stretched to fill
    out_len samples. Key frames must not sit on the first or last sample: Rubber Band warns about a NaN ratio
    and shifts the whole output by ~50 ms. On a kick track the kicks land within 2 ms of their targets.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        save_wav(tmp / "in.wav", audio)
        with open(tmp / "map.txt", "w") as f:
            for source, target in zip(source_frames, target_frames):
                f.write(f"{int(round(source))} {int(round(target))}\n")
        subprocess.run(["rubberband", "-3", "-q", "--timemap", str(tmp / "map.txt"), "-D", str(out_len / SAMPLE_RATE),
                        str(tmp / "in.wav"), str(tmp / "out.wav")], capture_output=True, check=True)
        out = load_audio(tmp / "out.wav")
    if out.shape[1] < out_len:
        out = np.pad(out, ((0, 0), (0, out_len - out.shape[1])))
    return out[:, :out_len]


def split_bands(audio):
    """Split (2, n) audio into (lows, highs) with lows + highs == audio exactly.

    Done in the frequency domain: gain 1 below CROSSOVER_LOW_HZ, 0 above CROSSOVER_HIGH_HZ, a raised cosine in
    between. It's zero phase, so the two bands line up in time. The FFT wraps around, so pad the ends.
    """
    spectrum = np.fft.rfft(audio, axis=1)
    freqs = np.fft.rfftfreq(audio.shape[1], 1 / SAMPLE_RATE)
    edge = np.clip((freqs - CROSSOVER_LOW_HZ) / (CROSSOVER_HIGH_HZ - CROSSOVER_LOW_HZ), 0.0, 1.0)
    low_gain = 0.5 * (1 + np.cos(np.pi * edge))
    lows = np.fft.irfft(spectrum * low_gain, n=audio.shape[1], axis=1).astype(np.float32)
    return lows, (audio - lows).astype(np.float32)


def onset_envelope(audio):
    """How much new energy starts in each ONSET_HOP frame (spectral flux over all frequencies). (2, n) -> (frames,)

    All frequencies, not just the low end: on the pilot songs the kicks alone barely show a beat, and with
    kicks and hi-hats both in the envelope, half a beat off misaligns both, so it still scores lower.
    """
    mono = audio.mean(axis=0)
    frames = np.lib.stride_tricks.sliding_window_view(mono, ONSET_FFT)[::ONSET_HOP] * np.hanning(ONSET_FFT)
    magnitude = np.log1p(100 * np.abs(np.fft.rfft(frames, axis=1)))
    return np.maximum(np.diff(magnitude, axis=0), 0).sum(axis=1)


def beat_lag(a_part, b_region, max_shift):
    """How late B's onsets are compared to A's, in samples (within +-max_shift). Negative = B is early.

    a_part: A over some stretch. b_region: B over the same stretch with max_shift extra samples on both sides.
    max_shift has to be a multiple of ONSET_HOP.
    Returns (lag, correlation): the correlation of the two onset envelopes at that lag, -1 to 1.
    """
    env_a = onset_envelope(a_part)
    env_a = env_a - env_a.mean()
    env_b = onset_envelope(b_region)
    max_lag = max_shift // ONSET_HOP
    n_lags = min(2 * max_lag + 1, len(env_b) - len(env_a) + 1)
    correlations = []
    for lag in range(n_lags):
        window = env_b[lag:lag + len(env_a)]
        window = window - window.mean()   # without this the steady part of the envelope swamps the beats
        correlations.append(np.dot(env_a, window) / (np.linalg.norm(env_a) * np.linalg.norm(window) + 1e-9))
    best = int(np.argmax(correlations))
    return (best - max_lag) * ONSET_HOP, float(correlations[best])


def mix_b0(song_a, song_b, a_cue_out_sec, b_cue_in_sec, bpm_a, bpm_b, gap_beats=GAP_BEATS,
           context_sec=CONTEXT_SEC, align_beats=True):
    """B0's version of the standard transition clip: build_clip's clip with its gap replaced by B0's transition.

    song_a, song_b: (2, n) float32 at 44.1 kHz. Cue points and tempos as in build_clip (thirddeck/data/clips.py),
    which also rounds them to SA3's latent frames, so the gap is exactly the other methods' gap.
    Returns (audio, info): the (2, n) clip, identical to build_clip's outside the gap, and a dict with
    beat_lag_ms (how late B's beats were against A's before the shift), beat_correlation (how clear that match
    was, nan without alignment), beat_shift (how many beats B's beats got shifted, 0 if the match wasn't clear)
    and bass_swap_sec (where in the clip the bass swaps).
    """
    clip = build_clip(song_a, song_b, a_cue_out_sec, b_cue_in_sec, bpm_a, bpm_b, gap_beats, context_sec)
    a_cue_out = seconds_to_samples(a_cue_out_sec)   # same rounding as build_clip
    b_cue_in = seconds_to_samples(b_cue_in_sec)
    gap_len = clip.gap_end - clip.gap_start
    gap_sec = gap_len / SAMPLE_RATE
    roll = int(ROLL_SEC * SAMPLE_RATE)
    out_len = roll + gap_len + roll

    # Key frames: one per beat of the ramp, plus the end of G (the ramp's beat count isn't a whole number
    # after the frame rounding). Targets are output samples, with the output starting ROLL_SEC before G.
    total_beats = beats_elapsed(gap_sec, bpm_a, bpm_b, gap_sec)
    beats = np.append(np.arange(0, np.floor(total_beats - 1e-6) + 1), total_beats)
    targets = roll + time_at_beat(beats, bpm_a, bpm_b, gap_sec) * SAMPLE_RATE

    # A's tail: beat k of A after its cue-out goes to beat k of the ramp. Before G A plays as is, after G at the
    # ramp's end tempo (it's faded out by then).
    a_start = a_cue_out - roll
    a_end = a_cue_out + int(round((60 * total_beats / bpm_a + ROLL_SEC * bpm_b / bpm_a) * SAMPLE_RATE))
    if a_end > song_a.shape[1]:
        raise ValueError("A ends before the transition does")
    a_sources = roll + 60 * beats / bpm_a * SAMPLE_RATE
    a_warped = warp(song_a[:, a_start:a_end], a_sources, targets, out_len)

    # B's lead-in: B's beats counted back from its cue-in go to the ramp's beats counted back from the end of G.
    # shift_beats moves B's beats later (positive) to line them up with A's, fading out before the end of G.
    def warp_b(shift_beats):
        taper = np.clip((total_beats - beats) / TAPER_BEATS, 0.0, 1.0)
        b_times = (beats - total_beats + shift_beats * taper) * 60 / bpm_b      # seconds from B's cue-in
        b_start_sec = b_times[0] - ROLL_SEC * bpm_a / bpm_b                       # before G B plays at A's tempo
        b_start = b_cue_in + int(round(b_start_sec * SAMPLE_RATE))
        b_end = b_cue_in + roll
        silence_before = max(0, -b_start)   # the roll can reach back past B's start, then it's silence
        b_piece = np.pad(song_b[:, max(0, b_start):b_end], ((0, 0), (silence_before, 0)))
        b_sources = (b_times - b_start_sec) * SAMPLE_RATE
        return warp(b_piece, b_sources, targets, out_len)

    lead_in_sec = 60 * total_beats / bpm_b
    if b_cue_in / SAMPLE_RATE < lead_in_sec:
        raise ValueError(f"B's cue-in at {b_cue_in_sec} s is too early, the transition needs {lead_in_sec:.1f} s "
                         f"of B before it")

    b_warped = warp_b(0.0)
    lag, correlation, shift_beats = 0, float("nan"), 0.0
    if align_beats:
        align_len = int(ALIGN_PART * gap_len)
        beat_len = align_len / beats_elapsed(align_len / SAMPLE_RATE, bpm_a, bpm_b, gap_sec)   # samples per beat
        max_shift = int(round(ALIGN_SEARCH_BEATS * beat_len / ONSET_HOP)) * ONSET_HOP
        lag, correlation = beat_lag(a_warped[:, roll:roll + align_len],
                                    b_warped[:, roll - max_shift:roll + align_len + max_shift], max_shift)
        if correlation >= MIN_BEAT_CORRELATION:
            shift_beats = lag / beat_len
            b_warped = warp_b(shift_beats)

    # lows and highs, split with the rolls still on so the FFT's wrap-around stays outside G
    a_lows, a_highs = split_bands(a_warped)
    b_lows, b_highs = split_bands(b_warped)
    inside = slice(roll, roll + gap_len)

    t = np.linspace(0.0, 1.0, gap_len, dtype=np.float32)
    fade_out = np.cos(t * np.pi / 2)
    fade_in = np.sin(t * np.pi / 2)
    # bass swap at the middle beat, a downbeat when the cue-out is one (16 of 32 beats = 4 bars)
    swap_at = int(round(time_at_beat(gap_beats // 2, bpm_a, bpm_b, gap_sec) * SAMPLE_RATE))
    swap_fade_len = int(BASS_SWAP_FADE_SEC * SAMPLE_RATE)
    b_bass = np.clip((np.arange(gap_len) - (swap_at - swap_fade_len / 2)) / swap_fade_len, 0.0, 1.0).astype(np.float32)

    transition = (a_highs[:, inside] * fade_out + b_highs[:, inside] * fade_in
                  + a_lows[:, inside] * (1 - b_bass) + b_lows[:, inside] * b_bass)
    audio = clip.audio.copy()
    audio[:, clip.gap_start:clip.gap_end] = transition

    info = {"beat_lag_ms": round(lag / SAMPLE_RATE * 1000, 1),
            "beat_correlation": round(correlation, 3),
            "beat_shift": round(shift_beats, 3),
            "bass_swap_sec": round((clip.gap_start + swap_at) / SAMPLE_RATE, 2)}
    return audio, info


def generate_b0(clip, clip_path, row, seed):
    # B0 warps the songs themselves, so it needs them in full, not just the clip
    song_a = load_audio(REPO_DIR / row["song_a"])
    song_b = load_audio(REPO_DIR / row["song_b"])
    return mix_b0(song_a, song_b, row["a_cue_out_sec"], row["b_cue_in_sec"], row["bpm_a"], row["bpm_b"])


def main():
    args = batch_args("Run B0 (tempo-matched crossfade with a bass swap) on a list of clips.").parse_args()
    settings = {"tempo": "inside the gap both songs follow one ramp from A's BPM to B's (Rubber Band, R3)",
                "crossover_hz": [CROSSOVER_LOW_HZ, CROSSOVER_HIGH_HZ], "bass_swap_fade_sec": BASS_SWAP_FADE_SEC,
                "align_part": ALIGN_PART, "align_search_beats": ALIGN_SEARCH_BEATS,
                "min_beat_correlation": MIN_BEAT_CORRELATION, "taper_beats": TAPER_BEATS}
    run_method(METHOD, generate_b0, args, settings, extra_columns=INFO_COLUMNS)


if __name__ == "__main__":
    main()
