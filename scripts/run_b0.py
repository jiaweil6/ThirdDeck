# B0: tempo-matched crossfade with a bass swap, see thirddeck/baselines/b0.py. It only changes the transition:
# both songs keep their own tempo outside it, and inside it they follow one tempo ramp from A's BPM to B's, like
# the gap of every other method. No ML and no randomness, so one seed is enough (every seed gives the same output).
#
# Run from the repo root. Doesn't need SA3 or a Mac, just numpy, ffmpeg and the rubberband command line tool
# (brew install rubberband):
#   .venv/bin/python scripts/run_b0.py configs/pilot_clips.csv --out outputs/pilot
# Output layout is in thirddeck/batch.py. B0 fills the same gap of the same clip as B2, A0 and Stage 1, so its
# outputs line up with theirs sample for sample. runs.csv also has
#   beat_lag_ms        how late B's beats were against A's in the transition, before lining them up
#   beat_correlation   how clearly the beats matched. Under 0.1 means no clear beat, so B's beats weren't
#                      shifted; worth listening to those
#   beat_shift         how many beats B's beats got shifted to line up with A's
#   bass_swap_sec      where in the clip the bass swaps from A to B

import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import load_audio  # noqa: E402
from thirddeck.baselines.b0 import (  # noqa: E402
    ALIGN_PART, ALIGN_SEARCH_BEATS, BASS_SWAP_FADE_SEC, CROSSOVER_HIGH_HZ, CROSSOVER_LOW_HZ, MIN_BEAT_CORRELATION,
    TAPER_BEATS, mix_b0)
from thirddeck.batch import batch_args, run_method  # noqa: E402

METHOD = "B0"
INFO_COLUMNS = ["beat_lag_ms", "beat_correlation", "beat_shift", "bass_swap_sec"]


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
