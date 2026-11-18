# Tests for B1 (scripts/run_b1.py) on the two test tracks in the DJtransGAN repo. Needs the venv and checkout from
# scripts/setup_b1.sh, skipped without them. Takes ~1.5 min, madmom runs twice per song. Run from the repo root:
#   .venv-b1/bin/python -m pytest tests/test_b1.py

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("madmom")

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_DIR), str(REPO_DIR / "scripts")]
from run_b1 import DJTRANSGAN_DIR, MAX_PEAK, load_generator, mix_b1  # noqa: E402
from thirddeck.data.clips import CONTEXT_SEC, GAP_BEATS, SAMPLE_RATE, seconds_to_samples  # noqa: E402
from djtransgan.process import preprocess as their_preprocess  # noqa: E402
from djtransgan.utils import load_audio, normalize  # noqa: E402

PREV_TRACK = DJTRANSGAN_DIR / "test" / "Breikthru ft Danny Devinci-Touch.mp3"
NEXT_TRACK = DJTRANSGAN_DIR / "test" / "Jameson-Hangin.mp3"
PREV_CUE, NEXT_CUE = 96, 30   # their script/inference.py's defaults

pytestmark = pytest.mark.skipif(not (DJTRANSGAN_DIR / "pretrained" / "djtransgan_minmax.pt").exists(),
                                reason="needs scripts/setup_b1.sh")


@pytest.fixture(scope="module")
def runs():
    """B1 and the authors' own preprocess + generator on the same audio, read their way (torchaudio, mono)."""
    prev_audio = load_audio(str(PREV_TRACK))
    next_audio = load_audio(str(NEXT_TRACK))
    generator = load_generator()

    (_, timestamps), (inputs, cue_region) = their_preprocess(prev_audio, next_audio, PREV_CUE, NEXT_CUE)
    theirs, _ = generator.infer(*inputs, cue_region=cue_region)

    # mix_b1 puts their prev_cue 32 of A's beats after our cue-out, so pick a cue-out and tempo that land on 96
    bpm_a = 120.0
    ours, info = mix_b1(generator, np.repeat(prev_audio.numpy(), 2, axis=0), np.repeat(next_audio.numpy(), 2, axis=0),
                        PREV_CUE - GAP_BEATS * 60 / bpm_a, NEXT_CUE, bpm_a)
    theirs = theirs.reshape(-1).numpy()
    return {"prev_audio": prev_audio, "window_start": int(timestamps[0][0]), "theirs": theirs,
            "region": np.round(cue_region.reshape(-1).numpy().astype(np.float64) * len(theirs)).astype(int),
            "ours": ours, "info": info}


def test_same_as_authors(runs):
    # our output is their 60 s window cut to CONTEXT_SEC around the transition, turned down to MAX_PEAK
    ours, info, theirs, region = runs["ours"], runs["info"], runs["theirs"], runs["region"]
    context = seconds_to_samples(CONTEXT_SEC)
    assert info["gap_start"] == context
    assert abs((info["gap_end"] - info["gap_start"]) - (region[1] - region[0])) <= 1

    expected = theirs[region[0] - context:region[0] - context + ours.shape[1]]
    expected = expected * min(1.0, MAX_PEAK / np.abs(expected).max())   # not gain_db, that's rounded
    np.testing.assert_array_equal(ours[0], ours[1])
    np.testing.assert_allclose(ours[0], expected, atol=1e-6)
    assert np.abs(ours).max() <= MAX_PEAK + 1e-6


def test_a_plays_as_is_before_the_transition(runs):
    # before the transition A's fader is up and all its bands are in, so we get A back at -12 LUFS. The last STFT
    # frames before the transition already see the fade, so leave those out
    ours, info = runs["ours"], runs["info"]
    context = seconds_to_samples(CONTEXT_SEC)
    a_start = runs["window_start"] + runs["region"][0]   # transition start on A's timeline
    assert a_start / SAMPLE_RATE == pytest.approx(info["a_fade_start_sec"], abs=0.01)

    a = normalize(runs["prev_audio"]).reshape(-1).numpy() * 10 ** (info["gain_db"] / 20)
    keep = context - 2048
    got, want = ours[0, :keep], a[a_start - context:a_start - context + keep]
    assert np.corrcoef(got, want)[0, 1] > 0.999
    assert np.max(np.abs(got - want)) < 0.01
