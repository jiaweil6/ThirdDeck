import sys
from pathlib import Path

import numpy as np
import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.eval.metrics import (  # noqa: E402
    beat_f_measure,
    dropout,
    key_accuracy,
    key_identity,
    realism_membership,
    target_beat_times,
)
from thirddeck.audio import save_wav  # noqa: E402
from thirddeck.data.clips import SAMPLE_RATE  # noqa: E402
from thirddeck.eval import pipeline  # noqa: E402


def test_dropout_requires_half_second_contiguous_silence():
    sample_rate = 1000
    almost_silent = np.ones((2, 1000), dtype=np.float32) * 0.1
    almost_silent[:, 100:590] = 0.0
    assert not dropout(almost_silent, sample_rate)
    almost_silent[:, 590:600] = 0.0
    assert dropout(almost_silent, sample_rate)


def test_beat_f_measure_is_one_to_one_and_uses_tolerance():
    assert beat_f_measure([0.01, 0.02, 1.0], [0.0, 1.06]) == pytest.approx(0.8)
    assert beat_f_measure([], [0.0]) == 0.0
    assert beat_f_measure([], []) == 1.0


def test_target_beats_follow_tempo_ramp_and_constant_bpm():
    ramp = target_beat_times(16.0, 110.0, 130.0)
    constant = target_beat_times(16.0, 120.0, 90.0, constant_bpm=True)
    assert ramp[0] == 0.0
    assert ramp[16] == pytest.approx(8.33275663, abs=1e-6)
    assert ramp[-1] < 16.0
    np.testing.assert_allclose(constant[:3], [0.0, 0.5, 1.0])


def test_key_accuracy_handles_enharmonic_tonics():
    assert key_identity("C# major") == key_identity("Db", "major")
    assert key_accuracy([("C", "major"), ("D", "minor")],
                        [("B#", "major"), ("D", "major")]) == (1, 2)


def test_realism_precision_uses_reference_knn_radii():
    reference = np.arange(10, dtype=np.float64).reshape(-1, 1)
    generated = np.array([[4.0], [100.0]])
    np.testing.assert_array_equal(realism_membership(generated, reference, k=2), [True, False])


def test_realism_precision_requires_more_than_k_reference_samples():
    with pytest.raises(ValueError, match="more than k"):
        realism_membership([[0.0]], [[0.0], [1.0]], k=2)


def test_evaluate_slices_gap_and_writes_method_summary(tmp_path, monkeypatch):
    experiment = tmp_path / "experiment"
    method_dir = experiment / "B2"
    method_dir.mkdir(parents=True)
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    for index in range(4):
        save_wav(reference_dir / f"ref_{index}.wav", np.ones((2, SAMPLE_RATE), dtype=np.float32) * 0.1)

    gap_start, gap_end = 12 * SAMPLE_RATE, 28 * SAMPLE_RATE
    t = np.arange(40 * SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    audio = np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2)
    save_wav(method_dir / "run.wav", audio)
    (method_dir / "runs.csv").write_text(
        "clip_id,seed,gap_start,gap_end,wav\nclip,0,529200,1234800,B2/run.wav\n",
        encoding="utf-8",
    )
    (method_dir / "clips.csv").write_text(
        "clip_id,bpm_a,bpm_b,key_a,key_b\nclip,120,120,C major,C major\n",
        encoding="utf-8",
    )
    (method_dir / "settings.json").write_text('{"gap_beats": 32}', encoding="utf-8")

    class FakeKeyExtractor:
        def __call__(self, _audio):
            return "C", "major", 1.0

    class FakeEssentia:
        KeyExtractor = FakeKeyExtractor

    class FakeEmbeddings:
        def __init__(self):
            pass

        def __call__(self, _audio):
            return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(pipeline, "_load_madmom", lambda: object())
    monkeypatch.setattr(pipeline, "_madmom_beats", lambda _audio, _processors: np.arange(32) * 0.5)
    monkeypatch.setattr(pipeline, "_load_essentia", lambda: FakeEssentia)
    monkeypatch.setattr(pipeline, "_PaSSTEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(pipeline, "_fad_inf", lambda *_args: 0.25)

    scores, summary = pipeline.evaluate(experiment, reference_dir)
    assert scores[0]["beat_f1"] == 1.0
    assert scores[0]["key_accuracy"] == 1.0
    assert scores[0]["dropout"] == 0
    assert summary[0]["fad_inf"] == 0.25
    assert (experiment / "evaluation_scores.csv").exists()
    assert (experiment / "evaluation_summary.csv").exists()


def test_read_method_accepts_b1_gaps_but_checks_ours(tmp_path):
    # B1 snaps its cues to downbeats, so at its own 115.4 BPM a 16 s gap is 30.8 beats, not 32
    method_dir = tmp_path / "B1"
    method_dir.mkdir()
    (method_dir / "clips.csv").write_text("clip_id,bpm_a,bpm_b\nclip,120,128\n", encoding="utf-8")
    (method_dir / "runs.csv").write_text(
        f"clip_id,seed,gap_start,gap_end,bpm_a_madmom,wav\nclip,0,0,{16 * SAMPLE_RATE},115.4,B1/run.wav\n",
        encoding="utf-8",
    )
    [item] = pipeline._read_method(method_dir, tmp_path)
    assert item["constant_bpm"] and item["bpm_a"] == item["bpm_b"] == 115.4

    # the same gap without a B1 tempo is 33 beats on the 120 -> 128 ramp, so our own clips still get rejected
    (method_dir / "runs.csv").write_text(
        f"clip_id,seed,gap_start,gap_end,wav\nclip,0,0,{16 * SAMPLE_RATE},B1/run.wav\n", encoding="utf-8")
    with pytest.raises(ValueError, match="target beats"):
        pipeline._read_method(method_dir, tmp_path)
