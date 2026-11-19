# Tests for thirddeck/data/cues.py on made-up labels. Run from the repo root:
#   python -m pytest tests

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_DIR), str(REPO_DIR / "scripts")]
from thirddeck.data.clips import SAMPLE_RATE, build_clip, read_clip_list  # noqa: E402
from thirddeck.data.cues import B1_WINDOW_SEC, GAP_BEATS, clip_rows, cue_pair, room_needed  # noqa: E402

needs_rubberband = pytest.mark.skipif(shutil.which("rubberband") is None or shutil.which("ffmpeg") is None,
                                      reason="needs rubberband and ffmpeg")

# the example song from the team doc
DOC_SECTIONS = [("intro", 0, 31, -14), ("verse", 31, 62, -11), ("chorus", 62, 93, -7), ("break", 93, 124, -15),
                ("verse", 124, 155, -11), ("chorus", 155, 186, -8), ("outro", 186, 217, -13)]
# every cue is too close to the start or end, so they all have to move
EDGE_SECTIONS = [("intro", 0, 3, -14), ("chorus", 3, 8, -5), ("verse", 8, 210, -11), ("chorus", 210, 214, -7),
                 ("outro", 214, 217, -13)]


def fake_labels(sections=DOC_SECTIONS, bpm=124.0, duration=217.0, path="data/fake/song.wav"):
    """Labels with a downbeat every 4 beats."""
    downbeats = np.arange(0, duration, 4 * 60 / bpm).round(3).tolist()
    return {"path": path, "duration_sec": duration, "bpm": bpm, "downbeats": downbeats,
            "key": {"key": "A", "scale": "minor", "strength": 0.8},
            "sections": [{"label": label, "start": start, "end": end, "loudness_lufs": lufs}
                         for label, start, end, lufs in sections]}


def fake_song(seconds, seed):
    rng = np.random.default_rng(seed)
    return (0.3 * rng.standard_normal((2, int(seconds * SAMPLE_RATE)))).astype(np.float32)


def make_pairs(tmp_path):
    """Pairs at the same tempo, 10% apart and 30% apart, on both songs above. Returns the clip rows."""
    for track_id, bpm in {"t124": 124.0, "t112": 112.0, "t90": 90.0, "t128": 128.0}.items():
        for prefix, sections in [("", DOC_SECTIONS), ("edge_", EDGE_SECTIONS)]:
            labels = fake_labels(sections, bpm=bpm, path=f"data/fake/{prefix}{track_id}.wav")
            (tmp_path / f"{prefix}{track_id}.json").write_text(json.dumps(labels))
    pairs = [("same", "t124", "t124"), ("near", "t124", "t112"), ("far_down", "t128", "t90"), ("far_up", "t90", "t128"),
             ("edge_same", "edge_t124", "edge_t124"), ("edge_down", "edge_t128", "edge_t90"),
             ("edge_up", "edge_t90", "edge_t128")]
    rows = []
    for pair_id, a, b in pairs:
        pair_rows, skipped = clip_rows({"pair_id": pair_id, "track_a": a, "track_b": b, "cell": "x"}, tmp_path)
        assert skipped == []
        rows += pair_rows
    return rows


def test_doc_example():
    # the doc's answers: full 186 s and 31 s, party 93 s and 62 s, give or take half a bar
    song = fake_labels()
    half_bar = 2 * 60 / 124
    for mode, (a, b) in {"full": (186, 31), "party": (93, 62)}.items():
        a_cue, b_cue, note = cue_pair(song, song, mode)
        assert abs(a_cue - a) <= half_bar and abs(b_cue - b) <= half_bar
        assert a_cue in song["downbeats"] and b_cue in song["downbeats"]
        assert note == ""


def test_start_and_end_sections_are_skipped():
    song = fake_labels([("start", 0, 1, -40)] + DOC_SECTIONS[:-1] + [("outro", 186, 214, -13), ("end", 214, 217, -40)])
    a_cue, b_cue, note = cue_pair(song, song, "full")
    assert abs(a_cue - 186) <= 1 and abs(b_cue - 31) <= 1 and note == ""


def test_short_intro_moves_later():
    # a 6 s intro is too short to fit B's 32 beats before the cue
    song = fake_labels([("intro", 0, 6, -14)] + DOC_SECTIONS[1:])
    _, b_cue, note = cue_pair(song, song, "full")
    b_before = room_needed(124, 124)[2]
    assert b_before <= b_cue < b_before + 4 * 60 / 124
    assert "moved" in note


def test_next_chorus_when_the_first_is_too_early():
    song = fake_labels([("intro", 0, 10, -14), ("chorus", 10, 41, -7)] + DOC_SECTIONS[3:])
    _, b_cue, note = cue_pair(song, song, "party")
    assert abs(b_cue - 155) <= 1 and "choice 2" in note


def test_no_outro_plays_a_as_long_as_it_fits():
    song = fake_labels(DOC_SECTIONS[:-1] + [("verse", 186, 217, -11)])
    a_cue, _, note = cue_pair(song, song, "full")
    a_after = room_needed(124, 124)[1]
    assert 217 - a_after - 4 * 60 / 124 < a_cue <= 217 - a_after
    assert "no section" in note


def test_no_chorus_uses_the_loudest_section():
    song = fake_labels([("intro", 0, 31, -14), ("inst", 31, 62, -8), ("break", 62, 93, -15), ("inst", 93, 124, -6),
                        ("inst", 124, 186, -9), ("outro", 186, 217, -13)])
    a_cue, b_cue, _ = cue_pair(song, song, "party")
    assert abs(a_cue - 124) <= 1   # end of the loudest
    assert abs(b_cue - 31) <= 1    # start of the first


def test_too_short_song_is_skipped(tmp_path):
    (tmp_path / "long.json").write_text(json.dumps(fake_labels()))
    short = [("intro", 0, 10, -14), ("chorus", 10, 30, -7), ("outro", 30, 40, -13)]
    (tmp_path / "short.json").write_text(json.dumps(fake_labels(short, duration=40.0)))
    rows, skipped = clip_rows({"pair_id": "p1", "track_a": "short", "track_b": "long"}, tmp_path)
    assert rows == [] and [clip_id for clip_id, _ in skipped] == ["p1_full", "p1_party"]
    assert "A is too short" in skipped[0][1]


def test_clips_build(tmp_path):
    rows = make_pairs(tmp_path)
    with open(tmp_path / "clips.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    song = fake_song(217, seed=0)
    for row in read_clip_list(tmp_path / "clips.csv"):
        assert row["cell"] == "x"
        assert ("moved" in row["note"]) == row["clip_id"].startswith("edge")
        build_clip(song, song, row["a_cue_out_sec"], row["b_cue_in_sec"], row["bpm_a"], row["bpm_b"])


def test_room_for_b1(tmp_path):
    # B1 needs 30 s of each song around the middle of its transition, with B at A's tempo
    for row in make_pairs(tmp_path):
        bpm_a, bpm_b = row["bpm_a"], row["bpm_b"]
        half_gap = GAP_BEATS / 2 * 60 / bpm_a
        assert row["a_cue_out_sec"] + half_gap >= B1_WINDOW_SEC / 2
        assert (217 - row["b_cue_in_sec"]) * bpm_b / bpm_a - half_gap >= B1_WINDOW_SEC / 2


@needs_rubberband
def test_b0_runs(tmp_path):
    from run_b0 import mix_b0
    song = fake_song(217, seed=0)
    for row in make_pairs(tmp_path):
        if row["clip_id"].startswith(("far", "edge")):
            mix_b0(song, song, row["a_cue_out_sec"], row["b_cue_in_sec"], row["bpm_a"], row["bpm_b"])
