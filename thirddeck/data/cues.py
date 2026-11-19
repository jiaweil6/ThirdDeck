# Picks the cue points for each song pair, in two modes:
#   full    A leaves at its outro, B comes in after its intro
#   party   A leaves after its loudest chorus, B comes in at its first chorus
# Cues land on downbeats. If a cue is too close to the start or end of a song for some method to run, it moves to
# the nearest downbeat that works, and the note says so.

import json
from pathlib import Path

import numpy as np

from thirddeck.data.clips import CONTEXT_SEC, GAP_BEATS, gap_seconds

MODES = ["full", "party"]
B0_ROLL_SEC = 1.0      # B0 uses 1 s of extra audio on each side of the gap
B1_WINDOW_SEC = 60.0   # B1 mixes a 60 s window around the transition
MARGIN_SEC = 2.0       # B1 finds its own downbeats, which can be a bit off from ours


def load_labels(path):
    with open(path) as f:
        return json.load(f)


def room_needed(bpm_a, bpm_b):
    """How many seconds every method needs: A before its cue, A after, B before its cue, B after."""
    gap = gap_seconds(bpm_a, bpm_b)
    b1_half = B1_WINDOW_SEC / 2 - GAP_BEATS / 2 * 60 / bpm_a   # B1's window past each cue
    a_before = max(CONTEXT_SEC, b1_half)
    a_after = max(gap, GAP_BEATS * 60 / bpm_a + B0_ROLL_SEC * bpm_b / bpm_a)   # B0 plays 32 of A's beats
    b_before = max(gap, GAP_BEATS * 60 / bpm_b)                                 # and 32 of B's
    b_after = max(CONTEXT_SEC, b1_half * bpm_a / bpm_b)   # B1 changes B to A's tempo
    return tuple(seconds + MARGIN_SEC for seconds in (a_before, a_after, b_before, b_after))


def outro_start(labels):
    start = None
    for section in reversed(labels["sections"]):
        if section["label"] == "end" and start is None:
            continue
        if section["label"] != "outro":
            break
        start = section["start"]
    return start


def intro_end(labels):
    end = None
    for section in labels["sections"]:
        if section["label"] == "start" and end is None:
            continue
        if section["label"] != "intro":
            break
        end = section["end"]
    return end


def candidates(labels, song, mode):
    """Possible cues, best first, and where to go if there are none ("earliest" or "latest")."""
    if mode == "full" and song == "a":
        start = outro_start(labels)
        return ([] if start is None else [start]), "latest"
    if mode == "full" and song == "b":
        end = intro_end(labels)
        return ([] if end is None else [end]), "earliest"
    choruses = [s for s in labels["sections"] if s["label"] == "chorus"]
    if not choruses:   # EDM often has no chorus label
        choruses = [s for s in labels["sections"] if s["label"] not in {"start", "end", "intro", "outro"}]
    if song == "a":
        return [s["end"] for s in sorted(choruses, key=lambda s: -s["loudness_lufs"])], "latest"
    return [s["start"] for s in choruses], "earliest"


def place_cue(labels, song, mode, lowest, highest):
    """The first possible cue between lowest and highest. Returns (cue_sec, note), cue_sec None if nothing fits."""
    downbeats = np.asarray(labels["downbeats"], dtype=float)
    fits = downbeats[(downbeats >= lowest) & (downbeats <= highest)]
    if len(fits) == 0:
        return None, f"{song.upper()} is too short, no downbeat between {lowest:.1f} s and {highest:.1f} s"

    targets, fallback = candidates(labels, song, mode)
    for i, target in enumerate(targets):
        cue = downbeats[np.argmin(np.abs(downbeats - target))]
        if lowest <= cue <= highest:
            return float(cue), "" if i == 0 else f"{song.upper()}: used choice {i + 1}"
    if targets:
        cue = fits[np.argmin(np.abs(fits - targets[0]))]
        return float(cue), f"{song.upper()}: moved {cue - targets[0]:+.1f} s to fit"
    cue = fits[0] if fallback == "earliest" else fits[-1]
    return float(cue), f"{song.upper()}: no section for the rule, used the {fallback} downbeat"


def cue_pair(labels_a, labels_b, mode):
    """Returns (a_cue_out_sec, b_cue_in_sec, note). The cues are None if a song is too short."""
    a_before, a_after, b_before, b_after = room_needed(labels_a["bpm"], labels_b["bpm"])
    a_cue, a_note = place_cue(labels_a, "a", mode, a_before, labels_a["duration_sec"] - a_after)
    b_cue, b_note = place_cue(labels_b, "b", mode, b_before, labels_b["duration_sec"] - b_after)
    note = "; ".join(n for n in [a_note, b_note] if n)
    if a_cue is None or b_cue is None:
        return None, None, note
    return a_cue, b_cue, note


def clip_rows(pair, labels_dir):
    """One clip list row per mode. Returns (rows, skipped), skipped being (clip_id, reason) pairs."""
    labels_a = load_labels(Path(labels_dir) / f"{pair['track_a']}.json")
    labels_b = load_labels(Path(labels_dir) / f"{pair['track_b']}.json")
    extra = {k: v for k, v in pair.items() if k not in {"pair_id", "track_a", "track_b"}}
    rows, skipped = [], []
    for mode in MODES:
        clip_id = f"{pair['pair_id']}_{mode}"
        a_cue, b_cue, note = cue_pair(labels_a, labels_b, mode)
        if a_cue is None:
            skipped.append((clip_id, note))
            continue
        rows.append({"clip_id": clip_id, "song_a": labels_a["path"], "song_b": labels_b["path"],
                     "a_cue_out_sec": round(a_cue, 3), "b_cue_in_sec": round(b_cue, 3),
                     "bpm_a": labels_a["bpm"], "bpm_b": labels_b["bpm"], "prompt": "",
                     "key_a": f"{labels_a['key']['key']} {labels_a['key']['scale']}",
                     "key_b": f"{labels_b['key']['key']} {labels_b['key']['scale']}",
                     "pair_id": pair["pair_id"], "mode": mode, **extra, "note": note})
    return rows, skipped
