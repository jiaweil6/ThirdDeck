import json
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.training import djmix_masks  # noqa: E402


def row(name, prev, next_, g=(12.0, 28.0), duration=40.0):
    return {"audio_file": name, "duration_seconds": duration,
            "segments": {"G": {"clip_start_seconds": g[0], "clip_end_seconds": g[1]}},
            "tracks": {"prev": {"id": prev}, "next": {"id": next_}}}


def test_load_table_drops_clips_with_a_reference_song(tmp_path):
    meta = [row("ref.wav", "s1", "s2"),            # FAD reference
            row("shares.wav", "s2", "s3"),         # plays s2, a reference song
            row("clean.wav", "s4", "s5"),
            row("long_g.wav", "s6", "s7", g=(12.0, 50.0))]
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(meta))
    djmix_masks.TABLE.clear()
    kept = djmix_masks.load_table(path, ["shares.wav", "clean.wav", "long_g.wav"], 4.0, 36.0, 60.0, ["ref.wav"])
    assert kept == ["clean.wav"]
