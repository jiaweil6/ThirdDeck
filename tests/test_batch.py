import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import save_wav  # noqa: E402
from thirddeck.batch import run_method  # noqa: E402
from thirddeck.data.clips import SAMPLE_RATE  # noqa: E402


def test_rerun_skips_done_runs_but_refuses_new_settings(tmp_path):
    rng = np.random.default_rng(0)
    for name in ["a", "b"]:
        save_wav(tmp_path / f"{name}.wav", 0.1 * rng.standard_normal((2, 60 * SAMPLE_RATE)).astype(np.float32))
    clip_list = tmp_path / "clips.csv"
    clip_list.write_text("clip_id,song_a,song_b,a_cue_out_sec,b_cue_in_sec,bpm_a,bpm_b,prompt\n"
                         f"clip,{tmp_path / 'a.wav'},{tmp_path / 'b.wav'},30,20,120,120,\n")
    args = argparse.Namespace(clip_list=str(clip_list), seeds=[0], out=str(tmp_path / "out"))
    calls = []

    def generate(clip, clip_path, row, seed):
        calls.append(seed)
        return clip.audio, {}

    run_method("M", generate, args, {"xi": 0.03})
    run_method("M", generate, args, {"xi": 0.03})
    assert calls == [0]
    with pytest.raises(ValueError, match="different xi"):
        run_method("M", generate, args, {"xi": 0.1})
