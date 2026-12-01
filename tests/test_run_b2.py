import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck import sa3_common  # noqa: E402
from thirddeck.audio import save_wav  # noqa: E402
from thirddeck.data.clips import SAMPLE_RATE  # noqa: E402

spec = importlib.util.spec_from_file_location("run_b2", REPO_DIR / "scripts" / "run_b2.py")
run_b2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_b2)


def test_init_starts_every_seed_from_the_init_methods_wav(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    for name in ["a", "b"]:
        save_wav(tmp_path / f"{name}.wav", 0.1 * rng.standard_normal((2, 60 * SAMPLE_RATE)).astype(np.float32))
    clip_list = tmp_path / "clips.csv"
    clip_list.write_text("clip_id,song_a,song_b,a_cue_out_sec,b_cue_in_sec,bpm_a,bpm_b,prompt\n"
                         f"clip,{tmp_path / 'a.wav'},{tmp_path / 'b.wav'},30,20,120,120,\n")
    init = tmp_path / "B0"
    read_from = []

    def generate(clip, clip_path, prompt, seed, sigma):
        read_from.append(Path(clip_path))
        return clip.audio, {}

    monkeypatch.setattr(run_b2, "load_backend", lambda name: types.SimpleNamespace(generate=generate))
    monkeypatch.setattr(sys, "argv", ["run_b2.py", str(clip_list), "--backend", "mlx", "--seeds", "0", "1",
                                      "--out", str(tmp_path / "out"), "--init", str(init)])
    run_b2.main()
    assert read_from == [init / "clip_s0.wav"] * 2   # B0 has one seed, so every seed starts from its s0
    assert (tmp_path / "out" / "B2+B0init" / "runs.csv").exists()


def test_lora_needs_torch_and_renames_the_method(monkeypatch):
    backend = types.SimpleNamespace(LORA=None)
    monkeypatch.setattr(sa3_common, "load_backend", lambda name: backend)
    args = lambda backend_name, lora: argparse.Namespace(backend=backend_name, lora=lora)

    assert sa3_common.use_lora(args("torch", None)) == ""
    assert backend.LORA is None
    with pytest.raises(SystemExit, match="needs --backend torch"):
        sa3_common.use_lora(args("mlx", "run2.ckpt"))
    assert sa3_common.use_lora(args("torch", "run2.ckpt")) == "+LoRA"
    assert backend.LORA == "run2.ckpt"
