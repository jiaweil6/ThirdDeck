import csv
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "scripts"))
from analyze_listening_test import judgements, read_export, summarize  # noqa: E402

KEY = {"t01": {"comparison": "final_vs_b0", "clip_id": "c1", "method_a": "final", "method_b": "B0"},
       "t02": {"comparison": "final_vs_b0", "clip_id": "c2", "method_a": "B0", "method_b": "final"}}


def write_export(path, answers):
    """A Qualtrics-style export: names, question text, import ids, then one row per response."""
    names = ["ResponseId", "DistributionChannel", "listening_device", "t01", "t01_why", "t02", "t02_why"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerows([names, ["Response ID", "Channel", "What are you listening on?"] + ["Which…?", "Why?"] * 2,
                     ['{"ImportId":"_recordId"}'] * len(names)])
        w.writerows(answers)


def test_maps_answers_through_the_key(tmp_path):
    write_export(tmp_path / "r.csv", [
        ["R1", "anonymous", "Headphones or earbuds", "A", "On the beat,Keys fit together", "A", ""],  # win, loss
        ["R2", "anonymous", "Phone or laptop speaker", "", "", "B", "Sounds natural"],              # win
        ["R3", "anonymous", "", "Can't tell", "", "", ""],                                          # tie
        ["R4", "preview", "", "B", "", "B", ""],                                                    # skipped
    ])
    names, responses, skipped = read_export(tmp_path / "r.csv")
    assert skipped == 1 and len(responses) == 3
    js = judgements(responses, KEY)
    assert [j["outcome"] for j in js] == [1.0, 0.0, 1.0, 0.5]
    assert js[0]["why"] == ["On the beat", "Keys fit together"] and js[3]["device"] == "not given"
    s = summarize(js, np.random.default_rng(0))
    assert (s["listeners"], s["n"], s["final_wins"], s["final_losses"], s["cant_tell"]) == (3, 4, 2, 1, 1)
    assert s["win_rate"] == 0.625 and s["ci_lo"] <= 0.625 <= s["ci_hi"]


def test_reads_the_surveys_question_names(tmp_path):
    """The Qualtrics survey names its questions tNN_preference / tNN_reasons / tNN_other."""
    names = ["ResponseId", "DistributionChannel", "listening_device", "t01_preference", "t01_reasons", "t01_other"]
    with open(tmp_path / "r.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([names, names, ['{"ImportId":"x"}'] * len(names),
                                 ["R1", "anonymous", "Headphones or earbuds", "B", "Sounds like real music, no glitches,No awkward quiet gap", "free text, here"]])
    _, responses, _ = read_export(tmp_path / "r.csv")
    js = judgements(responses, KEY)
    assert [j["outcome"] for j in js] == [0.0]  # t01's B is B0
    assert js[0]["why"] == ["No awkward quiet gap", "Sounds like real music, no glitches"]  # comma inside a choice; _other ignored
