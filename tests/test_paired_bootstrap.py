import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "scripts"))
from paired_bootstrap import paired_bootstrap  # noqa: E402


def test_pairs_by_clip_and_averages_seeds():
    a = {"c1": [1.0, 0.0, 1.0], "c2": [0.5], "only_a": [9.0]}   # c1 averages to 2/3; only shared clips count
    b = {"c1": [0.0], "c2": [0.5], "only_b": [-9.0]}
    diff, lo, hi, up, down, n = paired_bootstrap(a, b, np.random.default_rng(0))
    assert n == 2 and (up, down) == (1, 0)
    assert np.isclose(diff, (2 / 3 + 0) / 2)
    assert 0 <= lo <= diff <= hi <= 2 / 3


def test_constant_difference_has_no_spread():
    a = {f"c{i}": [1.0] for i in range(40)}
    b = {f"c{i}": [0.75] for i in range(40)}
    diff, lo, hi, *_ = paired_bootstrap(a, b, np.random.default_rng(0))
    assert np.isclose(diff, 0.25) and np.isclose(lo, 0.25) and np.isclose(hi, 0.25)
