#!/usr/bin/env bash
# One-time setup for B1 (scripts/run_b1.py). Clones DJtransGAN into external/, makes .venv-b1 and downloads the
# pretrained weights (~280 MB). Needs uv, ffmpeg and rubberband. Safe to re-run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DJ_DIR="$ROOT/external/DJtransGAN"
DJ_COMMIT="64228931f3b4514f289fbbbc0e5675adb57aeb88"       # master as of 2026-11-18 (last change 2025-11-07)
MADMOM_COMMIT="27f032e8947204902c675e5e341a3faf5dc86dae"   # main as of 2026-11-18
PY="$ROOT/.venv-b1/bin/python"

command -v uv >/dev/null || { echo "error: uv not found. Install it with: brew install uv" >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo "error: ffmpeg not found. Install it with: brew install ffmpeg" >&2; exit 1; }
command -v rubberband >/dev/null || { echo "error: rubberband not found. Install it with: brew install rubberband" >&2; exit 1; }

echo "→ DJtransGAN repo at $DJ_DIR (commit ${DJ_COMMIT:0:7})"
if [[ ! -d "$DJ_DIR/.git" ]]; then
    mkdir -p "$DJ_DIR"
    git -C "$DJ_DIR" init -q
    git -C "$DJ_DIR" remote add origin https://github.com/ChenPaulYu/DJtransGAN.git
fi
if [[ "$(git -C "$DJ_DIR" rev-parse -q --verify HEAD || true)" != "$DJ_COMMIT" ]]; then
    git -C "$DJ_DIR" fetch -q --depth 1 origin "$DJ_COMMIT"
    git -C "$DJ_DIR" checkout -q FETCH_HEAD
fi

echo "→ Python environment at $ROOT/.venv-b1"
[[ -x "$PY" ]] || uv venv -q --python 3.11 "$ROOT/.venv-b1"
uv pip install -q --python "$PY" -r "$ROOT/requirements-b1.txt" cython "setuptools<70" wheel
# madmom has to build against the numpy installed above
uv pip install -q --python "$PY" --no-build-isolation "madmom @ git+https://github.com/CPJKU/madmom@$MADMOM_COMMIT"

echo "→ Pretrained generators"
cd "$DJ_DIR"
"$PY" -c "import warnings; warnings.filterwarnings('ignore'); from djtransgan.utils import download_pretrained; download_pretrained()" >/dev/null
shasum -a 256 -c - <<'EOF'
495987d70bd873fb94838b3af705be85d368a6639659f2ffcc2b05a9740e8fd2  pretrained/djtransgan_minmax.pt
baf96044378763655cba49cc79943040f7287b95d7146b020017147cec0db2cc  pretrained/djtransgan_least_square.pt
EOF

echo "Done. Run B1 from the repo root: .venv-b1/bin/python scripts/run_b1.py configs/pilot_clips.csv --out outputs/pilot"
