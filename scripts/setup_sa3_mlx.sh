#!/usr/bin/env bash
# One-time setup for the SA3 MLX code in this repo (Apple Silicon Macs only).
# Run from anywhere, paths are relative to the repo root.
#
# 1. Clones Stable Audio 3 at a pinned commit into external/stable-audio-3 (gitignored)
# 2. Creates .venv (Python 3.11) at the repo root with SA3's MLX requirements and ours (requirements.txt)
# 3. Registers the "Python (sa3-mlx)" Jupyter kernel
# 4. Downloads the Medium weights (~6.4 GB, into ~/.cache/huggingface)
# Needs uv and ffmpeg. Warns if the rubberband tool is missing (only B0 needs it).
#
# Safe to re-run: finished steps are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SA3_DIR="$ROOT/external/stable-audio-3"
SA3_COMMIT="790793b89ddceea612be9ce42ff6830d18f6fa57"   # main as of 2026-11-02
PY="$ROOT/.venv/bin/python"

if [[ "$(uname -s)/$(uname -m)" != "Darwin/arm64" ]]; then
    echo "error: this needs an Apple Silicon Mac (MLX runs on Metal)." >&2
    exit 1
fi
command -v uv >/dev/null || { echo "error: uv not found. Install it with: brew install uv" >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo "error: ffmpeg not found. Install it with: brew install ffmpeg" >&2; exit 1; }
command -v rubberband >/dev/null || echo "warning: rubberband not found, B0 won't run. Install it with: brew install rubberband" >&2

echo "→ Stable Audio 3 repo at $SA3_DIR (commit ${SA3_COMMIT:0:7})"
if [[ ! -d "$SA3_DIR/.git" ]]; then
    mkdir -p "$SA3_DIR"
    git -C "$SA3_DIR" init -q
    git -C "$SA3_DIR" remote add origin https://github.com/Stability-AI/stable-audio-3.git
fi
if [[ "$(git -C "$SA3_DIR" rev-parse -q --verify HEAD || true)" != "$SA3_COMMIT" ]]; then
    git -C "$SA3_DIR" fetch -q --depth 1 origin "$SA3_COMMIT"
    git -C "$SA3_DIR" checkout -q FETCH_HEAD
fi

echo "→ Python environment at $ROOT/.venv"
[[ -x "$PY" ]] || uv venv -q --python 3.11 "$ROOT/.venv"
uv pip install -q --python "$PY" -r "$SA3_DIR/optimized/mlx/requirements.txt" -r "$ROOT/requirements.txt"

echo "→ Jupyter kernel 'Python (sa3-mlx)'"
"$PY" -m ipykernel install --user --name sa3-mlx --display-name "Python (sa3-mlx)" >/dev/null

echo "→ Medium weights (first time: ~6.4 GB download)"
"$PY" - "$SA3_DIR/optimized/mlx/scripts" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
from weights import DIT_BUNDLES, SHARED, ensure_local
for rel, _ in DIT_BUNDLES["medium"] + SHARED:
    ensure_local(rel)
EOF

echo "Done. Open notebooks/sa3_zero_shot_inpainting.ipynb and pick the 'Python (sa3-mlx)' kernel."
