#!/usr/bin/env bash
# One-time setup for running SA3 on an NVIDIA GPU (NCSA Delta x86, or DeltaAI ARM). Installs into the active
# conda env, so activate it first (on Delta: ~/envs/delta-env). Run on a login node, it needs internet.
#
# 1. Clones Stable Audio 3 at the same pinned commit as the MLX setup into external/stable-audio-3
# 2. Installs torch 2.7.1 for CUDA 12.6 (what SA3 pins; 12.8 on ARM, the only ARM build), SA3 itself, and
#    FlashAttention 2 from a prebuilt x86 wheel (optional: without it SA3 falls back to slower PyTorch attention)
# 3. Installs ffmpeg (reads mp3s) and rubberband (B0) from conda-forge, and our requirements-cuda.txt
# 4. Downloads the Medium weights (~10 GB, into $HF_HOME). Needs a Hugging Face login with access to
#    stabilityai/stable-audio-3-medium: accept its terms on the website, then `hf auth login`
# 5. Caches Beat This!'s final0 checkpoint for the beat loss
#
# Then check it on a GPU node: python scripts/check_cuda.py. Safe to re-run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SA3_DIR="$ROOT/external/stable-audio-3"
SA3_COMMIT="790793b89ddceea612be9ce42ff6830d18f6fa57"   # same as scripts/setup_sa3_mlx.sh
ARCH="$(uname -m)"
if [[ "$ARCH" == "aarch64" ]]; then CUDA_TAG="cu128"; else CUDA_TAG="cu126"; fi   # torch 2.7.1 has ARM wheels only for cu128
TORCH_INDEX="https://download.pytorch.org/whl/$CUDA_TAG"
FLASH_WHEELS="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16"

[[ -n "${CONDA_PREFIX:-}" ]] || { echo "error: activate your conda env first" >&2; exit 1; }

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

echo "→ torch 2.7.1 ($CUDA_TAG, $ARCH) and SA3 into $CONDA_PREFIX"
pip install -q torch==2.7.1 torchaudio==2.7.1 torchvision==0.22.1 --index-url "$TORCH_INDEX"   # torchvision only so an old one doesn't clash
pip install -q -e "$SA3_DIR"
pip install -q -r "$ROOT/requirements-cuda.txt"

PY_TAG="cp$(python -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')"
if [[ "$ARCH" == "x86_64" ]]; then
    echo "→ FlashAttention 2 ($PY_TAG)"
    pip install -q "$FLASH_WHEELS/flash_attn-2.6.3+cu126torch2.7-$PY_TAG-$PY_TAG-linux_x86_64.whl" \
        || echo "warning: no flash-attn wheel for $PY_TAG, SA3 will use PyTorch attention (slower, same results)" >&2
else
    echo "→ skipping FlashAttention 2 (no $ARCH wheel), SA3 will use PyTorch attention (slower, same results)"
fi

if [[ "$ARCH" == "aarch64" ]]; then
    # conda-forge has no ARM rubberband, and only B0 needs it
    echo "→ ffmpeg (skipping rubberband: no aarch64 build, run B0 on Delta or the Mac)"
    command -v ffmpeg >/dev/null || "${CONDA_EXE:-conda}" install -q -y -p "$CONDA_PREFIX" -c conda-forge ffmpeg
else
    echo "→ ffmpeg and rubberband"
    command -v ffmpeg >/dev/null && command -v rubberband >/dev/null \
        || "${CONDA_EXE:-conda}" install -q -y -p "$CONDA_PREFIX" -c conda-forge ffmpeg rubberband   # conda is a shell function in zsh, scripts only see CONDA_EXE
fi

echo "→ Medium weights (first time: ~10 GB into ${HF_HOME:-~/.cache/huggingface})"
python - <<'EOF'
from huggingface_hub import snapshot_download
try:
    # the DiT and codec, plus the T5Gemma text encoder and tokenizer the model loads from the same repo
    snapshot_download("stabilityai/stable-audio-3-medium", allow_patterns=["model_config.json", "model.safetensors",
                                                                         "t5gemma-b-b-ul2/*"])
except Exception as e:
    raise SystemExit(f"couldn't get the Medium weights: {e}\n"
                     "Accept the terms at https://huggingface.co/stabilityai/stable-audio-3-medium, "
                     "then run `hf auth login` and rerun this script.")
EOF

echo "→ Beat This! checkpoint for the beat loss (cached now, in case GPU nodes have no internet)"
python -c "from beat_this.inference import load_model; load_model('final0', 'cpu')"

echo "Done. On a GPU node: python scripts/check_cuda.py"
