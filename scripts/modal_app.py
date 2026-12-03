# Runs our CUDA scripts on Modal, for when Delta's queue is full. Same env as scripts/setup_sa3_cuda.sh
# (torch 2.7.1 cu126, SA3 at the same commit, no FlashAttention), on a T4 unless MODAL_GPU says otherwise.
# Data, the SA3 weights and outputs live on the Modal volume thirddeck-data, so the repo's data/ and outputs/
# point there inside the container.
#
# One-time setup, from the repo root:
#   modal secret create huggingface HF_TOKEN="$(cat ~/.cache/huggingface/token)"
#   modal volume create thirddeck-data
#   modal volume put thirddeck-data data/jamendo/audio data/jamendo/audio
#   modal run scripts/modal_app.py::download_weights
# Then any script with the same arguments as on Delta (--backend torch is the default off a Mac):
#   modal run scripts/modal_app.py --args "scripts/check_cuda.py"
#   modal run --detach scripts/modal_app.py --args "scripts/run_b2.py configs/jamendo_clips.csv --out outputs/cuda/x"
#   MODAL_GPU=L4 modal run scripts/modal_app.py --args "..."
# --detach keeps it running if you close the terminal. Get results back with
#   modal volume get thirddeck-data outputs/cuda/<experiment> outputs/cuda/

import os
import shlex
import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
REMOTE = "/root/thirddeck"
SA3_COMMIT = "790793b89ddceea612be9ce42ff6830d18f6fa57"   # same as scripts/setup_sa3_cuda.sh
GPU = os.environ.get("MODAL_GPU", "T4")
SKIP = ["**/__pycache__", "**/*.pyc"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==2.7.1", "torchaudio==2.7.1", "torchvision==0.22.1",
                 index_url="https://download.pytorch.org/whl/cu126")
    .run_commands(
        f"git init -q {REMOTE}/external/stable-audio-3",
        f"git -C {REMOTE}/external/stable-audio-3 remote add origin https://github.com/Stability-AI/stable-audio-3.git",
        f"git -C {REMOTE}/external/stable-audio-3 fetch -q --depth 1 origin {SA3_COMMIT}",
        f"git -C {REMOTE}/external/stable-audio-3 checkout -q FETCH_HEAD",
        f"pip install -e {REMOTE}/external/stable-audio-3",
    )
    .pip_install_from_requirements(str(REPO / "requirements-cuda.txt"))
    # Beat This!'s checkpoint, cached in the image
    .run_commands("python -c \"from beat_this.inference import load_model; load_model('final0', 'cpu')\"")
    .pip_install("pytorch_lightning==2.5.5", "dill", "wandb")   # SA3's train_lora.py, for scripts/eval_lora_heldout.py
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO / "thirddeck", f"{REMOTE}/thirddeck", ignore=SKIP)
    .add_local_dir(REPO / "scripts", f"{REMOTE}/scripts", ignore=SKIP)
    .add_local_dir(REPO / "configs", f"{REMOTE}/configs")
)

app = modal.App("thirddeck", image=image)
volume = modal.Volume.from_name("thirddeck-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")


def link_volume():
    # data/ and outputs/ live on the volume
    for name in ["data", "outputs"]:
        Path(f"/vol/{name}").mkdir(parents=True, exist_ok=True)
        link = Path(REMOTE) / name
        if not link.exists():
            link.symlink_to(f"/vol/{name}")


@app.function(volumes={"/vol": volume}, secrets=[hf_secret], timeout=3600)
def download_weights():
    from huggingface_hub import snapshot_download

    # same files as setup_sa3_cuda.sh
    snapshot_download("stabilityai/stable-audio-3-medium", token=os.environ["HF_TOKEN"],
                      allow_patterns=["model_config.json", "model.safetensors", "t5gemma-b-b-ul2/*"])
    volume.commit()
    print("weights saved to the volume")


@app.function(gpu=GPU, volumes={"/vol": volume}, secrets=[hf_secret], timeout=24 * 3600)
def run(args: str):
    link_volume()
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    try:
        subprocess.run(["python", "-u", *shlex.split(args)], cwd=REMOTE, check=True)
    finally:
        volume.commit()   # keep finished runs even if the script fails


@app.local_entrypoint()
def main(args: str):
    run.remote(args)
