# Stage 2: LoRA on real DJ transitions, with the loss on G only (thirddeck/training/djmix_masks.py).
# Runs SA3's own scripts/train_lora.py, with three swaps: our clip list, our metadata (prompt + G times), and a
# fixed mask over G in place of its random inpainting masks. Every train_lora.py flag still works.
#
# Run from the repo root on a GPU node with the SA3 env plus pytorch_lightning and dill:
#   python scripts/train_lora_masked.py --save_dir outputs/lora/run1 --steps 2000 --batch_size 4
# Train on medium-base; SA3's docs say the LoRA then works on the post-trained medium model we sample with.

import argparse
import functools
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
SA3_DIR = REPO_DIR / "external" / "stable-audio-3"
sys.path.insert(0, str(REPO_DIR))
from thirddeck.training import djmix_masks  # noqa: E402


class FirstBatchCheck:
    printed = False


def main():
    parser = argparse.ArgumentParser(description="Masked LoRA on djmix transitions. Other flags go to train_lora.py.")
    parser.add_argument("--train-dir", default=str(REPO_DIR / "data/djmix_split/lora_train"),
                        help="folder of training clips (symlinks from scripts/split_djmix.py)")
    parser.add_argument("--metadata", default=str(REPO_DIR / "data/djmix_finetune/metadata.json"))
    parser.add_argument("--split", default=str(REPO_DIR / "configs/djmix_split.json"),
                        help="split_djmix.py's record; clips sharing a song with its fad_files are dropped")
    parser.add_argument("--realism-ref", default=str(REPO_DIR / "data/djmix_ref/raw"),
                        help="realism reference transitions (<id>_G.wav); clips sharing their songs are dropped too")
    parser.add_argument("--min-g", type=float, default=4.0, help="shortest G kept, in seconds")
    parser.add_argument("--max-g", type=float, default=36.0, help="longest G kept, in seconds")
    parser.add_argument("--max-duration", type=float, default=60.0,
                        help="longest clip kept, in seconds; also the training length, so nothing is cropped")
    parser.add_argument("--save_dir", default="./lora_checkpoints", help="passed on to train_lora.py")
    ours, rest = parser.parse_known_args()

    spec = importlib.util.spec_from_file_location("sa3_train_lora", SA3_DIR / "scripts" / "train_lora.py")
    train_lora = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_lora)
    import stable_audio_3.training.diffusion as sa3_diffusion

    os.makedirs(ours.save_dir, exist_ok=True)

    names = [name for name in os.listdir(ours.train_dir) if name.endswith(".wav")]
    heldout = json.loads(Path(ours.split).read_text())["fad_files"]
    heldout += [name.replace("_G", "") for name in os.listdir(ours.realism_ref) if name.endswith(".wav")]
    kept = djmix_masks.load_table(ours.metadata, names, ours.min_g, ours.max_g, ours.max_duration, heldout)
    filelist = Path(ours.save_dir) / "filelist.txt"
    filelist.write_text("\n".join(kept) + "\n")
    print(f"{len(kept)} of {len(names)} clips kept (G {ours.min_g}-{ours.max_g} s, clip <= {ours.max_duration} s), "
          f"no song from the {len(heldout)} FAD and realism references, list in {filelist}", flush=True)

    djmix_masks.install(sa3_diffusion)
    train_lora.caption_metadata_fn = djmix_masks.metadata_fn
    train_lora.LocalDatasetConfig = functools.partial(train_lora.LocalDatasetConfig, filelist_path=str(filelist))

    class MaskedWrapper(train_lora.DiffusionCondTrainingWrapper):
        def training_step(self, batch, batch_idx):
            _, metadata = batch
            djmix_masks.BATCH = [(md["g_start_sec"], md["g_end_sec"]) for md in metadata]
            djmix_masks.LATENT_RATE = self.sample_rate / self.diffusion.pretransform.downsampling_ratio
            if not FirstBatchCheck.printed:
                FirstBatchCheck.printed = True
                print(f"first batch: latent rate {djmix_masks.LATENT_RATE:.2f}/s, "
                      f"G {[(round(s, 1), round(e, 1)) for s, e in djmix_masks.BATCH]}", flush=True)
            try:
                return super().training_step(batch, batch_idx)
            finally:
                djmix_masks.BATCH = None

    train_lora.DiffusionCondTrainingWrapper = MaskedWrapper
    # train_lora.py builds its parser inside main(), so hand it our argv
    sys.argv = [sys.argv[0], *rest, "--save_dir", ours.save_dir, "--data_dir", ours.train_dir,
                "--duration", str(ours.max_duration)]
    train_lora.main()


if __name__ == "__main__":
    main()
