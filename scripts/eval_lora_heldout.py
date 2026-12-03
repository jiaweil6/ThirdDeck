# Stage 2 check: does a LoRA lower the loss on held-out transitions? The training loss draws a new noise level each
# batch and swings by about 0.025, which can hide a small gain, so here every checkpoint sees the same held-out
# clips with the same noise levels and noise. Clips: the FAD reference transitions, whose songs Stage 2 never saw.
# The loss is SA3's own training_step with our transition mask, exactly as train_lora_masked.py trains it.
#   python scripts/eval_lora_heldout.py none outputs/lora/run2/epoch=0-step=2000.ckpt --out outputs/lora/heldout.csv
# "none" is the same adapter with nothing trained (an identity), i.e. plain medium-base.
import argparse
import csv
import gc
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

REPO_DIR = Path(__file__).resolve().parent.parent
SA3_DIR = REPO_DIR / "external" / "stable-audio-3"
sys.path.insert(0, str(REPO_DIR))
from thirddeck.training import djmix_masks  # noqa: E402


def load_train_lora():
    spec = importlib.util.spec_from_file_location("sa3_train_lora", SA3_DIR / "scripts" / "train_lora.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_wrapper(train_lora, sa3_diffusion, model, model_config, lora_state_dict):
    # same settings as train_lora.py's train(), so the loss matches training
    return sa3_diffusion.DiffusionCondTrainingWrapper(
        model, mask_loss_weight=1.0, mask_padding_attention=True, silence_extension_scale_seconds=4.0, use_ema=False,
        log_loss_info=False,
        optimizer_configs={"diffusion": {"optimizer": {"type": "AdamW", "config": {"lr": 0.0}}}},
        pre_encoded=False, timestep_sampler="trunc_logit_normal", timestep_sampler_options={},
        inpainting_config={"mask_kwargs": {"mask_type_probabilities": [0.1, 0.8, 0.1]}},
        use_effective_length_for_schedule=True, sample_rate=model_config.get("sample_rate", 44100),
        sample_size=model_config.get("sample_size"),
        lora_config={"rank": 16, "alpha": 16, "adapter_type": "dora-rows", "dropout": 0.0, "include": None,
                     "exclude": None},
        lora_state_dict=lora_state_dict, svd_bases_path=None, log_every_n_steps=1, ot_coupling=True,
        base_precision="bf16")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", help='LoRA .ckpt files, or "none" for no trained LoRA')
    parser.add_argument("--clips-dir", default=str(REPO_DIR / "data/djmix_split/fad_ref_raw"))
    parser.add_argument("--metadata", default=str(REPO_DIR / "data/djmix_finetune/metadata.json"))
    parser.add_argument("--split", default=str(REPO_DIR / "configs/djmix_split.json"))
    parser.add_argument("--batches", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", required=True, help="CSV, one row per checkpoint and batch")
    args = parser.parse_args()

    train_lora = load_train_lora()
    import stable_audio_3.training.diffusion as sa3_diffusion
    from stable_audio_3.models.lora.utils import load_lora_checkpoint
    djmix_masks.install(sa3_diffusion)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # same filters as training (G 4-36 s, clip <= 60 s); these songs were dropped from training
    names = json.loads(Path(args.split).read_text())["fad_files"]
    kept = djmix_masks.load_table(args.metadata, names, 4.0, 36.0, 60.0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    filelist = Path(args.out).with_suffix(".filelist.txt")
    filelist.write_text("\n".join(kept) + "\n")

    batches, rows = None, []
    for ckpt in args.checkpoints:
        model, model_config = train_lora.load_model("medium-base", device)
        if batches is None:   # load the clips once, in a fixed order, so every checkpoint sees the same batches
            ds_ratio = model.pretransform.downsampling_ratio
            sample_size = (int(60.0 * model.sample_rate) // ds_ratio) * ds_ratio
            dataset = train_lora.SampleDataset(
                [train_lora.LocalDatasetConfig(id="heldout", path=args.clips_dir, filelist_path=str(filelist),
                                               custom_metadata_fn=djmix_masks.metadata_fn)],
                sample_size=sample_size, sample_rate=model.sample_rate, force_channels="stereo")
            torch.manual_seed(0)
            loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                                                 drop_last=True, collate_fn=train_lora.collation_fn)
            batches = [b for _, b in zip(range(args.batches), loader)]
            print(f"{len(kept)} held-out clips kept, {len(batches)} batches of {args.batch_size}", flush=True)
        state = None if ckpt == "none" else load_lora_checkpoint(ckpt)[0]
        wrapper = make_wrapper(train_lora, sa3_diffusion, model, model_config, state).to(device).eval()
        # training_step reads the lr off a trainer and logs through its own logger; stand in for both
        wrapper._trainer = types.SimpleNamespace(optimizers=[types.SimpleNamespace(param_groups=[{"lr": 0.0}])])
        logged = {}
        wrapper._staggered_logger = types.SimpleNamespace(log=lambda d, module: logged.update(d))
        djmix_masks.LATENT_RATE = model.sample_rate / model.pretransform.downsampling_ratio
        for i, (reals, metadata) in enumerate(batches):
            djmix_masks.BATCH = [(md["g_start_sec"], md["g_end_sec"]) for md in metadata]
            torch.manual_seed(1000 + i)   # same noise levels and noise for every checkpoint
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                wrapper.training_step((reals.to(device), metadata), i)
            rows.append({"checkpoint": ckpt, "batch": i, "mse_signal": float(logged["train/mse_signal"]),
                         "mse_context": float(logged["train/mse_context_loss"])})
        djmix_masks.BATCH = None
        print(ckpt, "mean loss on G", round(np.mean([r["mse_signal"] for r in rows if r["checkpoint"] == ckpt]), 4),
              flush=True)
        del wrapper, model
        gc.collect()   # the Lightning wrapper holds reference cycles; without this each checkpoint keeps a model alive
        torch.cuda.empty_cache()

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # paired against the first checkpoint, batch by batch
    first = np.array([r["mse_signal"] for r in rows if r["checkpoint"] == args.checkpoints[0]])
    for ckpt in args.checkpoints[1:]:
        d = np.array([r["mse_signal"] for r in rows if r["checkpoint"] == ckpt]) - first
        print(f"{ckpt} minus {args.checkpoints[0]}: {d.mean():+.4f} +- {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.4f} "
              f"(lower on {(d < 0).sum()} of {len(d)} batches)", flush=True)


if __name__ == "__main__":
    main()
