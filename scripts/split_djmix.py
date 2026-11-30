# Splits the djmix transitions by whole mix: a held-out set for FAD and realism, the rest for Stage 2 LoRA.
# Makes symlinks and leaves the source folder as it is, so the original import keeps working.
#   python scripts/split_djmix.py data/djmix_finetune --out data/djmix_split
# Writes <out>/fad_ref_raw and <out>/lora_train (symlinks), and configs/djmix_split.json with the mix ids.
# Then crop the reference: scripts/crop_reference.py <out>/fad_ref_raw --out <out>/fad_ref_g32

import argparse
import json
import random
import re
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
NAME = re.compile(r"^(mix\d+)-(\d+)\.wav$")
# the mixes data/djmix_ref came from, kept out of training so the old reference stays held out
REF_MIXES = ["mix0000", "mix0002", "mix0003", "mix0004", "mix0005"]


def read_mix_ids(path):
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and len(data) == 1:
        data = next(iter(data.values()))
    if not isinstance(data, list):
        sys.exit(f"error: {path} should hold a list of mix ids, got {type(data).__name__}")
    return {f"mix{x:04d}" if isinstance(x, int) else str(x) for x in data}


def link_all(paths, folder):
    folder.mkdir(parents=True)
    for path in paths:
        (folder / path.name).symlink_to(path.resolve())


def filter_metadata(source, names, out_path):
    meta_path = source / "metadata.json"
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text())
    if not (isinstance(meta, list) and meta and isinstance(meta[0], dict) and "audio_file" in meta[0]):
        return False
    out_path.write_text(json.dumps([row for row in meta if row["audio_file"] in names], indent=1))
    return True


def main():
    parser = argparse.ArgumentParser(description="Split djmix transitions by mix into FAD and LoRA sets.")
    parser.add_argument("folder", help="folder of mixNNNN-KK.wav transitions")
    parser.add_argument("--out", required=True)
    parser.add_argument("--heldout-mixes", type=int, default=100, help="number of mixes held out for FAD")
    parser.add_argument("--per-mix", type=int, default=3, help="max transitions taken from each held-out mix")
    parser.add_argument("--train-mixes", help="JSON list of mix ids to train on (default: every other mix)")
    parser.add_argument("--split-file", default=str(REPO_DIR / "configs" / "djmix_split.json"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    source = Path(args.folder)
    out = Path(args.out)
    fad_dir, train_dir = out / "fad_ref_raw", out / "lora_train"
    for folder in (fad_dir, train_dir):
        if folder.exists():
            sys.exit(f"error: {folder} already exists, delete it first")

    by_mix = {}
    skipped = 0
    for path in sorted(source.glob("*.wav")):
        match = NAME.match(path.name)
        if match:
            by_mix.setdefault(match.group(1), []).append(path)
        else:
            skipped += 1
    print(f"{sum(map(len, by_mix.values()))} transitions from {len(by_mix)} mixes ({skipped} other wavs skipped)")

    rng = random.Random(args.seed)
    train_pool = read_mix_ids(args.train_mixes) & set(by_mix) if args.train_mixes else set(by_mix)
    forced = [mix for mix in REF_MIXES if mix in by_mix]
    clash = sorted(set(forced) & train_pool) if args.train_mixes else []
    if clash:
        print(f"warning: {clash} are in --train-mixes but data/djmix_ref came from them, so they're held out instead")

    # held-out mixes come from outside the training list when one is given
    candidates = sorted(set(by_mix) - set(forced) - (train_pool if args.train_mixes else set()))
    extra = max(0, args.heldout_mixes - len(forced))
    if extra > len(candidates):
        sys.exit(f"error: only {len(candidates)} mixes left to hold out, asked for {extra} more")
    heldout = sorted(forced + rng.sample(candidates, extra))
    train_mixes = sorted(train_pool - set(heldout))

    fad_files = []
    for mix in heldout:
        paths = by_mix[mix]
        fad_files += sorted(rng.sample(paths, min(args.per_mix, len(paths))))
    train_files = [path for mix in train_mixes for path in by_mix[mix]]

    link_all(fad_files, fad_dir)
    link_all(train_files, train_dir)
    for folder, files in ((fad_dir, fad_files), (train_dir, train_files)):
        if not filter_metadata(source, {path.name for path in files}, folder / "metadata.json"):
            print(f"note: metadata.json isn't a list of {{audio_file: ...}} rows, none copied to {folder}")

    split = {"source": str(source.resolve()), "seed": args.seed, "per_mix": args.per_mix,
             "heldout_mixes": heldout, "fad_files": [path.name for path in fad_files], "train_mixes": train_mixes}
    Path(args.split_file).write_text(json.dumps(split, indent=1) + "\n")

    unused = len(by_mix) - len(heldout) - len(train_mixes)
    print(f"FAD reference: {len(fad_files)} transitions from {len(heldout)} mixes -> {fad_dir}")
    print(f"LoRA training: {len(train_files)} transitions from {len(train_mixes)} mixes -> {train_dir}")
    print(f"unused: {unused} mixes (neither held out nor in the training list)")
    print(f"split saved to {args.split_file}")


if __name__ == "__main__":
    main()
