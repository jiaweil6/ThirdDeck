# Merges experiment folders that ran the same methods on parts of one clip list (configs/shards/) into one
# folder with the usual layout (thirddeck/batch.py), so the scoring scripts see one experiment.
#   python scripts/merge_shards.py outputs/cuda/jamendo-s0 outputs/cuda/jamendo-s1 ... --out outputs/cuda/jamendo \
#       --clip-list configs/jamendo_clips.csv
# Copies wavs, joins runs.csv and steps.csv, checks that each method's settings match across shards.

import argparse
import csv
import json
import shutil
from pathlib import Path


def read_rows(path):
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        return reader.fieldnames, list(reader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shards", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--clip-list", required=True, help="the full clip list, copied as each method's clips.csv")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "inputs").mkdir(parents=True, exist_ok=True)

    methods = sorted({p.parent.name for shard in args.shards for p in Path(shard).glob("*/runs.csv")})
    for method in methods:
        method_out = out / method
        if (method_out / "runs.csv").exists():
            raise SystemExit(f"{method_out} already has runs.csv, merge into an empty folder")
        method_out.mkdir()
        settings = None
        tables = {"runs.csv": [], "steps.csv": []}
        columns = {}
        for shard in map(Path, args.shards):
            src = shard / method
            if not (src / "runs.csv").exists():
                print(f"note: {src} missing")
                continue
            mine = json.loads((src / "settings.json").read_text())
            mine.pop("clip_list", None)
            if settings is not None and mine != settings:
                raise SystemExit(f"{src} settings differ from the other shards")
            settings = mine
            for name in tables:
                if (src / name).exists():
                    columns[name], rows = read_rows(src / name)
                    tables[name] += rows
            for wav in src.glob("*.wav"):
                shutil.copy2(wav, method_out / wav.name)
            for wav in (shard / "inputs").glob("*.wav"):
                if not (out / "inputs" / wav.name).exists():
                    shutil.copy2(wav, out / "inputs" / wav.name)
        settings["clip_list"] = str(Path(args.clip_list).resolve())
        (method_out / "settings.json").write_text(json.dumps(settings, indent=2))
        shutil.copy(args.clip_list, method_out / "clips.csv")
        for name, rows in tables.items():
            if rows:
                with open(method_out / name, "w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=columns[name])
                    writer.writeheader()
                    writer.writerows(rows)
        print(f"{method}: {len(tables['runs.csv'])} runs")


if __name__ == "__main__":
    main()
