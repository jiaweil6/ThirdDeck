# Prompt variants for SA3: one clip list per variant, the same clips with only the prompt column changed, so a run
# of run_b2.py per list isolates what the prompt does. Post-trained SA3 ignores cfg_scale and negative prompts
# (its docs/workflows/inference.md), so the prompt text is the only lever.
#   python scripts/make_prompt_variants.py configs/jamendo_val_clips.csv --out configs/prompts
# Writes <out>/<clip list name>_<variant>.csv for every variant in VARIANTS.
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from thirddeck.data.clips import DEFAULT_PROMPT  # noqa: E402

THEME = {"full": "a smooth DJ transition, the outro of one track blending into the intro of the next",
         "party": "a high-energy DJ transition at the peak of the set, one chorus going straight into the next drop"}


def variants(row):
    """{variant: prompt} for one clip row; every variant starts from our default prompt."""
    bpm = round((float(row["bpm_a"]) + float(row["bpm_b"])) / 2)   # G ramps between the two tempos
    key = f"in {row['key_a']}, then {row['key_b']}"
    beat = "a steady four-to-the-floor kick"
    theme = THEME[row["mode"]]
    parts = {"genre": "Genre: Electronic", "tempo": f"{bpm} BPM", "key": key, "beat": beat, "mode": theme}
    out = {"base": DEFAULT_PROMPT}
    out.update({name: f"{DEFAULT_PROMPT}, {part}" for name, part in parts.items()})
    out["all"] = ", ".join([DEFAULT_PROMPT, *parts.values()])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clips", help="clip list csv")
    parser.add_argument("--out", required=True, help="folder for the variant clip lists")
    args = parser.parse_args()
    with open(args.clips, newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for name in variants(rows[0]):
        path = Path(args.out) / f"{Path(args.clips).stem}_{name}.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows([{**row, "prompt": variants(row)[name]} for row in rows])
        print(path, "|", variants(rows[0])[name])


if __name__ == "__main__":
    main()
