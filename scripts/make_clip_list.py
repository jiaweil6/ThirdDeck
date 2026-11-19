# Pair list -> clip list, two clips per pair (full and party). Cue rules are in thirddeck/data/cues.py.
# Pair list columns: pair_id, track_a, track_b, plus any others (copied over).
#   python scripts/make_clip_list.py configs/test_pairs.csv --out configs/test_clips.csv

import argparse
import csv
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.data.cues import clip_rows  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Make a clip list from a pair list and the song labels.")
    parser.add_argument("pair_list")
    parser.add_argument("--labels", default=REPO_DIR / "labels" / "songs", help="folder of <track_id>.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.pair_list, newline="") as f:
        pairs = list(csv.DictReader(f))
    rows, skipped = [], []
    for pair in pairs:
        pair_rows, pair_skipped = clip_rows(pair, args.labels)
        rows += pair_rows
        skipped += pair_skipped
    if not rows:
        sys.exit("no clips, every pair was skipped")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    moved = sum(1 for row in rows if row["note"])
    print(f"{len(rows)} clips from {len(pairs)} pairs, {moved} with a note")
    for clip_id, reason in skipped:
        print(f"  skipped {clip_id}: {reason}")


if __name__ == "__main__":
    main()
