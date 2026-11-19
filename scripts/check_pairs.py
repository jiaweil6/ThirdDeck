# Checks a pair list against the song labels and replaces pairs that no longer fit their cell, with Justin's rules
# (data/jamendo/results/song_pairs.json, settings): tempo near is a gap of at most 10%, key distance is the Camelot
# number distance plus 1 for a letter change, near is at most 1 and far at least 3. Songs without a steady beat
# aren't used. Writes the pair list scripts/make_clip_list.py reads.
#   python scripts/check_pairs.py data/jamendo/results/song_pairs.csv --out configs/jamendo_pairs.csv

import argparse
import csv
import json
import random
import sys
from itertools import permutations
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.guidance.losses import key_index  # noqa: E402

MIN_STEADY = 0.5   # share of beat gaps near the median, see make_labels.py
SEED = 42          # same as Justin's


def camelot(key):
    """"A minor" -> (8, "A"). From the Camelot wheel in the team doc."""
    index = key_index(key)
    if index < 12:
        return (7 * index + 7) % 12 + 1, "B"
    return (7 * (index - 12) + 4) % 12 + 1, "A"


def key_distance(key_a, key_b):
    (number_a, letter_a), (number_b, letter_b) = camelot(key_a), camelot(key_b)
    steps = abs(number_a - number_b) % 12
    return min(steps, 12 - steps) + (letter_a != letter_b)


def key_name(labels):
    return f"{labels['key']['key']} {labels['key']['scale']}"


def cell(labels_a, labels_b):
    """The grid cell of a pair, or None for the excluded key distance of 2."""
    gap = 100 * (max(labels_a["bpm"], labels_b["bpm"]) / min(labels_a["bpm"], labels_b["bpm"]) - 1)
    distance = key_distance(key_name(labels_a), key_name(labels_b))
    if distance == 2:
        return None
    return f"tempo_{'near' if gap <= 10 else 'far'}_key_{'near' if distance <= 1 else 'far'}"


def main():
    parser = argparse.ArgumentParser(description="Check a pair list against the labels and replace pairs that don't fit.")
    parser.add_argument("pair_list", help="Justin's song_pairs.csv")
    parser.add_argument("--labels", default=REPO_DIR / "labels" / "songs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    labels = {p.stem: json.load(open(p)) for p in Path(args.labels).glob("*.json")}
    steady = sorted(t for t, l in labels.items() if l["steady_beat"] >= MIN_STEADY)
    with open(args.pair_list, newline="", encoding="utf-8-sig") as f:
        pairs = list(csv.DictReader(f))

    rng = random.Random(SEED)
    used = {(p["track_id_a"], p["track_id_b"]) for p in pairs}
    rows = []
    for pair in pairs:
        a, b, wanted = pair["track_id_a"], pair["track_id_b"], pair["category"]
        if a in steady and b in steady and cell(labels[a], labels[b]) == wanted:
            rows.append({"pair_id": pair["pair_id"], "track_a": a, "track_b": b, "cell": wanted, "source": "justin"})
            continue
        options = [(x, y) for x, y in permutations(steady, 2)
                   if (x, y) not in used and cell(labels[x], labels[y]) == wanted]
        x, y = rng.choice(options)
        used.add((x, y))
        rows.append({"pair_id": pair["pair_id"], "track_a": x, "track_b": y, "cell": wanted, "source": f"replaced {a} {b}"})
        print(f"{pair['pair_id']}: replaced {a} -> {b} with {x} -> {y}")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} pairs, {sum(r['source'] == 'justin' for r in rows)} kept as they were, saved to {args.out}")


if __name__ == "__main__":
    main()
