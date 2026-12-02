# Replicates the DJ-mix statistics of Kim et al. 2020 (Section 6) on the djmix transitions we use for Stage 2,
# from the alignment annotations in data/djmix_finetune/metadata.json:
#   python scripts/replicate_kim.py data/djmix_finetune/metadata.json
# Their definitions, with their filter (match rate >= 0.4):
#   tempo adjustment   track tempo in the mix vs the original track, over the beats between the track's cue points
#   key transposition  semitones the track was shifted by (the alignment's key_change)
#   transition length  beats from the previous track's cue-out to the next track's cue-in, in the mix
import argparse
import json
from collections import Counter

MIN_MATCH_RATE = 0.4


def tempo_change(ann, side):
    """Percent tempo change of the `side` track in the mix, or None if its cue points span no time."""
    track = ann[f"track_cue_out_time_{side}"] - ann[f"track_cue_in_time_{side}"]
    mix = ann[f"mix_cue_out_time_{side}"] - ann[f"mix_cue_in_time_{side}"]
    beats_track = ann[f"track_cue_out_beat_{side}"] - ann[f"track_cue_in_beat_{side}"]
    beats_mix = ann[f"mix_cue_out_beat_{side}"] - ann[f"mix_cue_in_beat_{side}"]
    if min(track, mix, beats_track, beats_mix) <= 0:
        return None
    return 100 * ((beats_mix / mix) / (beats_track / track) - 1)


def main():
    parser = argparse.ArgumentParser(description="Kim et al. 2020 statistics on the djmix metadata.")
    parser.add_argument("metadata")
    args = parser.parse_args()
    rows = json.load(open(args.metadata))

    tracks = {}        # (mix, track index) -> (tempo change %, key change); each track shows up in two transitions
    lengths = []
    for row in rows:
        ann = row["djmix_annotations"]
        for side in ["prev", "next"]:
            if ann[f"match_rate_{side}"] >= MIN_MATCH_RATE:
                key = (row["mix"]["id"], row["tracks"][side]["index"])
                tracks[key] = (tempo_change(ann, side), ann[f"key_change_{side}"])
        if min(ann["match_rate_prev"], ann["match_rate_next"]) >= MIN_MATCH_RATE:
            lengths.append(ann["mix_cue_in_beat_next"] - ann["mix_cue_out_beat_prev"])

    tempos = [abs(t) for t, _ in tracks.values() if t is not None]
    keys = [k for _, k in tracks.values()]
    print(f"{len({m for m, _ in tracks})} mixes, {len(tracks)} matched tracks, {len(lengths)} matched transitions")
    for limit in [5, 10, 20]:
        print(f"tempo adjusted < {limit}%: {100 * sum(t < limit for t in tempos) / len(tempos):.1f}%  (of {len(tempos)})")
    print("key_change values:", sorted(Counter(keys).items())[:15])
    transposed = [k for k in keys if k % 12 != 0]
    print(f"key transposed: {100 * len(transposed) / len(keys):.1f}%, of those by one semitone: "
          f"{100 * sum(k % 12 in (1, 11) for k in transposed) / max(1, len(transposed)):.1f}%")
    positive = [n for n in lengths if n > 0]
    print(f"transition length (beats, positive {len(positive)} of {len(lengths)}): median {sorted(positive)[len(positive) // 2]}")
    print("most common lengths:", Counter(positive).most_common(8))
    counts = Counter(positive)
    for n in [16, 32, 48, 64, 96, 128]:   # Kim et al.'s Figure 6 peaks at multiples of 32; compare with neighbors
        neighbors = [counts[n + d] for d in (-4, -3, -2, 2, 3, 4)]
        print(f"length {n:3d}: {counts[n]:4d} transitions, neighbors (+-2..4 beats) average {sum(neighbors) / 6:.0f}")


if __name__ == "__main__":
    main()
