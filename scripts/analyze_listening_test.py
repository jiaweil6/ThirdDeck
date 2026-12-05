# Scores the poster-session listening test from the Qualtrics CSV export, from the repo root:
#   .venv/bin/python scripts/analyze_listening_test.py responses.csv
# Export with "Use choice text". Question names: the survey's tNN_preference / tNN_reasons / listening_device, or
# BRIEF.md's tNN / tNN_why / device. The answer key from make_listening_test.py turns A/B into methods.
# For each comparison: how often the final method wins (Can't tell counts half), a 95% interval from a bootstrap
# over listeners, and an exact binomial test on the A/B answers; then the same split by device and by song pair.
# Writes results/listening_test/summary.csv.
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parent.parent
KEY = REPO / "outputs/listening_test/do_not_upload/answer_key.csv"
OUT = REPO / "results/listening_test"
# the survey's reason choices; Qualtrics joins picks with commas and one choice has a comma, so match whole choices
REASONS = ("The drums stay in time", "Nothing sounds out of tune", "No awkward quiet gap",
           "Sounds like real music, no glitches", "Smoother change from one song to the next",
           "Something else (tell us below)")


def reasons(cell):
    """The reason choices in one export cell: known choices first, then any comma-separated rest."""
    found = [c for c in REASONS if c in cell]
    for c in found:
        cell = cell.replace(c, "")
    return found + [w.strip() for w in cell.split(",") if w.strip()]


def read_export(path):
    """Responses as dicts, without previews and test runs. Qualtrics puts 2 or 3 header rows above the answers."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    names = rows[0]
    body = rows[3:] if len(rows) > 2 and rows[2] and rows[2][0].startswith("{") else rows[2:]
    responses = [dict(zip(names, r)) for r in body]
    real = [r for r in responses if r.get("DistributionChannel", "") not in ("preview", "test")]
    return names, real, len(responses) - len(real)


def judgements(responses, key):
    """One row per answered trial; outcome is 1 if the final method won, 0 if it lost, 0.5 for Can't tell."""
    out = []
    for listener, r in enumerate(responses):
        for trial, k in key.items():
            ans = (r.get(trial) or r.get(f"{trial}_preference") or "").strip()
            if not ans:
                continue  # the randomizer didn't show this trial
            if ans in ("A", "B"):
                outcome = float(k[f"method_{ans.lower()}"] == "final")
            elif "tell" in ans.lower():
                outcome = 0.5
            else:
                sys.exit(f"{trial}: unexpected answer {ans!r}; export with 'Use choice text'")
            cells = [v for c, v in r.items()
                     if c.startswith((f"{trial}_why", f"{trial}_reasons")) and not c.endswith("TEXT") and v.strip()]
            why = [w for v in cells for w in reasons(v)]
            out.append({"listener": listener, "trial": trial, "comparison": k["comparison"], "clip_id": k["clip_id"],
                        "device": (r.get("device") or r.get("listening_device") or "").strip() or "not given",
                        "outcome": outcome, "why": why})
    return out


def summarize(js, rng, n_boot=10_000):
    """Final's win rate over the judgements js, with a 95% interval from resampling whole listeners."""
    listeners = sorted({j["listener"] for j in js})
    row = {l: i for i, l in enumerate(listeners)}
    counts = np.zeros((len(listeners), 3))  # per listener: final wins, final losses, can't tell
    for j in js:
        counts[row[j["listener"]], {1.0: 0, 0.0: 1, 0.5: 2}[j["outcome"]]] += 1
    w, l, t = counts.sum(0)
    boot = counts[rng.integers(0, len(listeners), (n_boot, len(listeners)))].sum(1)
    lo, hi = np.percentile((boot[:, 0] + boot[:, 2] / 2) / boot.sum(1), [2.5, 97.5])
    return {"listeners": len(listeners), "n": int(w + l + t), "final_wins": int(w), "final_losses": int(l),
            "cant_tell": int(t), "win_rate": round((w + t / 2) / (w + l + t), 3), "ci_lo": round(lo, 3),
            "ci_hi": round(hi, 3), "p_binomial": f"{binomtest(int(w), int(w + l)).pvalue:.2g}" if w + l else ""}


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: analyze_listening_test.py <qualtrics export.csv>")
    with open(KEY, newline="") as f:
        key = {r["trial"]: r for r in csv.DictReader(f)}
    assert all("final" in (k["method_a"], k["method_b"]) for k in key.values()), "every trial includes final"
    names, responses, skipped = read_export(sys.argv[1])
    missing = [t for t in key if t not in names and f"{t}_preference" not in names]
    if missing:
        sys.exit(f"export has no column for {', '.join(missing)} (expected tNN or tNN_preference). "
                 f"Columns found: {', '.join(names)}")
    js = judgements(responses, key)
    print(f"{len(responses)} responses ({skipped} previews/tests skipped), {len(js)} judgements")

    rows = []
    for comp in sorted({k["comparison"] for k in key.values()}):
        mine = [j for j in js if j["comparison"] == comp]
        groups = [("all", "all", mine)]
        groups += [("device", d, [j for j in mine if j["device"] == d]) for d in sorted({j["device"] for j in mine})]
        groups += [("pair", c, [j for j in mine if j["clip_id"] == c]) for c in sorted({j["clip_id"] for j in mine})]
        for split, value, g in groups:
            rows.append({"comparison": comp, "split": split, "value": value, **summarize(g, np.random.default_rng(0))})

    print(f"\n{'comparison':<13} {'split':<7} {'value':<30} {'lis':>4} {'n':>4} {'win':>4} {'lose':>5} {'tie':>4}"
          f"  {'final win rate [95% CI]':<24} {'p':>7}")
    for r in rows:
        print(f"{r['comparison']:<13} {r['split']:<7} {r['value']:<30} {r['listeners']:>4} {r['n']:>4} "
              f"{r['final_wins']:>4} {r['final_losses']:>5} {r['cant_tell']:>4}  {r['win_rate']:.2f} "
              f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]{'':<9} {r['p_binomial']:>7}")

    # Bradley-Terry with final in every trial has a closed form: each method's strength vs final is the log-odds
    # of beating it, so B0 vs B2 is only an indirect comparison through final
    bt = {r["comparison"][len("final_vs_"):]: np.log((1 - r["win_rate"]) / r["win_rate"])
          for r in rows if r["split"] == "all" and 0 < r["win_rate"] < 1}
    print("\nBradley-Terry strength (final = 0): " + ", ".join(f"{m} {s:+.2f}" for m, s in bt.items()))

    print("\nWhat made it better (A/B answers only):")
    for comp in sorted({j["comparison"] for j in js}):
        for won, label in ((1.0, "final won"), (0.0, "final lost")):
            c = Counter(w for j in js if j["comparison"] == comp and j["outcome"] == won for w in j["why"])
            print(f"  {comp}, {label}: " + (", ".join(f"{w} {n}" for w, n in c.most_common()) or "none"))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT.relative_to(REPO) / 'summary.csv'}")


if __name__ == "__main__":
    main()
