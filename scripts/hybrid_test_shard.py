# Hybrid on the test clips: start from the B0 time-stretched crossfade at low noise, with and without guidance,
# plus DITTO from the same start. B2 and Stage 1 at 0.85 from the plain crossfade are the paired references.
#   python scripts/hybrid_test_shard.py configs/shards/jamendo_clips_b0.csv outputs/cuda/hybrid-b0 outputs/b0/jamendo/B0 0 1 2
import subprocess
import sys

clips, out, b0 = sys.argv[1], sys.argv[2], sys.argv[3]
seeds = sys.argv[4:] or ["0"]
common = [clips, "--seeds", *seeds, "--out", out]
key = ["--key", "--key-smooth", "--key-steps", "4", "5", "6", "--key-xi", "0.1", "--key-low-hz", "100"]
b2 = ["scripts/run_b2.py", *common, "--backend", "torch"]
s1 = ["scripts/run_stage1.py", *common, "--backend", "torch", *key]
ditto = ["scripts/run_ditto.py", *common, "--key-low-hz", "100", "--key-weight", "0.1"]
start = lambda sigma: ["--init", b0, "--sigma", sigma]
commands = [b2, s1, [*b2, *start("0.3")], [*s1, *start("0.3")], [*s1, *start("0.4")], [*ditto, *start("0.3")]]
failed = []
for cmd in commands:
    print(">>>", " ".join(cmd), flush=True)
    code = subprocess.run([sys.executable, "-u", *cmd]).returncode
    print("exit", code, flush=True)
    if code:
        failed.append(" ".join(cmd[:1] + cmd[-4:]))
print("failed:", failed or "none", flush=True)
sys.exit(1 if failed else 0)
