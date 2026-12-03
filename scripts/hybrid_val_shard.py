# Hybrid validation on one shard, seed 0: start SA3 from the B0 time-stretched crossfade at lower noise levels,
# without guidance (B2) and with loudness + key guidance (Stage 1). B2 and Stage 1 at 0.85 from the plain crossfade
# are the references; the 0.4 runs from the plain crossfade separate "B0 start" from "less noise".
#   python scripts/hybrid_val_shard.py configs/shards/val_pair_0.csv outputs/cuda/val-hybrid-p0 outputs/b0/val/B0
import subprocess
import sys

clips, out, b0 = sys.argv[1], sys.argv[2], sys.argv[3]
seeds = sys.argv[4:] or ["0"]
common = [clips, "--seeds", *seeds, "--out", out]
key = ["--key", "--key-smooth", "--key-steps", "4", "5", "6", "--key-xi", "0.1", "--key-low-hz", "100"]
b2 = ["scripts/run_b2.py", *common, "--backend", "torch"]
s1 = ["scripts/run_stage1.py", *common, "--backend", "torch", *key]
commands = [b2, s1, [*b2, "--sigma", "0.4"], [*s1, "--sigma", "0.4"]]
for sigma in ["0.85", "0.7", "0.55", "0.4", "0.3", "0.2"]:
    commands += [[*b2, "--init", b0, "--sigma", sigma], [*s1, "--init", b0, "--sigma", sigma]]
failed = []
for cmd in commands:
    print(">>>", " ".join(cmd), flush=True)
    code = subprocess.run([sys.executable, "-u", *cmd]).returncode
    print("exit", code, flush=True)
    if code:
        failed.append(" ".join(cmd[-4:]))
print("failed:", failed or "none", flush=True)
sys.exit(1 if failed else 0)
