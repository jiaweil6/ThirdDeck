# DITTO with loudness upweighted (key weight 0.1) on one shard, plus B2 and B2+loud+key on the same GPU so the
# folder pairs on its own. Key chroma from 100 Hz everywhere. Each method is its own process.
#   python scripts/ditto_lw_shard.py configs/shards/jamendo_clips_b0.csv outputs/cuda/ditto-lw-b0 0 1 2
import subprocess
import sys

clips, out, seeds = sys.argv[1], sys.argv[2], sys.argv[3:] or ["0"]
common = [clips, "--seeds", *seeds, "--out", out]
key = ["--key", "--key-smooth", "--key-steps", "4", "5", "6", "--key-xi", "0.1", "--key-low-hz", "100"]
commands = [["scripts/run_b2.py", *common, "--backend", "torch"],
            ["scripts/run_stage1.py", *common, "--backend", "torch", *key],
            ["scripts/run_ditto.py", *common, "--key-low-hz", "100", "--key-weight", "0.1"]]
failed = []
for cmd in commands:
    print(">>>", " ".join(cmd), flush=True)
    code = subprocess.run([sys.executable, "-u", *cmd]).returncode
    print("exit", code, flush=True)
    if code:
        failed.append(cmd[0])
print("failed:", failed or "none", flush=True)
sys.exit(1 if failed else 0)
