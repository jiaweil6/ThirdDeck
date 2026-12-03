# DITTO validation on one shard (one val pair, both cue modes), seed 0, all on one GPU so every method shares
# the backend and the compiled attention: B2, B2+loud+key and B2+loud+key+beat at the test-set settings
# (but key chroma from 100 Hz for all), then DITTO with loudness + key, and with the beat loss too.
# Each method is its own process, so one failing (say out of memory) doesn't stop the rest.
#   python scripts/ditto_val_shard.py configs/shards/val_pair_0.csv outputs/cuda/val-ditto-p0

import subprocess
import sys

clips, out = sys.argv[1], sys.argv[2]
common = [clips, "--seeds", "0", "--out", out]
key = ["--key", "--key-smooth", "--key-steps", "4", "5", "6", "--key-xi", "0.1", "--key-low-hz", "100"]
beat = ["--beat", "--beat-xi", "0.3", "--beat-steps", "4", "5", "6"]
commands = [
    ["scripts/run_b2.py", *common, "--backend", "torch"],
    ["scripts/run_stage1.py", *common, "--backend", "torch", *key],
    ["scripts/run_ditto.py", *common, "--key-low-hz", "100"],
    ["scripts/run_ditto.py", *common, "--key-low-hz", "100", "--beat"],
    ["scripts/run_stage1.py", *common, "--backend", "torch", *key, *beat],
]
failed = []
for cmd in commands:
    print(">>>", " ".join(cmd), flush=True)
    code = subprocess.run([sys.executable, "-u", *cmd]).returncode
    print("exit", code, flush=True)
    if code:
        failed.append(cmd[0] + (" --beat" if "--beat" in cmd else ""))
print("failed:", failed or "none", flush=True)
