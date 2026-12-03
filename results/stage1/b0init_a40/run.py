# B2 started from B0 (tempo-matched, beat-aligned crossfade) instead of the plain crossfade, then plain B2 on the same GPU
import subprocess, sys
base = [sys.executable, "-u", "scripts/run_b2.py", "configs/jamendo_clips.csv", "--backend", "torch",
        "--seeds", "0", "1", "2", "--out", "outputs/cuda/b0init"]
for cmd in [base + ["--init", "outputs/mlx/jamendo/B0"], base]:
    print(">>>", " ".join(cmd[2:]), flush=True)
    print("exit", subprocess.run(cmd).returncode, flush=True)
