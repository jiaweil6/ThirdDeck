# DITTO on the 40 test clips x 3 seeds, one GPU job per half, each with its own B2 and Stage 1 rows so its folder
# pairs on its own. Key chroma from 100 Hz everywhere (the laptop setting). Reruns skip finished wavs.
#   sbatch --time=06:00:00 scripts/dtai_job.sbatch scripts/ditto_test_job.py a
#   a: B2, B2+loud+key, DITTO+loud+key            -> outputs/cuda/ditto-test-a
#   b: B2, B2+loud+key, B2+loud+key+beat, DITTO+loud+key+beat -> outputs/cuda/ditto-test-b

import subprocess
import sys

half = sys.argv[1]
out = f"outputs/cuda/ditto-test-{half}"
common = ["configs/jamendo_clips.csv", "--seeds", "0", "1", "2", "--out", out]
key = ["--key", "--key-smooth", "--key-steps", "4", "5", "6", "--key-xi", "0.1", "--key-low-hz", "100"]
beat = ["--beat", "--beat-xi", "0.3", "--beat-steps", "4", "5", "6"]
commands = [["scripts/run_b2.py", *common, "--backend", "torch"],
            ["scripts/run_stage1.py", *common, "--backend", "torch", *key]]
if half == "a":
    commands.append(["scripts/run_ditto.py", *common, "--key-low-hz", "100"])
else:
    commands += [["scripts/run_ditto.py", *common, "--key-low-hz", "100", "--beat"],
                 ["scripts/run_stage1.py", *common, "--backend", "torch", *key, *beat]]
for cmd in commands:
    print(">>>", " ".join(cmd), flush=True)
    print("exit", subprocess.run([sys.executable, "-u", *cmd]).returncode, flush=True)
