#!/usr/bin/env bash
# Reruns every SA3 result we have from the Mac (outputs/mlx) on Delta with the torch backend, into outputs/cuda
# with the same experiment names, clip lists, seeds and settings (taken from each run's settings.json).
# B0 and B1 don't use SA3, so they aren't rerun: copy them from outputs/mlx/jamendo (see the README).
# The methods of one experiment run one after another, since they share its inputs/ folder. Experiments run
# side by side.
#
# Run from the repo root on a Delta login node, with your env active, once check_cuda.py passes:
#   scripts/replicate_cuda.sh                  submit everything
#   scripts/replicate_cuda.sh val val-prompt   only these experiments
# Job logs go to outputs/cuda/logs/<experiment>-<method>-<job id>.out. Check them with `squeue -u $USER`.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p outputs/cuda/logs

ONLY=" $* "

want() { [[ "$ONLY" == "  " || "$ONLY" == *" $1 "* ]]; }

submit() {   # submit <experiment> <method> <hours> <script> <args...>
    local exp=$1 method=$2 hours=$3
    shift 3
    local last="LAST_${exp//[^a-zA-Z0-9]/_}"   # the experiment's previous job, so its methods run in order
    local after=""
    [[ -n "${!last:-}" ]] && after="--dependency=afterany:${!last}"
    local job
    job=$(sbatch --parsable $after --job-name="$exp-$method" --time="$hours:00:00" \
        --output="outputs/cuda/logs/%x-%j.out" scripts/delta_job.sbatch "$@" --backend torch --out "outputs/cuda/$exp")
    printf -v "$last" '%s' "$job"
    echo "$exp/$method: job $job"
}

LOUD="--xi 0.03 --delta-db 6"
KEY="--key --kappa 0.1 --key-schedule step --key-low-hz 100"
LATE="--key-steps 4 5 6 --key-xi 0.1"
ALL=configs/jamendo_clips.csv
VAL=configs/jamendo_val_clips.csv
VAL8=configs/jamendo_val8_clips.csv

if want jamendo; then
    submit jamendo B2 2 scripts/run_b2.py $ALL --seeds 0 1 2
    submit jamendo A0 2 scripts/run_a0.py $ALL --seeds 0 1 2
    submit jamendo B2+loud 6 scripts/run_stage1.py $ALL --seeds 0 1 2 $LOUD
    submit jamendo B2+loud+key 8 scripts/run_stage1.py $ALL --seeds 0 1 2 $LOUD $KEY --key-weight 1.0 --key-smooth $LATE
fi
if want val; then
    submit val B2 1 scripts/run_b2.py $VAL
    submit val B2+loud 1 scripts/run_stage1.py $VAL $LOUD
fi
if want val-prompt; then
    submit val-prompt B2+loud 1 scripts/run_stage1.py configs/jamendo_val8_prompt_clips.csv $LOUD
fi
if want val-key-w0.003; then
    submit val-key-w0.003 B2+loud+key 2 scripts/run_stage1.py $VAL $LOUD $KEY --key-weight 0.003
fi
if want val-key-w0.03; then
    submit val-key-w0.03 B2+loud+key 2 scripts/run_stage1.py $VAL $LOUD $KEY --key-weight 0.03
fi
if want val-key-late; then
    submit val-key-late B2+loud+key 1 scripts/run_stage1.py $VAL8 $LOUD $KEY --key-weight 1.0 $LATE
fi
if want val-key-late-smooth; then
    submit val-key-late-smooth B2+loud+key 1 scripts/run_stage1.py $VAL8 $LOUD $KEY --key-weight 1.0 --key-smooth $LATE
fi
if want val-key-late-smooth-b; then
    submit val-key-late-smooth-b B2+loud+key 1 scripts/run_stage1.py configs/jamendo_val8b_clips.csv $LOUD $KEY \
        --key-weight 1.0 --key-smooth $LATE
fi
