# Queues jobs on the deployed Modal app, so they keep running if this Mac loses its connection
# (a DNS blip killed `modal run --detach` clients that were still waiting for a GPU).
# Deploy once after changing code, then spawn one job per line of a file (same args as modal_app.py):
#   MODAL_GPU=L4 modal deploy scripts/modal_app.py
#   python scripts/modal_spawn.py jobs.txt
# Calls wait server-side for a free GPU (10 at a time on our plan). Watch them at modal.com or with
# `modal app logs thirddeck`.

import sys

import modal

run = modal.Function.from_name("thirddeck", "run")
lines = [line.strip() for line in open(sys.argv[1]) if line.strip() and not line.startswith("#")]
for line in lines:
    call = run.spawn(line)
    print(call.object_id, line)
