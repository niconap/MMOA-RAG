#!/usr/bin/env bash
set -euo pipefail
cd "$PROJECT"
exec "$VENV/bin/python" -u -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=4 --node-rank=0 \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  --max-restarts=0 tools/retrieval_fast_resume/resume.py \
  --config tools/snellius_3b_multinode/config.json \
  --output "$RUN_DIR" --deadline "$JOB_DEADLINE" --resume
