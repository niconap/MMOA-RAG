#!/usr/bin/env bash
set -euo pipefail
: "${PROJECT:?Set PROJECT to the shared MMOA-RAG directory}"
: "${VENV:?Set VENV to the shared Python virtual environment}"
: "${RUN_DIR:?}"
: "${JOB_DEADLINE:?}"
cd "$PROJECT"
args=(--config tools/snellius_3b_multinode/config.json --output "$RUN_DIR" --deadline "$JOB_DEADLINE")
if [ "${RESUME_RUN:-0}" = 1 ]; then args+=(--resume); fi
exec "$VENV/bin/python" -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=4 --node-rank="$SLURM_NODEID" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  --max-restarts=0 tools/snellius_3b_multinode/train.py "${args[@]}"
