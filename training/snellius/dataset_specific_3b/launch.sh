#!/usr/bin/env bash
set -euo pipefail
args=()
if [[ "$RESUME_FLAG" == 1 ]]; then args+=(--resume); fi
exec "$VENV/bin/python" -u -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=4 --node-rank=0 \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --max-restarts=0 \
  training/snellius/dataset_specific_3b/train.py --config "$CONFIG" --output "$RUN_DIR" \
  --deadline "$JOB_DEADLINE" "${args[@]}"
