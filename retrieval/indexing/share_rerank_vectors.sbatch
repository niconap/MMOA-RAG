#!/usr/bin/env bash
#SBATCH --job-name=share-rerank-vectors
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=02:00:00
#SBATCH --output=logs/share-rerank-vectors-%j.out

set -euo pipefail

# Use the resolved scratch path to avoid traversing the project data symlink.
cd /gpfs/scratch1/shared/scur0937/MMOA-RAG-data

# Allow SSH to prompt when the job has an interactive terminal.
ssh_batch_mode=yes
if [[ -t 0 ]]; then
    ssh_batch_mode=no
fi

# Keep interrupted copies in a separate directory so reruns can resume them.
rsync -aR --mkpath --partial-dir=.rsync-partial --info=progress2 \
    -e "ssh -o BatchMode=$ssh_batch_mode -o ConnectTimeout=30" \
    ./wikipedia/rerank_vectors/metadata.json \
    ./wikipedia/rerank_vectors/vectors.npy \
    scur0946@snellius.surf.nl:whole/data/
