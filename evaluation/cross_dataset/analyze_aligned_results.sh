#!/bin/bash

set -euo pipefail

RUN="${1:?Missing experiment directory}"
DATASET="${2:?Missing dataset}"
MODE="${3:?Missing experiment mode}"

TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$MODE" in
    baseline)
        CONFIGS=(baseline)
        ;;
    ablation)
        CONFIGS=(A B C D)
        ;;
    *)
        echo "Invalid experiment mode: $MODE"
        exit 1
        ;;
esac

python "$TOOLS/evaluate_aligned_results.py" \
    --input "$RUN/predictions.jsonl" \
    --dataset-file "$DATASET" \
    --configs "${CONFIGS[@]}" \
    --output "$RUN/metrics.csv"

python "$TOOLS/statistical_analysis.py" \
    --input "$RUN/metrics_individual.csv" \
    --output "$RUN/bootstrap.csv"

python "$TOOLS/analyze_aligned_pipeline.py" \
    --input "$RUN/predictions.jsonl" \
    --output "$RUN/pipeline_metrics.csv"

if [ "$MODE" = "ablation" ]; then

    python "$TOOLS/analyze_aligned_ablation.py" \
        --input "$RUN/metrics_individual.csv" \
        --output "$RUN/ablation_bootstrap.csv"

fi

echo "All aligned analyses completed successfully."
