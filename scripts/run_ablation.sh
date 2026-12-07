#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h || $# -gt 1 ]]; then
    echo 'Usage: bash scripts/run_ablation.sh [all|physionet|ushcn|mimic|activity]'
    echo 'Runs all three ablations with the same SEEDS, EPOCHS, PATIENCE, GPU and DATA_ROOT overrides as run_ManiDF.sh.'
    if (( $# > 1 )); then exit 2; fi
    exit 0
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
for model in ManiDF_wo_Step ManiDF_wo_Var ManiDF_wo_Step_wo_Var; do
    bash scripts/run_ManiDF.sh "${1:-all}" "$model"
done
