#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash scripts/run_ManiDF.sh [all|physionet|ushcn|mimic|activity] [MODEL]"
    echo "Models: ManiDF, ManiDF_wo_Step, ManiDF_wo_Var, ManiDF_wo_Step_wo_Var"
    echo 'Overrides: SEEDS="1 2 3 4 5" EPOCHS=200 PATIENCE=20 GPU=0'
    echo 'DATA_ROOT sets the directory containing the four dataset folders (default: ../data).'
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if (( $# > 2 )); then
    usage >&2
    exit 2
fi

case ${1:-all} in
    all) datasets=(physionet ushcn mimic activity) ;;
    physionet|ushcn|mimic|activity) datasets=("$1") ;;
    *) usage >&2; exit 2 ;;
esac
model=${2:-ManiDF}
case $model in
    ManiDF|ManiDF_wo_Step|ManiDF_wo_Var|ManiDF_wo_Step_wo_Var) ;;
    *) usage >&2; exit 2 ;;
esac

seed_list=${SEEDS:-1 2 3 4 5}
if ! [[ $seed_list =~ ^[[:blank:]]*[0-9]+([[:blank:]]+[0-9]+)*[[:blank:]]*$ ]]; then
    echo 'SEEDS must contain one or more space-separated nonnegative integers.' >&2
    exit 2
fi
read -r -a seeds <<< "$seed_list"
epochs=${EPOCHS:-200}
patience=${PATIENCE:-20}
if ! [[ $epochs =~ ^[1-9][0-9]*$ && $patience =~ ^[1-9][0-9]*$ ]]; then
    echo 'EPOCHS and PATIENCE must be positive integers.' >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
for dataset in "${datasets[@]}"; do
    history=24
    patch_size=8
    hid_dim=64
    lr=1e-3
    case $dataset in
        ushcn) patch_size=24 ;;
        mimic) lr=5e-3 ;;
        activity)
            history=3000
            patch_size=300
            hid_dim=32
            lr=5e-3
            ;;
    esac

    for seed in "${seeds[@]}"; do
        python run.py \
            --dataset "$dataset" --model "$model" --seed "$seed" --gpu "${GPU:-0}" \
            --data-root "${DATA_ROOT:-../data}" \
            --epoch "$epochs" --patience "$patience" --history "$history" \
            --patch_size "$patch_size" --stride "$patch_size" --hid_dim "$hid_dim" \
            --batch_size 32 --lr "$lr" --nhead 1 --tf_layer 1 --nlayer 1 \
            --te_dim 10 --node_dim 10 --outlayer Linear --state def
    done
done
