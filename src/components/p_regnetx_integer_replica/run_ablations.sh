#!/usr/bin/env bash
# The ablations of README.md, each a single-GPU job, queued on two GPUs: the width of the latent with weight
# standardization (256, 128, 64) and the normalization at width 256 (weight standardization, DyT per convolution,
# DyT per block). Every run has the same batch, steps, seed and data.
#
#   run_ablations.sh <data root> <output root> [steps, default 1500]
#
# Writes <output root>/<run>/{log.jsonl,stdout.log,checkpoint.pt,config.json}; summarize_ablations.py tabulates them.
# A run whose checkpoint exists is skipped. Stops a queue at its first failure and reports it.
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "usage: $0 <data root> <output root> [steps]" >&2
    exit 2
fi
data=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
steps=${3:-1500}
here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-$here/../../../.venv/bin/python}
export CUDA_LAUNCH_BLOCKING=0

run() {  # run <gpu> <name> <norm> <width>
    local gpu=$1 name=$2 norm=$3 width=$4
    if [ -f "$out/$name/checkpoint.pt" ] && grep -q "\"step\": $steps" "$out/$name/log.jsonl"; then
        echo "skip $name"
        return 0
    fi
    rm -rf "$out/$name"
    mkdir -p "$out/$name"
    echo "start $name on GPU $gpu"
    (cd "$here" && "$python" pretrain.py --data "$data" --out "$out/$name" --gpu "$gpu" --norm "$norm" --width "$width" \
        --batch 6 --steps "$steps" --eval-every $((steps / 10))) > "$out/$name/stdout.log" 2>&1 \
        || { echo "FAILED $name, see $out/$name/stdout.log" >&2; return 1; }
    echo "done $name"
}

(run 0 nf_d256 nf 256 && run 0 nf_d64 nf 64 && run 0 dyt_block_d256 dyt_block 256) &
first=$!
(run 1 nf_d128 nf 128 && run 1 dyt_conv_d256 dyt_conv 256) &
second=$!
status=0
wait $first || status=1
wait $second || status=1
exit $status
