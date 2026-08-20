#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bench=${BENCH_BIN:-"$project_dir/build/hadamard_bench"}
log=${1:-"$project_dir/results/performance.csv"}

mkdir -p "$(dirname "$log")"
: > "$log"

for dtype in fp16 bf16; do
  for dim in 64 128 256; do
    for quant in fp8 int4; do
      "$bench" --batch 4 --seq 128 --heads 32 --dim "$dim" \
        --dtype "$dtype" --quant "$quant" --warmup 50 --iters 500 --csv "$log"
    done
  done
done

echo "Performance log written to $log"
