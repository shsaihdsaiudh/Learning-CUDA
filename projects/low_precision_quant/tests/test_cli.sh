#!/usr/bin/env bash
set -euo pipefail

bench=$1
source_dir=$2
test_dir=${3:-"$PWD/low_precision_cli_test"}

python3 "$source_dir/tests/generate_inputs.py" --output "$test_dir/fixtures" \
  --rows 17 --cols 19

"$bench" --self-test
"$bench" --input "$test_dir/fixtures/small_fp16.bin" \
  --config "$test_dir/fixtures/mxfp8_bf16.toml" \
  --output-dir "$test_dir/mxfp8" --warmup 1 --iters 2
python3 "$source_dir/tests/validate_outputs.py" --run-dir "$test_dir/mxfp8" \
  --elements 35 --format mxfp8 --output-bytes 2

"$bench" --input "$test_dir/fixtures/small_fp16.bin" \
  --config "$test_dir/fixtures/nvfp4_fp16.toml" \
  --output-dir "$test_dir/nvfp4" --warmup 1 --iters 2
python3 "$source_dir/tests/validate_outputs.py" --run-dir "$test_dir/nvfp4" \
  --elements 35 --format nvfp4 --output-bytes 2
