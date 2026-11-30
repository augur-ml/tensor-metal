#!/bin/sh
set -eu

bench_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tensor_metal_dir=$(CDPATH= cd -- "$bench_dir/../.." && pwd)
blas_dir=$(CDPATH= cd -- "${1:-$tensor_metal_dir/../blas}" && pwd)
workspace=$(mktemp -d "${TMPDIR:-/tmp}/metal-resident-bench.XXXXXX")
trap 'rm -rf "$workspace"' EXIT

mkdir "$workspace/bench"
ln -s "$bench_dir/minilm_matmul.march" "$workspace/bench/minilm_matmul.march"
ln -s "$tensor_metal_dir" "$workspace/tensor_metal"
ln -s "$blas_dir" "$workspace/blas"
cat > "$workspace/forge.toml" <<'EOF'
[package]
name = "metal_resident_bench"
version = "0.1.0"
type = "lib"

[deps]
blas = { path = "blas", grant = ["IO.Foreign"] }
tensor_metal = { path = "tensor_metal", grant = ["IO.Foreign"] }

[ffi]
dependencies = ["blas", "tensor_metal"]
EOF

cd "$workspace"
VECLIB_MAXIMUM_THREADS=1 forge bench minilm_matmul
