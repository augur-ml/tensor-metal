# Tensor Metal

Tensor Metal is an optional Forge library for FP32 matrix multiplication on
Apple GPUs. In compiled March, it supports host FP32 arrays and resident
Metal matrices. Multiplication uses `MPSMatrixMultiplication` through
blocking FFI calls.

Add the library and opt in to its native binding in the consuming project's
manifest:

```toml
[deps]
tensor_metal = { git = "https://github.com/march-language/tensor_metal.git", tag = "v0.1.0", grant = ["IO.Foreign"] }

[ffi]
dependencies = ["tensor_metal"]
```

Forge selects the Apple frameworks on macOS. On Linux, `available()` returns
`false` and the arithmetic calls return an unavailable error. The CPU BLAS
library and model library build independently.

Use `matmul_f32` or `matmul_transposed_rhs_f32` for host arrays. These calls
stage the inputs in shared Metal buffers and copy the result to a March
array. Use `upload_f32`, `matmul` or `matmul_transposed_rhs`, and
`download_f32` to keep a matrix in a Metal buffer across operations.
`shape` returns the matrix dimensions. A resident output can feed another
operation, and weights can be shared across calls.
Resident uploads require positive 32-bit dimensions and storage with exactly
`rows * cols` FP32 values. `TensorMetal.resident_extent_bounds` proves that
the element count is positive and fits in a March `Int`. The Metal device
checks its buffer size limit when it allocates the storage.

`matmul_many_transposed_rhs` computes independent projections from one
resident input in a single Metal submission. It returns the resulting
matrices in weight order and completes the command before returning.

On an Apple M3 Max, two warm runs of a release build measured these approximate
times per call, including data transfers:

| Shape (m × k × n) | Metal | Accelerate |
| --- | ---: | ---: |
| 1 × 384 × 384 | 278–303 µs | 8–9 µs |
| 128 × 384 × 1536 | 613–620 µs | 127–133 µs |
| 256 × 384 × 1536 | 860–867 µs | 153–160 µs |
| 32 × 896 × 4864 | 1,850–1,883 µs | 217–233 µs |

For the `128 × 384 × 1536` projection, a separate transposed-weight benchmark
measured 173 µs with Accelerate, 705 µs with host-array Metal, 397 µs with
resident Metal inputs and outputs, and 519 µs with resident weights plus
activation transfers. Each call submits and waits for its own command.

Run the resident benchmark with Forge's native dependency support and a
sibling `blas` checkout:

```sh
bench/resident/run.sh
```

```sh
forge test
```

[Apple MPS matrix multiplication](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication)
