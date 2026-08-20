#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace hadamard {

enum class DataType { kFloat16, kBFloat16 };
enum class QuantType { kNone, kFp8E4M3, kInt8, kInt4 };

struct Shape {
  int batch;
  int sequence;
  int heads;
  int head_dim;

  std::size_t rows() const {
    return static_cast<std::size_t>(batch) * sequence * heads;
  }
  std::size_t elements() const { return rows() * head_dim; }
};

// All launches are asynchronous on `stream`. The transform is normalized by
// 1/sqrt(head_dim), so it is orthonormal. sign_seed == 0 disables the optional
// deterministic Rademacher diagonal; non-zero computes H * D * x.
cudaError_t launch_fast(const void* input, void* output, std::size_t rows,
                        int head_dim, DataType dtype, std::uint32_t sign_seed,
                        cudaStream_t stream);

cudaError_t launch_baseline(const void* input, void* output, std::size_t rows,
                            int head_dim, DataType dtype,
                            std::uint32_t sign_seed, cudaStream_t stream);

// FP8 uses E4M3 with a row scale (finite max 448). INT4 is signed two's-
// complement packed as [low nibble = dimension 2j, high nibble = dimension
// 2j+1]. `scales` contains one FP32 scale per row.
cudaError_t launch_fused_quant(const void* input, void* quantized,
                               float* scales, std::size_t rows, int head_dim,
                               DataType dtype, QuantType quant,
                               std::uint32_t sign_seed, cudaStream_t stream);

// Standalone row-wise quantizer used to verify the fused path against the
// explicit transform-then-quantize composition.
cudaError_t launch_quantize(const void* transformed, void* quantized,
                            float* scales, std::size_t rows, int head_dim,
                            DataType dtype, QuantType quant,
                            cudaStream_t stream);

const char* dtype_name(DataType dtype);
const char* quant_name(QuantType quant);

}  // namespace hadamard
