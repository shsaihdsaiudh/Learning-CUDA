#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lpq {

enum class Format : std::uint32_t { kMxfp8 = 1, kNvfp4 = 2 };
enum class InputType : std::uint32_t { kFp16 = 1, kFp32 = 2 };
enum class OutputType : std::uint32_t { kFp16 = 1, kBf16 = 2, kFp32 = 3 };
enum class ScaleMode : std::uint32_t { kTensor = 1, kBlock = 2 };
enum class Rounding : std::uint32_t { kNearest = 1, kStochastic = 2 };

struct QuantConfig {
  Format format = Format::kMxfp8;
  ScaleMode scale_mode = ScaleMode::kBlock;
  Rounding rounding = Rounding::kNearest;
  int block_size = 32;
  std::uint64_t stochastic_seed = 2026;
};

// Number of bytes occupied by the actual low-precision values. NVFP4 uses
// ceil(n/2) bytes, with element 2*i in the low nibble and 2*i+1 in the high.
std::size_t packed_bytes(std::size_t num_elements, Format format);
std::size_t scale_count(std::size_t num_elements, const QuantConfig& config);
std::size_t output_type_size(OutputType type);

// scratch_amax is one device float used by tensor-wide reductions. The scale
// array contains raw E8M0 bytes for MXFP8 or raw E4M3 bytes for NVFP4.
// global_scale is written as 1 for MXFP8 and as the second-level FP32 scale for
// NVFP4. All functions enqueue work on stream and do not synchronize.
cudaError_t launch_quantize(const void* input, InputType input_type,
                            std::uint8_t* packed, std::uint8_t* scales,
                            float* global_scale, float* scratch_amax,
                            std::size_t num_elements,
                            const QuantConfig& config, cudaStream_t stream);

cudaError_t launch_dequantize(const std::uint8_t* packed,
                              const std::uint8_t* scales,
                              const float* global_scale, void* output,
                              OutputType output_type,
                              std::size_t num_elements,
                              const QuantConfig& config,
                              cudaStream_t stream);

// Host/device format helpers are exposed for exact-format tests and file
// inspection tools. NaN encodings are decoded as NaN; quantizers saturate
// finite overflow to the largest finite value.
__host__ __device__ float decode_e4m3(std::uint8_t bits);
__host__ __device__ float decode_e8m0(std::uint8_t bits);
__host__ __device__ float decode_e2m1(std::uint8_t bits);

}  // namespace lpq
