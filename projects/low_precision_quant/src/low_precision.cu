#include "low_precision.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace lpq {
namespace {

constexpr float kE4m3Max = 448.0f;
constexpr float kE2m1Max = 6.0f;
constexpr int kThreads = 256;

__host__ __device__ inline float abs_value(float value) {
  return value < 0.0f ? -value : value;
}

__host__ __device__ inline float power_of_two(int exponent) {
#ifdef __CUDA_ARCH__
  return ldexpf(1.0f, exponent);
#else
  return std::ldexp(1.0f, exponent);
#endif
}

__host__ __device__ inline bool value_is_nan(float value) {
#ifdef __CUDA_ARCH__
  return isnan(value);
#else
  return std::isnan(value);
#endif
}

__host__ __device__ inline bool value_is_finite(float value) {
#ifdef __CUDA_ARCH__
  return isfinite(value);
#else
  return std::isfinite(value);
#endif
}

__host__ __device__ inline float quiet_nan() {
  union {
    std::uint32_t bits;
    float value;
  } result{0x7fc00000U};
  return result.value;
}

__host__ __device__ float decode_positive_e4m3(std::uint8_t code) {
  const int exponent = (code >> 3) & 0x0f;
  const int mantissa = code & 0x07;
  if (exponent == 0) {
    return static_cast<float>(mantissa) * power_of_two(-9);
  }
  return (1.0f + static_cast<float>(mantissa) * 0.125f) *
         power_of_two(exponent - 7);
}

__device__ inline std::uint32_t mix_bits(std::uint64_t seed,
                                         std::uint64_t index) {
  std::uint64_t z = seed + index * 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return static_cast<std::uint32_t>((z ^ (z >> 31)) >> 32);
}

__device__ inline float uniform01(std::uint64_t seed, std::uint64_t index) {
  return static_cast<float>(mix_bits(seed, index)) * (1.0f / 4294967296.0f);
}

__host__ __device__ std::uint8_t encode_e4m3_nearest(float value) {
  if (value_is_nan(value)) return 0x7f;
  const bool negative = value < 0.0f;
  float magnitude = abs_value(value);
  if (!value_is_finite(magnitude) || magnitude >= kE4m3Max) {
    return static_cast<std::uint8_t>((negative ? 0x80 : 0) | 0x7e);
  }
  if (magnitude == 0.0f) return negative ? 0x80 : 0;

  int lo = 0;
  int hi = 126;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) / 2;
    if (decode_positive_e4m3(static_cast<std::uint8_t>(mid)) <= magnitude)
      lo = mid;
    else
      hi = mid;
  }
  const float low = decode_positive_e4m3(static_cast<std::uint8_t>(lo));
  const float high = decode_positive_e4m3(static_cast<std::uint8_t>(hi));
  const float low_error = magnitude - low;
  const float high_error = high - magnitude;
  int selected = lo;
  if (high_error < low_error ||
      (high_error == low_error && (lo & 1) != 0)) {
    selected = hi;
  }
  return static_cast<std::uint8_t>((negative ? 0x80 : 0) | selected);
}

__device__ std::uint8_t encode_e4m3(float value, Rounding rounding,
                                    std::uint64_t seed,
                                    std::uint64_t index) {
  if (rounding == Rounding::kNearest || !isfinite(value)) {
    return encode_e4m3_nearest(value);
  }
  const bool negative = value < 0.0f;
  const float magnitude = abs_value(value);
  if (magnitude == 0.0f) return negative ? 0x80 : 0;
  if (magnitude >= kE4m3Max) {
    return static_cast<std::uint8_t>((negative ? 0x80 : 0) | 0x7e);
  }
  int lo = 0;
  int hi = 126;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) / 2;
    if (decode_positive_e4m3(static_cast<std::uint8_t>(mid)) <= magnitude)
      lo = mid;
    else
      hi = mid;
  }
  const float low = decode_positive_e4m3(static_cast<std::uint8_t>(lo));
  const float high = decode_positive_e4m3(static_cast<std::uint8_t>(hi));
  const float probability_high = (magnitude - low) / (high - low);
  const int selected = uniform01(seed, index) < probability_high ? hi : lo;
  return static_cast<std::uint8_t>((negative ? 0x80 : 0) | selected);
}

__host__ __device__ std::uint8_t encode_e8m0_ceil(float scale) {
  if (!(scale > 0.0f)) return 0;
  if (!value_is_finite(scale)) return 254;
#ifdef __CUDA_ARCH__
  int exponent = static_cast<int>(ceilf(log2f(scale)));
#else
  int exponent = static_cast<int>(std::ceil(std::log2(scale)));
#endif
  exponent = exponent < -127 ? -127 : exponent;
  exponent = exponent > 127 ? 127 : exponent;
  return static_cast<std::uint8_t>(exponent + 127);
}

__device__ std::uint8_t encode_e2m1(float value, Rounding rounding,
                                    std::uint64_t seed,
                                    std::uint64_t index) {
  constexpr float codebook[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                 2.0f, 3.0f, 4.0f, 6.0f};
  const bool negative = value < 0.0f;
  float magnitude = abs_value(value);
  if (!isfinite(magnitude) || magnitude >= kE2m1Max) {
    return static_cast<std::uint8_t>((negative ? 8 : 0) | 7);
  }
  int hi = 1;
  while (hi < 8 && codebook[hi] < magnitude) ++hi;
  if (hi == 8) hi = 7;
  const int lo = hi == 0 ? 0 : hi - 1;
  int selected = lo;
  if (rounding == Rounding::kStochastic && codebook[hi] != codebook[lo]) {
    const float p = (magnitude - codebook[lo]) /
                    (codebook[hi] - codebook[lo]);
    selected = uniform01(seed, index) < p ? hi : lo;
  } else {
    const float low_error = magnitude - codebook[lo];
    const float high_error = codebook[hi] - magnitude;
    if (high_error < low_error ||
        (high_error == low_error && (lo & 1) != 0)) {
      selected = hi;
    }
  }
  return static_cast<std::uint8_t>((negative ? 8 : 0) | selected);
}

template <typename T>
__device__ inline float load_input(const T* input, std::size_t index) {
  return static_cast<float>(input[index]);
}

template <>
__device__ inline float load_input<__half>(const __half* input,
                                           std::size_t index) {
  return __half2float(input[index]);
}

template <typename Input>
__global__ void tensor_amax_kernel(const Input* input, std::size_t count,
                                   float* output) {
  float local = 0.0f;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const float value = abs_value(load_input(input, i));
    if (isfinite(value)) local = fmaxf(local, value);
  }
  for (int offset = 16; offset > 0; offset /= 2)
    local = fmaxf(local, __shfl_down_sync(0xffffffff, local, offset));
  if ((threadIdx.x & 31) == 0) atomicMax(reinterpret_cast<unsigned int*>(output),
                                         __float_as_uint(local));
}

__global__ void finish_global_scale_kernel(float* global_scale,
                                           const float* amax,
                                           Format format) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  *global_scale = format == Format::kNvfp4 && *amax > 0.0f
                      ? *amax / (kE4m3Max * kE2m1Max)
                      : 1.0f;
}

__global__ void finish_mx_tensor_scale_kernel(std::uint8_t* scales,
                                              const float* amax) {
  if (threadIdx.x == 0 && blockIdx.x == 0)
    scales[0] = encode_e8m0_ceil(*amax / kE4m3Max);
}

template <typename Input>
__global__ void mx_block_scale_kernel(const Input* input,
                                      std::uint8_t* scales,
                                      std::size_t count, int block_size) {
  const std::size_t begin = static_cast<std::size_t>(blockIdx.x) * block_size;
  float local = 0.0f;
  for (int j = threadIdx.x; j < block_size && begin + j < count;
       j += blockDim.x) {
    const float value = abs_value(load_input(input, begin + j));
    if (isfinite(value)) local = fmaxf(local, value);
  }
  __shared__ float reduction[kThreads];
  reduction[threadIdx.x] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] =
          fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    scales[blockIdx.x] = encode_e8m0_ceil(reduction[0] / kE4m3Max);
}

template <typename Input>
__global__ void nv_block_scale_kernel(const Input* input,
                                      std::uint8_t* scales,
                                      const float* global_scale,
                                      std::size_t count, int block_size,
                                      bool tensor_mode) {
  const std::size_t begin = tensor_mode
                                ? 0
                                : static_cast<std::size_t>(blockIdx.x) *
                                      block_size;
  const std::size_t length = tensor_mode ? count : block_size;
  float local = 0.0f;
  for (std::size_t j = threadIdx.x; j < length && begin + j < count;
       j += blockDim.x) {
    const float value = abs_value(load_input(input, begin + j));
    if (isfinite(value)) local = fmaxf(local, value);
  }
  __shared__ float reduction[kThreads];
  reduction[threadIdx.x] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] =
          fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float global = *global_scale;
    const float wanted = global > 0.0f
                             ? (reduction[0] / kE2m1Max) / global
                             : 0.0f;
    scales[blockIdx.x] = encode_e4m3_nearest(wanted);
  }
}

template <typename Input>
__global__ void mx_quantize_kernel(const Input* input, std::uint8_t* packed,
                                   const std::uint8_t* scales,
                                   std::size_t count, int block_size,
                                   bool tensor_mode, Rounding rounding,
                                   std::uint64_t seed) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const std::size_t scale_index = tensor_mode ? 0 : i / block_size;
    const float scale = decode_e8m0(scales[scale_index]);
    const float value = load_input(input, i) / scale;
    packed[i] = encode_e4m3(value, rounding, seed, i);
  }
}

template <typename Input>
__global__ void nv_quantize_kernel(const Input* input, std::uint8_t* packed,
                                   const std::uint8_t* scales,
                                   const float* global_scale,
                                   std::size_t count, int block_size,
                                   bool tensor_mode, Rounding rounding,
                                   std::uint64_t seed) {
  const std::size_t byte_count = (count + 1) / 2;
  for (std::size_t byte = blockIdx.x * blockDim.x + threadIdx.x;
       byte < byte_count;
       byte += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const std::size_t first = byte * 2;
    const std::size_t first_scale = tensor_mode ? 0 : first / block_size;
    const float denominator =
        decode_e4m3(scales[first_scale]) * (*global_scale);
    const float low_value = denominator > 0.0f
                                ? load_input(input, first) / denominator
                                : 0.0f;
    const std::uint8_t low =
        encode_e2m1(low_value, rounding, seed, first) & 0x0f;
    std::uint8_t high = 0;
    if (first + 1 < count) {
      const std::size_t second_scale =
          tensor_mode ? 0 : (first + 1) / block_size;
      const float second_denominator =
          decode_e4m3(scales[second_scale]) * (*global_scale);
      const float high_value = second_denominator > 0.0f
                                   ? load_input(input, first + 1) /
                                         second_denominator
                                   : 0.0f;
      high = encode_e2m1(high_value, rounding, seed, first + 1) & 0x0f;
    }
    packed[byte] = static_cast<std::uint8_t>(low | (high << 4));
  }
}

template <typename Output>
__device__ inline void store_output(Output* output, std::size_t index,
                                    float value) {
  output[index] = static_cast<Output>(value);
}

template <>
__device__ inline void store_output<__half>(__half* output,
                                             std::size_t index, float value) {
  output[index] = __float2half_rn(value);
}

template <>
__device__ inline void store_output<__nv_bfloat16>(__nv_bfloat16* output,
                                                    std::size_t index,
                                                    float value) {
  output[index] = __float2bfloat16_rn(value);
}

template <typename Output>
__global__ void dequantize_kernel(const std::uint8_t* packed,
                                  const std::uint8_t* scales,
                                  const float* global_scale, Output* output,
                                  std::size_t count, Format format,
                                  int block_size, bool tensor_mode) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const std::size_t scale_index = tensor_mode ? 0 : i / block_size;
    float value;
    if (format == Format::kMxfp8) {
      value = decode_e4m3(packed[i]) * decode_e8m0(scales[scale_index]);
    } else {
      const std::uint8_t byte = packed[i / 2];
      const std::uint8_t nibble =
          (i & 1) == 0 ? (byte & 0x0f) : ((byte >> 4) & 0x0f);
      value = decode_e2m1(nibble) * decode_e4m3(scales[scale_index]) *
              (*global_scale);
    }
    store_output(output, i, value);
  }
}

inline int launch_blocks(std::size_t work) {
  const std::size_t blocks = (work + kThreads - 1) / kThreads;
  return static_cast<int>(blocks > 4096 ? 4096 : (blocks == 0 ? 1 : blocks));
}

template <typename Input>
cudaError_t launch_quantize_typed(const Input* input, std::uint8_t* packed,
                                  std::uint8_t* scales, float* global_scale,
                                  float* scratch_amax, std::size_t count,
                                  const QuantConfig& config,
                                  cudaStream_t stream) {
  const bool tensor_mode = config.scale_mode == ScaleMode::kTensor;
  if (config.format == Format::kMxfp8 && !tensor_mode) {
    const auto blocks = static_cast<unsigned int>(
        (count + config.block_size - 1) / config.block_size);
    mx_block_scale_kernel<<<blocks, kThreads, 0, stream>>>(
        input, scales, count, config.block_size);
    finish_global_scale_kernel<<<1, 1, 0, stream>>>(global_scale, scratch_amax,
                                                    Format::kMxfp8);
  } else {
    cudaError_t status = cudaMemsetAsync(scratch_amax, 0, sizeof(float), stream);
    if (status != cudaSuccess) return status;
    tensor_amax_kernel<<<launch_blocks(count), kThreads, 0, stream>>>(
        input, count, scratch_amax);
    finish_global_scale_kernel<<<1, 1, 0, stream>>>(
        global_scale, scratch_amax, config.format);
    if (config.format == Format::kMxfp8) {
      finish_mx_tensor_scale_kernel<<<1, 1, 0, stream>>>(scales,
                                                         scratch_amax);
    } else {
      const auto blocks = tensor_mode
                              ? 1U
                              : static_cast<unsigned int>(
                                    (count + config.block_size - 1) /
                                    config.block_size);
      nv_block_scale_kernel<<<blocks, kThreads, 0, stream>>>(
          input, scales, global_scale, count, config.block_size, tensor_mode);
    }
  }
  if (config.format == Format::kMxfp8) {
    mx_quantize_kernel<<<launch_blocks(count), kThreads, 0, stream>>>(
        input, packed, scales, count, config.block_size, tensor_mode,
        config.rounding, config.stochastic_seed);
  } else {
    nv_quantize_kernel<<<launch_blocks((count + 1) / 2), kThreads, 0, stream>>>(
        input, packed, scales, global_scale, count, config.block_size,
        tensor_mode, config.rounding, config.stochastic_seed);
  }
  return cudaGetLastError();
}

template <typename Output>
cudaError_t launch_dequantize_typed(const std::uint8_t* packed,
                                    const std::uint8_t* scales,
                                    const float* global_scale, Output* output,
                                    std::size_t count,
                                    const QuantConfig& config,
                                    cudaStream_t stream) {
  dequantize_kernel<<<launch_blocks(count), kThreads, 0, stream>>>(
      packed, scales, global_scale, output, count, config.format,
      config.block_size, config.scale_mode == ScaleMode::kTensor);
  return cudaGetLastError();
}

}  // namespace

__host__ __device__ float decode_e4m3(std::uint8_t bits) {
  const bool negative = (bits & 0x80) != 0;
  const std::uint8_t magnitude = bits & 0x7f;
  if (magnitude == 0x7f) return quiet_nan();
  const float value = decode_positive_e4m3(magnitude);
  return negative ? -value : value;
}

__host__ __device__ float decode_e8m0(std::uint8_t bits) {
  if (bits == 255) return quiet_nan();
  return power_of_two(static_cast<int>(bits) - 127);
}

__host__ __device__ float decode_e2m1(std::uint8_t bits) {
  constexpr float codebook[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                 2.0f, 3.0f, 4.0f, 6.0f};
  const float value = codebook[bits & 0x07];
  return (bits & 0x08) != 0 ? -value : value;
}

std::size_t packed_bytes(std::size_t count, Format format) {
  return format == Format::kNvfp4 ? (count + 1) / 2 : count;
}

std::size_t scale_count(std::size_t count, const QuantConfig& config) {
  if (config.scale_mode == ScaleMode::kTensor) return 1;
  return (count + static_cast<std::size_t>(config.block_size) - 1) /
         static_cast<std::size_t>(config.block_size);
}

std::size_t output_type_size(OutputType type) {
  return type == OutputType::kFp32 ? sizeof(float) : sizeof(std::uint16_t);
}

cudaError_t launch_quantize(const void* input, InputType input_type,
                            std::uint8_t* packed, std::uint8_t* scales,
                            float* global_scale, float* scratch_amax,
                            std::size_t count, const QuantConfig& config,
                            cudaStream_t stream) {
  if (count == 0 || config.block_size <= 0 || input == nullptr ||
      packed == nullptr || scales == nullptr || global_scale == nullptr ||
      scratch_amax == nullptr)
    return cudaErrorInvalidValue;
  if (input_type == InputType::kFp32)
    return launch_quantize_typed(static_cast<const float*>(input), packed,
                                 scales, global_scale, scratch_amax, count,
                                 config, stream);
  return launch_quantize_typed(static_cast<const __half*>(input), packed,
                               scales, global_scale, scratch_amax, count,
                               config, stream);
}

cudaError_t launch_dequantize(const std::uint8_t* packed,
                              const std::uint8_t* scales,
                              const float* global_scale, void* output,
                              OutputType output_type, std::size_t count,
                              const QuantConfig& config,
                              cudaStream_t stream) {
  if (count == 0 || config.block_size <= 0 || packed == nullptr ||
      scales == nullptr || global_scale == nullptr || output == nullptr)
    return cudaErrorInvalidValue;
  if (output_type == OutputType::kFp32)
    return launch_dequantize_typed(packed, scales, global_scale,
                                   static_cast<float*>(output), count, config,
                                   stream);
  if (output_type == OutputType::kFp16)
    return launch_dequantize_typed(packed, scales, global_scale,
                                   static_cast<__half*>(output), count, config,
                                   stream);
  return launch_dequantize_typed(packed, scales, global_scale,
                                 static_cast<__nv_bfloat16*>(output), count,
                                 config, stream);
}

}  // namespace lpq
