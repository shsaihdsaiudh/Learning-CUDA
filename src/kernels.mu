// MUSA supports CUDA-style kernel syntax but uses its own runtime and FP16
// headers. The shared implementation selects those APIs for PLATFORM_MOORE.
#include "kernels.cu"
