CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= 75
BUILD_DIR ?= build

# 默认按 T4 的 SM75 编译；调用者可通过 CUDA_ARCH 覆盖为实际 GPU 架构。
.PHONY: all configure test clean

all: configure
	cmake --build $(BUILD_DIR) -j

configure:
	# 把 nvcc 和架构显式传给 CMake，便于在多 CUDA 安装环境中复现构建。
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_CUDA_COMPILER=$(CUDA_HOME)/bin/nvcc \
		-DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)

test: all
	ctest --test-dir $(BUILD_DIR) --output-on-failure

clean:
	cmake -E remove_directory $(BUILD_DIR)
