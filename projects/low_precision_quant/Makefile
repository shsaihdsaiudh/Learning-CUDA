CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= 75
BUILD_DIR ?= build

.PHONY: all configure test clean

all: configure
	cmake --build $(BUILD_DIR) -j

configure:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_CUDA_COMPILER=$(CUDA_HOME)/bin/nvcc \
		-DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)

test: all
	ctest --test-dir $(BUILD_DIR) --output-on-failure

clean:
	cmake -E remove_directory $(BUILD_DIR)
