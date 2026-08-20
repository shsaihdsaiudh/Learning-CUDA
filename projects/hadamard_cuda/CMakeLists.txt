cmake_minimum_required(VERSION 3.24)
project(hadamard_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(hadamard STATIC src/hadamard.cu)
target_include_directories(hadamard PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(hadamard PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-lineinfo>)
set_target_properties(hadamard PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

add_executable(hadamard_bench src/main.cu)
target_link_libraries(hadamard_bench PRIVATE hadamard CUDA::cublas)
target_compile_options(hadamard_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-lineinfo>)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME hadamard_correctness COMMAND hadamard_bench --self-test)
endif()
