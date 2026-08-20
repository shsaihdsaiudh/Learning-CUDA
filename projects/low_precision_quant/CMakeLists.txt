cmake_minimum_required(VERSION 3.20)
project(low_precision_quant LANGUAGES CXX CUDA)

# 代码使用 C++17/CUDA 17；具体 GPU 架构由配置命令中的 CMAKE_CUDA_ARCHITECTURES
# 指定，避免把本机架构硬编码进工程。
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(low_precision STATIC src/low_precision.cu)
# 头文件目录对库和 CLI 都公开，CLI 只依赖异步 host API。
target_include_directories(low_precision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(low_precision PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
set_target_properties(low_precision PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

add_executable(low_precision_cli src/main.cu)
target_link_libraries(low_precision_cli PRIVATE low_precision)
target_compile_options(low_precision_cli PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

include(CTest)
if(BUILD_TESTING)
  # CTest 覆盖格式自测以及 FP16/BF16/奇数元素的端到端 CLI 测试。
  add_test(NAME low_precision_self_test COMMAND low_precision_cli --self-test)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(
    NAME low_precision_cli_test
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.sh
            $<TARGET_FILE:low_precision_cli> ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}/cli_test)
endif()
