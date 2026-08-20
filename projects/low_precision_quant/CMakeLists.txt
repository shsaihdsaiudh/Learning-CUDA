cmake_minimum_required(VERSION 3.20)
project(low_precision_quant LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(low_precision STATIC src/low_precision.cu)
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
  add_test(NAME low_precision_self_test COMMAND low_precision_cli --self-test)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(
    NAME low_precision_cli_test
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.sh
            $<TARGET_FILE:low_precision_cli> ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}/cli_test)
endif()
