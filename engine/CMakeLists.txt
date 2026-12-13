cmake_minimum_required(VERSION 3.24)
project(litor VERSION 0.0.6 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures")
endif()

if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_compile_definitions(LITOR_VERIFY_MAX_T=8 LITOR_Q6K_EXPERTS=1)

if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_link_options(/OPT:REF /OPT:ICF)
endif()

add_library(litor_warnings INTERFACE)
target_compile_options(litor_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W3>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W3>
  "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:SHELL:-Xfatbin=-compress-all>")
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
  target_compile_options(litor_warnings INTERFACE
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:SHELL:-Xfatbin=--compress-mode=size>")
endif()

add_library(litor_core STATIC
  src/core/device.cu
  src/core/pinned.cu
  src/core/graph.cpp
  src/platform/memory.cpp)
target_include_directories(litor_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(litor_core PUBLIC litor_warnings CUDA::cudart)

add_library(litor_kernels STATIC
  src/kernels/cuda/dense.cu
  src/kernels/cuda/native_mmvq.cu
  src/kernels/cuda/dequant_bf16.cu
  src/kernels/cuda/iq_kernels.cu
  src/kernels/cuda/elementwise.cu
  src/kernels/cuda/sampler.cu
  src/kernels/cuda/quantize_act.cu
  src/kernels/cuda/inkling.cu
  src/kernels/cuda/inkling_experts.cu
  src/kernels/cuda/lfm2_kernels.cu
  src/kernels/cuda/clipstral_kernels.cu
  src/kernels/cuda/qwen35_kernels.cu
  src/kernels/cuda/qwen4_kernels.cu
  src/program/qwen4/q4_cpu_avx2.cpp)
target_include_directories(litor_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
target_link_libraries(litor_kernels PUBLIC litor_core)
set_source_files_properties(
  src/kernels/cuda/native_mmvq.cu
  src/kernels/cuda/dense.cu
  src/kernels/cuda/qwen35_kernels.cu
  src/kernels/cuda/qwen4_kernels.cu
  src/kernels/cuda/inkling.cu
  PROPERTIES COMPILE_OPTIONS "--use_fast_math")
if(MSVC)
  set_source_files_properties(
    src/program/qwen4/q4_cpu_avx2.cpp
    PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  set_source_files_properties(
    src/program/qwen4/q4_cpu_avx2.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()

add_executable(litor-engine src/program/inkling.cpp)
if(MSVC)
  target_sources(litor-engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/litor-utf8.manifest)
  target_link_options(litor-engine PRIVATE $<$<NOT:$<CONFIG:Release>>:/PDBALTPATH:%_PDB%>)
endif()
target_include_directories(litor-engine PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(litor-engine PRIVATE litor_kernels CUDA::cudart CUDA::cublas CUDA::cuda_driver Threads::Threads)
target_compile_definitions(litor-engine PRIVATE LITOR_INK_VMM=1 LITOR_VERSION="${PROJECT_VERSION}")
set_target_properties(litor-engine PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
