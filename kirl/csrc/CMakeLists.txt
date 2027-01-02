cmake_minimum_required(VERSION 3.22)
# 8.x covers A800/A100 and Ada. Leave PTX for newer devices.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80 90)
endif()
project(kirl_ops LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
option(KIRL_OPS_FAST_EXP "Use approximate __expf in the logprob and entropy tile kernels" OFF)

add_library(kirl_ops SHARED
  src/bindings.cpp
  src/dispatch/logprob.cpp
  src/dispatch/gae.cpp
  src/ops/common/logprob.cu
  src/ops/common/entropy.cu
  src/ops/common/gae.cu
  src/ops/sm80/logprob.cu
  src/ops/sm90/logprob.cu)
target_include_directories(kirl_ops PRIVATE include)
if(KIRL_OPS_FAST_EXP)
  target_compile_definitions(kirl_ops PRIVATE KIRL_OPS_FAST_EXP)
endif()
target_link_libraries(kirl_ops PRIVATE CUDA::cudart)
set_target_properties(kirl_ops PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# PyTorch wheels can be used directly on hosts missing optional TorchConfig
# dependencies (e.g. cuDNN development headers). No Python module is needed.
set(KIRL_TORCH_ROOT "" CACHE PATH "Installed torch directory containing include/ and lib/")
if(KIRL_TORCH_ROOT)
  if(NOT DEFINED KIRL_CXX11_ABI)
    message(FATAL_ERROR "Pass -DKIRL_CXX11_ABI=0 or 1 to match torch._C._GLIBCXX_USE_CXX11_ABI")
  endif()
  target_include_directories(kirl_ops SYSTEM PRIVATE
    "${KIRL_TORCH_ROOT}/include" "${KIRL_TORCH_ROOT}/include/torch/csrc/api/include")
  target_compile_definitions(kirl_ops PRIVATE _GLIBCXX_USE_CXX11_ABI=${KIRL_CXX11_ABI})
  foreach(name IN ITEMS torch torch_cpu torch_cuda c10 c10_cuda)
    find_library(lib_${name} ${name} PATHS "${KIRL_TORCH_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    target_link_libraries(kirl_ops PRIVATE "${lib_${name}}")
  endforeach()
else()
  find_package(Torch REQUIRED)
  target_link_libraries(kirl_ops PRIVATE ${TORCH_LIBRARIES})
endif()
