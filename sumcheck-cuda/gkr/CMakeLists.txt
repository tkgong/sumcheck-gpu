cmake_minimum_required(VERSION 3.18)

set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.6/bin/nvcc)
project(sumcheck_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Path to MCL installation. Override with -DMCL_ROOT=/path/to/mcl
set(MCL_ROOT "/usr/local" CACHE PATH "Path to MCL installation")

add_executable(gkr_sumcheck_v1 sumcheck.cu host_format.cpp)
add_executable(gkr_sumcheck_v2 sumcheck_v2.cu host_format.cpp)
add_executable(gkr_sumcheck_v3 sumcheck_v3.cu host_format.cpp)
add_executable(gkr_sumcheck_v4 sumcheck_v4.cu)

foreach(tgt gkr_sumcheck_v1 gkr_sumcheck_v2 gkr_sumcheck_v3)
  target_include_directories(${tgt} PRIVATE "${MCL_ROOT}/include")
  target_link_directories(${tgt} PRIVATE "${MCL_ROOT}/lib")
  target_link_libraries(${tgt} PRIVATE mcl)
  set_target_properties(${tgt} PROPERTIES BUILD_RPATH "${MCL_ROOT}/lib")
endforeach()
