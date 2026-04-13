cmake_minimum_required(VERSION 3.18)
set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.6/bin/nvcc)
project(dotprod_bench_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(dotprod_bench_cuda src/dotprod_bench_cuda.cu)

set_target_properties(dotprod_bench_cuda PROPERTIES
  CUDA_ARCHITECTURES 89
)
