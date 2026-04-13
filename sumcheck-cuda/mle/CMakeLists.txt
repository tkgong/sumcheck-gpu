cmake_minimum_required(VERSION 3.18)
set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.6/bin/nvcc)
project(mle_sumcheck LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

add_executable(mle_sumcheck mle_sumcheck.cu)
target_compile_options(mle_sumcheck PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -arch=sm_89 -lineinfo>)
set_target_properties(mle_sumcheck PROPERTIES CUDA_ARCHITECTURES 89)
