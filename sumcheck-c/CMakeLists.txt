cmake_minimum_required(VERSION 3.18)

project(sumcheck_c LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Path to MCL installation. Override with -DMCL_ROOT=/path/to/mcl
set(MCL_ROOT "/usr/local" CACHE PATH "Path to MCL installation")

add_executable(gkr_round_equiv gkr_round_equiv.cpp)

target_include_directories(gkr_round_equiv PRIVATE "${MCL_ROOT}/include")
target_link_directories(gkr_round_equiv PRIVATE "${MCL_ROOT}/lib")
target_link_libraries(gkr_round_equiv PRIVATE mcl)
set_target_properties(gkr_round_equiv PROPERTIES BUILD_RPATH "${MCL_ROOT}/lib")
