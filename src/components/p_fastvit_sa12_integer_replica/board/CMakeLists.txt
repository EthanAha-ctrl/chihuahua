# Build chip_infer against a HailoRT install tree (component f, setup_board.sh hailort):
#   cmake -S . -B <build dir> -DHAILORT_ROOT=<install dir of HailoRT 4.24.0> && cmake --build <build dir>
cmake_minimum_required(VERSION 3.16)
project(chip_infer CXX)

set(HAILORT_ROOT "" CACHE PATH "HailoRT install directory, holding include/hailo/hailort.hpp and lib/libhailort.so")
if(NOT EXISTS "${HAILORT_ROOT}/include/hailo/hailort.hpp")
    message(FATAL_ERROR "HAILORT_ROOT='${HAILORT_ROOT}' holds no include/hailo/hailort.hpp")
endif()
find_library(HAILORT_LIBRARY hailort PATHS "${HAILORT_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
find_package(Threads REQUIRED)

add_executable(chip_infer chip_infer.cpp)
target_compile_features(chip_infer PRIVATE cxx_std_14)
target_compile_options(chip_infer PRIVATE -Wall -Wextra)
target_include_directories(chip_infer PRIVATE "${HAILORT_ROOT}/include")
target_link_libraries(chip_infer PRIVATE "${HAILORT_LIBRARY}" Threads::Threads)
set_target_properties(chip_infer PROPERTIES BUILD_RPATH "${HAILORT_ROOT}/lib")
