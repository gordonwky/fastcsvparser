cmake_minimum_required(VERSION 3.16)
project(fastcsvReader )

# Force using GCC-14
set(CMAKE_CXX_COMPILER "/opt/homebrew/bin/g++-14")

# C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimization flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

# SIMD flags
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm" OR CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    add_definitions(-DSIMD_NEON)
    message(STATUS "Using NEON SIMD")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    add_definitions(-DSIMD_AVX2)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma")
    message(STATUS "Using AVX2 SIMD")
endif()

# Include directories
include_directories(include)

# Add executable
add_executable(fastcsvreader src/example.cpp src/fastcsvReader.cpp)

# pybind
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 REQUIRED)
pybind11_add_module(fastcsv python_bindings/python_bindings.cpp src/fastcsvReader.cpp)
target_include_directories(fastcsv PRIVATE include)
target_compile_options(fastcsv PRIVATE -O2)