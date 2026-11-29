# Standalone build for the reproduction experiments. The library is embedded with
# add_subdirectory, which its root CMakeLists supports: as a non-top-level project
# it defaults tests/tools/install off. Enable the EROM extractor to reuse its
# global spectral matching-point calculation in the extraction experiment.
#
#   cmake -S playground -B build-playground -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-playground --parallel
cmake_minimum_required(VERSION 3.26)
project(mhs_playground LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MHS_BUILD_EROM "Build the native EROM extractor" ON)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_BINARY_DIR}/metahotspot)

if(MHS_BUILD_EROM AND MHS_BUILD_C_API)
    add_subdirectory(optimize-extraction)
endif()
