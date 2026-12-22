cmake_minimum_required(VERSION 3.20)
project(thermoelasticity LANGUAGES C CXX)

include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/CPM.cmake")
CPMAddPackage(
    NAME hypre
    VERSION 2.32.0
    URL "https://codeload.github.com/hypre-space/hypre/tar.gz/refs/tags/v2.32.0"
    URL_HASH SHA256=2277b6f01de4a7d0b01cfe12615255d9640eaa02268565a7ce1a769beab25fa1
    SOURCE_SUBDIR src
    OPTIONS "HYPRE_ENABLE_SINGLE ON" "HYPRE_WITH_MPI OFF" "HYPRE_WITH_OPENMP OFF" "HYPRE_ENABLE_SHARED OFF"
)

add_library(thermo STATIC thermo.cpp vtu.cpp)
target_link_libraries(thermo PRIVATE HYPRE)
target_compile_features(thermo PUBLIC cxx_std_20)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(thermo PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(examples examples/main.cpp)
target_link_libraries(examples PRIVATE thermo)
add_executable(scale benchmark/scale.cpp)
target_link_libraries(scale PRIVATE thermo)
