cmake_minimum_required(VERSION 3.20)
project(thermoelasticity LANGUAGES CXX)

if(NOT TARGET Eigen3::Eigen)
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/CPM.cmake")
    CPMFindPackage(
        NAME Eigen3
        VERSION 5.0.0
        FIND_PACKAGE_ARGUMENTS CONFIG
        GITHUB_REPOSITORY eigen-mirror/eigen
        GIT_TAG 5.0.0
        SYSTEM YES
        OPTIONS "EIGEN_BUILD_CMAKE_PACKAGE OFF"
    )
endif()

add_library(thermo STATIC thermo.cpp preconditioner.cpp vtu.cpp)

target_link_libraries(thermo PRIVATE Eigen3::Eigen)

target_compile_features(thermo PUBLIC cxx_std_20)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(thermo PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(examples examples/main.cpp)
target_link_libraries(examples PRIVATE thermo)
add_executable(scale benchmark/scale.cpp)
target_link_libraries(scale PRIVATE thermo)

if(MSVC)
    target_compile_options(examples PRIVATE /utf-8)
    target_compile_options(scale PRIVATE /utf-8)
endif()
