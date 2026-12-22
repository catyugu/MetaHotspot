cmake_minimum_required(VERSION 3.20)
project(thermoelasticity LANGUAGES CXX)

find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/CPM.cmake")
    CPMAddPackage(
        NAME eigen
        VERSION 3.4.0
        URL "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz"
        URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
        DOWNLOAD_ONLY YES
    )
endif()

add_library(thermo STATIC thermo.cpp preconditioner.cpp vtu.cpp)
if(Eigen3_FOUND)
    target_link_libraries(thermo PRIVATE Eigen3::Eigen)
else()
    target_include_directories(thermo SYSTEM PRIVATE "${eigen_SOURCE_DIR}")
endif()
target_compile_features(thermo PUBLIC cxx_std_20)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(thermo PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(examples examples/main.cpp)
target_link_libraries(examples PRIVATE thermo)
add_executable(scale benchmark/scale.cpp)
target_link_libraries(scale PRIVATE thermo)
