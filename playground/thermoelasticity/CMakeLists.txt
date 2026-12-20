cmake_minimum_required(VERSION 3.20)
project(thermoelasticity LANGUAGES CXX)

add_library(thermo STATIC thermo.cpp vtu.cpp)
target_compile_features(thermo PUBLIC cxx_std_20)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(thermo PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(examples examples/main.cpp)
target_link_libraries(examples PRIVATE thermo)
add_executable(scale benchmark/scale.cpp)
target_link_libraries(scale PRIVATE thermo)
