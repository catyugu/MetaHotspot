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

add_library(thermo STATIC src/elasticity.cpp src/multigrid.cpp src/aggregation.cpp src/vtu.cpp)

target_link_libraries(thermo PRIVATE Eigen3::Eigen)

target_compile_features(thermo PUBLIC cxx_std_20)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(thermo PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(thermoelasticity main.cpp)
target_link_libraries(thermoelasticity PRIVATE thermo)
if(WIN32)
    target_link_libraries(thermoelasticity PRIVATE psapi)
endif()

execute_process(COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
target_compile_definitions(thermoelasticity PRIVATE THERMO_REVISION="${revision}")
