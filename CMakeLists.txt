cmake_minimum_required(VERSION 3.26)

# The public header owns the version; the project version, the installed CMake
# package report and the Python wheel all derive from these three macros.
foreach(_part MAJOR MINOR PATCH)
    file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/include/metahotspot/metahotspot_c_api.h" _mhs_version_line
        REGEX "^#define MHS_VERSION_${_part} ([0-9]+)$")
    string(REGEX REPLACE ".* ([0-9]+)$" "\\1" _mhs_version_${_part} "${_mhs_version_line}")
endforeach()
project(MetaHotspot VERSION ${_mhs_version_MAJOR}.${_mhs_version_MINOR}.${_mhs_version_PATCH} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
    endif()
endif()

# Standalone builds default to everything on; as a subproject only the library.
option(MHS_BUILD_TESTS "Build unit tests" ${PROJECT_IS_TOP_LEVEL})
option(MHS_BUILD_APPS "Build the PTA command-line application" ${PROJECT_IS_TOP_LEVEL})
option(MHS_BUILD_EROM "Build the native C++ EROM extractor" ${MHS_BUILD_APPS})
option(MHS_BUILD_C_API "Build the shared C/Python API" ON)
option(MHS_INSTALL "Install libraries, headers and CMake package" ${PROJECT_IS_TOP_LEVEL})
option(MHS_WERROR "Treat project warnings as errors" ${PROJECT_IS_TOP_LEVEL})
option(MHS_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
set(MHS_LOG_COMPILED_LEVEL "DEBUG" CACHE STRING "Lowest compiled log level (TRACE, DEBUG, INFO, WARN, ERROR, CRITICAL, OFF)")
set_property(CACHE MHS_LOG_COMPILED_LEVEL PROPERTY STRINGS TRACE DEBUG INFO WARN ERROR CRITICAL OFF)
set(_mhs_log_levels TRACE DEBUG INFO WARN ERROR CRITICAL OFF)
list(FIND _mhs_log_levels "${MHS_LOG_COMPILED_LEVEL}" _MHS_LOG_COMPILED_LEVEL)
if(_MHS_LOG_COMPILED_LEVEL EQUAL -1)
    message(FATAL_ERROR "Invalid MHS_LOG_COMPILED_LEVEL: ${MHS_LOG_COMPILED_LEVEL}")
endif()
unset(_mhs_log_levels)
option(MHS_USE_MKL "Enable optional Intel MKL-backed Pardiso solver" OFF)

include(GNUInstallDirs)
include(cmake/MhsOptions.cmake)
include(cmake/Dependencies.cmake)
include(cmake/RuntimeDlls.cmake)

# Instrument every target of this project, tests included; the fetch above runs
# first so third-party targets stay uninstrumented. MSVC-style frontends have no
# UBSan support here, so asking for this configuration is an error.
if(MHS_SANITIZE)
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        message(FATAL_ERROR "MHS_SANITIZE needs a GCC or Clang GNU-style frontend")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined -fno-sanitize-recover=all)
endif()

add_subdirectory(src)

add_library(mhs_metahotspot INTERFACE)
add_library(mhs::metahotspot ALIAS mhs_metahotspot)
set_target_properties(mhs_metahotspot PROPERTIES EXPORT_NAME metahotspot)
target_link_libraries(mhs_metahotspot INTERFACE mhs_compiler mhs_solver mhs_logging mhs_io)

if(MHS_BUILD_TESTS AND PROJECT_IS_TOP_LEVEL)
    enable_testing()
endif()

if(MHS_BUILD_APPS OR MHS_BUILD_EROM)
    add_subdirectory(apps/common/pta)
endif()
if(MHS_BUILD_APPS)
    add_subdirectory(apps/metahotspot)
    add_subdirectory(apps/thermoelasticity)
endif()
if(MHS_BUILD_EROM)
    add_subdirectory(apps/metahotspot-erom)
endif()

if(MHS_BUILD_TESTS)
    add_subdirectory(tests)
endif()
if(MHS_INSTALL)
    include(cmake/Install.cmake)
endif()
