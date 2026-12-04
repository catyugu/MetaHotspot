add_library(metahotspot_frontend OBJECT
    output/vtu_writer.cpp
    postprocess.cpp
)
target_link_libraries(metahotspot_frontend
    PUBLIC mhs::metahotspot
    PRIVATE tinyxml2::tinyxml2 mhs_options
)
target_include_directories(metahotspot_frontend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(metahotspot main.cpp cli.cpp)
target_link_libraries(metahotspot PRIVATE metahotspot_frontend mhs_pta_io mhs_options)
set_target_properties(metahotspot PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
    PDB_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)
mhs_stage_runtime(metahotspot)
if(APPLE)
    set_property(TARGET metahotspot PROPERTY INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
elseif(UNIX)
    set_property(TARGET metahotspot PROPERTY INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()

if(MHS_BUILD_TESTS)
    add_subdirectory(tests)
endif()
