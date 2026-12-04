add_library(mhs_erom_extraction OBJECT
    preparation.cpp
    extraction.cpp
    basis.cpp
    spectrum.cpp
    compression.cpp
    amg_solver.cpp
    output.cpp
)
target_link_libraries(mhs_erom_extraction
    PUBLIC mhs_model
    PRIVATE mhs_compiler mhs_solver OpenMP::OpenMP_CXX tinyxml2::tinyxml2
    mhs_options Eigen3::Eigen amgcl::amgcl)
target_include_directories(mhs_erom_extraction
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(mhs_erom_extraction PRIVATE AMGCL_NO_BOOST)
set_source_files_properties(amg_solver.cpp PROPERTIES COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:MSVC>:/wd4701>")

add_executable(metahotspot-erom main.cpp input.cpp)
target_link_libraries(metahotspot-erom PRIVATE mhs_erom_extraction mhs_pta_io mhs::logging tinyxml2::tinyxml2 mhs_options)
set_target_properties(metahotspot-erom PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
    PDB_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)
mhs_stage_runtime(metahotspot-erom)
if(APPLE)
    set_property(TARGET metahotspot-erom PROPERTY INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
elseif(UNIX)
    set_property(TARGET metahotspot-erom PROPERTY INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()

if(MHS_BUILD_TESTS)
    add_subdirectory(tests)
endif()
