add_executable(metahotspot-thermoelasticity main.cpp input.cpp thermo.cpp preconditioner.cpp vtu.cpp)
target_link_libraries(metahotspot-thermoelasticity PRIVATE mhs_options
    metahotspot_frontend mhs_pta_io tinyxml2::tinyxml2 Eigen3::Eigen OpenMP::OpenMP_CXX)
mhs_stage_runtime(metahotspot-thermoelasticity)

if(MHS_INSTALL)
    if(APPLE)
        set_property(TARGET metahotspot-thermoelasticity PROPERTY INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
    elseif(UNIX)
        set_property(TARGET metahotspot-thermoelasticity PROPERTY INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
    endif()
    install(TARGETS metahotspot-thermoelasticity RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(MHS_BUILD_TESTS)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        foreach(study Steady Transient)
            add_test(NAME Thermoelasticity.${study}
                COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/check.py
                    $<TARGET_FILE:metahotspot-thermoelasticity> ${study})
            set_tests_properties(Thermoelasticity.${study} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
        endforeach()
    endif()
endif()
