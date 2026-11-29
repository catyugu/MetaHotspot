add_executable(optimize-extraction main.cpp)
target_link_libraries(optimize-extraction PRIVATE mhs::linear mhs::c_api Eigen3::Eigen)
target_compile_features(optimize-extraction PRIVATE cxx_std_20)
if(WIN32)
    add_custom_command(TARGET optimize-extraction POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy -t "$<TARGET_FILE_DIR:optimize-extraction>"
        $<TARGET_RUNTIME_DLLS:optimize-extraction>
        COMMAND_EXPAND_LISTS VERBATIM)
endif()
