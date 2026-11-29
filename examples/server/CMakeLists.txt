set(TARGET sd-server)

option(SD_SERVER_BUILD_FRONTEND "Build server frontend with pnpm" ON)

set(FRONTEND_DIR "${CMAKE_CURRENT_SOURCE_DIR}/frontend")
set(GENERATED_HTML_HEADER "${FRONTEND_DIR}/dist/gen_index_html.h")

set(HAVE_FRONTEND_BUILD OFF)

if(SD_SERVER_BUILD_FRONTEND AND EXISTS "${FRONTEND_DIR}")
    if(WIN32)
        find_program(PNPM_EXECUTABLE NAMES pnpm.cmd pnpm)
    else()
        find_program(PNPM_EXECUTABLE NAMES pnpm)
    endif()

    if(PNPM_EXECUTABLE)
        message(STATUS "Frontend dir found: ${FRONTEND_DIR}")
        message(STATUS "pnpm found: ${PNPM_EXECUTABLE}")

        set(HAVE_FRONTEND_BUILD ON)

        add_custom_target(${TARGET}_frontend_install
            COMMAND "${PNPM_EXECUTABLE}" --ignore-workspace -C "${FRONTEND_DIR}" install
            WORKING_DIRECTORY "${FRONTEND_DIR}"
            COMMENT "Installing frontend dependencies"
            VERBATIM
        )

        add_custom_target(${TARGET}_frontend_build
            COMMAND "${PNPM_EXECUTABLE}" --ignore-workspace -C "${FRONTEND_DIR}" run build
            WORKING_DIRECTORY "${FRONTEND_DIR}"
            COMMENT "Building frontend"
            VERBATIM
        )

        # BYPRODUCTS lets Ninja recompile main.cpp in the same build when the UI changed.
        add_custom_target(${TARGET}_frontend_header
            COMMAND "${PNPM_EXECUTABLE}" --ignore-workspace -C "${FRONTEND_DIR}" run build:header
            BYPRODUCTS "${GENERATED_HTML_HEADER}"
            WORKING_DIRECTORY "${FRONTEND_DIR}"
            COMMENT "Generating gen_index_html.h"
            VERBATIM
        )

        add_dependencies(${TARGET}_frontend_build ${TARGET}_frontend_install)
        add_dependencies(${TARGET}_frontend_header ${TARGET}_frontend_build)

        add_custom_target(${TARGET}_frontend
            DEPENDS ${TARGET}_frontend_header
        )

        set_source_files_properties("${GENERATED_HTML_HEADER}" PROPERTIES GENERATED TRUE)
    else()
        if(EXISTS "${GENERATED_HTML_HEADER}")
            message(STATUS "pnpm not found; using pre-built frontend header detected at ${GENERATED_HTML_HEADER}")
            set(HAVE_FRONTEND_BUILD ON)
            add_custom_target(${TARGET}_frontend)
        else()
            message(WARNING "pnpm not found; frontend build disabled.")
        endif()
    endif()
else()
    message(STATUS "Frontend disabled or directory not found: ${FRONTEND_DIR}")
endif()

add_executable(${TARGET}
    ../common/common.cpp
    ../common/log.cpp
    ../common/media_io.cpp
    ../common/media_metadata.cpp
    ../common/speech.cpp
    main.cpp
    server_access.cpp
    runtime.cpp
    model_catalog.cpp
    routes_models.cpp
    async_jobs.cpp
    routes_speech.cpp
    routes_index.cpp
    routes_openai.cpp
    routes_sdapi.cpp
    routes_sdcpp.cpp
    routes_dgl.cpp
    library.cpp
    downloads.cpp
    model_manager.cpp
    studio_settings.cpp
    device_info.cpp
    routes_media.cpp
)
if(APPLE)
    sd_set_macos_rpaths(${TARGET})
endif()

if(HAVE_FRONTEND_BUILD)
    add_dependencies(${TARGET} ${TARGET}_frontend)
    target_sources(${TARGET} PRIVATE "${GENERATED_HTML_HEADER}")
    target_include_directories(${TARGET} PRIVATE "${FRONTEND_DIR}/dist")
    target_compile_definitions(${TARGET} PRIVATE HAVE_INDEX_HTML)
    message(STATUS "HAVE_INDEX_HTML enabled")
else()
    message(STATUS "HAVE_INDEX_HTML disabled")
endif()

file(GLOB BUILTIN_RECIPE_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/recipes/*.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${BUILTIN_RECIPE_FILES})
# Keep recipes in separate literals to stay within MSVC's string size limit.
set(SD_BUILTIN_RECIPES "")
foreach(RECIPE_FILE IN LISTS BUILTIN_RECIPE_FILES)
    file(READ "${RECIPE_FILE}" RECIPE_JSON)
    string(APPEND SD_BUILTIN_RECIPES "R\"recipes(${RECIPE_JSON})recipes\",\n")
endforeach()
configure_file(recipes_builtin.h.in "${CMAKE_CURRENT_BINARY_DIR}/recipes_builtin.h" @ONLY)

set(BUILTIN_DOWNLOADS_FILE "${CMAKE_CURRENT_SOURCE_DIR}/downloads.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${BUILTIN_DOWNLOADS_FILE}")
file(READ "${BUILTIN_DOWNLOADS_FILE}" DOWNLOADS_JSON)
# MSVC limits one string literal to about 16 KB, so the catalog is embedded in pieces that
# downloads.cpp joins again before parsing.
string(LENGTH "${DOWNLOADS_JSON}" DOWNLOADS_LENGTH)
set(SD_BUILTIN_DOWNLOADS "")
set(DOWNLOADS_OFFSET 0)
while(DOWNLOADS_OFFSET LESS DOWNLOADS_LENGTH)
    string(SUBSTRING "${DOWNLOADS_JSON}" ${DOWNLOADS_OFFSET} 8000 DOWNLOADS_PIECE)
    string(APPEND SD_BUILTIN_DOWNLOADS "R\"downloads(${DOWNLOADS_PIECE})downloads\",\n")
    math(EXPR DOWNLOADS_OFFSET "${DOWNLOADS_OFFSET} + 8000")
endwhile()
configure_file(downloads_builtin.h.in "${CMAKE_CURRENT_BINARY_DIR}/downloads_builtin.h" @ONLY)
target_include_directories(${TARGET} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

install(TARGETS ${TARGET} RUNTIME)
# Built-in reference voices for Text → speech, read from <sd-server folder>/voices.
add_custom_command(TARGET ${TARGET} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/voices" "$<TARGET_FILE_DIR:${TARGET}>/voices")
install(DIRECTORY voices DESTINATION bin)
target_link_libraries(${TARGET} PRIVATE stable-diffusion ggml ${CMAKE_THREAD_LIBS_INIT})
if(SD_WEBP)
    target_compile_definitions(${TARGET} PRIVATE SD_USE_WEBP)
    target_link_libraries(${TARGET} PRIVATE webp libwebpmux)
endif()
if(SD_WEBM)
    target_compile_definitions(${TARGET} PRIVATE SD_USE_WEBM)
    target_link_libraries(${TARGET} PRIVATE webm)
endif()

# due to httplib; it contains a pragma for MSVC, but other things need explicit flags
if(WIN32 AND NOT MSVC)
    target_link_libraries(${TARGET} PRIVATE ws2_32)
endif()

target_compile_features(${TARGET} PUBLIC c_std_11 cxx_std_17)
