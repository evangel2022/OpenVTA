cmake_minimum_required(VERSION 3.20)

project(openvta_native VERSION 0.1.0 LANGUAGES CXX)

# OpenVTA P0 native layer: a minimal C ABI plus alignment utilities only.
# There is intentionally no CUDA dependency and no CUDA kernel in P0.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Statically link the MSVC C/C++ runtime into the DLL so that ctypes consumers do
# not need the matching Visual C++ redistributable installed. Only C ABI types
# cross the DLL boundary, so there is no allocator mismatch risk.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# Stable, configuration-independent output layout, so Python/ctypes and the
# project's test scripts can rely on a fixed DLL path:
#   build/native/bin/openvta_native.dll   (Windows DLL and native smoke test exe)
#   build/native/lib/openvta_native.lib   (Windows import library)
set(OPENVTA_NATIVE_OUTPUT_BIN_DIR "${CMAKE_BINARY_DIR}/bin")
set(OPENVTA_NATIVE_OUTPUT_LIB_DIR "${CMAKE_BINARY_DIR}/lib")

function(openvta_native_set_output_dirs target)
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${OPENVTA_NATIVE_OUTPUT_BIN_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${OPENVTA_NATIVE_OUTPUT_LIB_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${OPENVTA_NATIVE_OUTPUT_LIB_DIR}"
    )
    # Multi-config generators (Visual Studio) normally append a per-config
    # subdirectory. Setting the per-config properties explicitly keeps
    # build/native/bin/openvta_native.dll stable for Debug and Release alike.
    foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(${target} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY_${config} "${OPENVTA_NATIVE_OUTPUT_BIN_DIR}"
            LIBRARY_OUTPUT_DIRECTORY_${config} "${OPENVTA_NATIVE_OUTPUT_LIB_DIR}"
            ARCHIVE_OUTPUT_DIRECTORY_${config} "${OPENVTA_NATIVE_OUTPUT_LIB_DIR}"
        )
    endforeach()
endfunction()

add_library(openvta_native SHARED
    src/native.cpp
)
add_library(OpenVTA::native ALIAS openvta_native)

target_include_directories(openvta_native
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_definitions(openvta_native PRIVATE OPENVTA_NATIVE_BUILD_SHARED)

if(MSVC)
    target_compile_options(openvta_native PRIVATE /W4 /permissive-)
else()
    target_compile_options(openvta_native PRIVATE -Wall -Wextra -Wpedantic)
endif()

openvta_native_set_output_dirs(openvta_native)

enable_testing()

add_executable(openvta_native_smoke_test
    tests/native_smoke_test.cpp
)
target_link_libraries(openvta_native_smoke_test PRIVATE openvta_native)
target_compile_definitions(openvta_native_smoke_test PRIVATE
    OPENVTA_NATIVE_EXPECTED_ABI_VERSION=1
)

if(MSVC)
    target_compile_options(openvta_native_smoke_test PRIVATE /W4 /permissive-)
else()
    target_compile_options(openvta_native_smoke_test PRIVATE -Wall -Wextra -Wpedantic)
endif()

openvta_native_set_output_dirs(openvta_native_smoke_test)

add_test(
    NAME openvta_native_smoke_test
    COMMAND openvta_native_smoke_test
)
set_tests_properties(openvta_native_smoke_test PROPERTIES
    WORKING_DIRECTORY "${OPENVTA_NATIVE_OUTPUT_BIN_DIR}"
)
