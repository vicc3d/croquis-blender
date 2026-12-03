cmake_minimum_required(VERSION 3.22)
project(croquis_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(croquis_native SHARED
    src/croquis_native.cpp
)

target_include_directories(croquis_native PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(croquis_native PRIVATE CROQUIS_NATIVE_EXPORTS)

if (MSVC)
    target_compile_options(croquis_native PRIVATE /O2 /W4 /EHsc /permissive-)
else()
    target_compile_options(croquis_native PRIVATE -O3 -Wall -Wextra -fvisibility=hidden)
endif()

set_target_properties(croquis_native PROPERTIES
    PREFIX ""
    OUTPUT_NAME "croquis_native"
)
