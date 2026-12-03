cmake_minimum_required(VERSION 3.24)
project(RaycasterCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Automatycznie dobiera architekturę pod kartę (RTX 5080)
set(CMAKE_CUDA_ARCHITECTURES native)

find_package(OpenGL REQUIRED)

# Automatyczne pobranie GLFW
include(FetchContent)
FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glfw)

add_executable(raycaster
    src/main.cu
    src/scene.hpp
    src/parser.hpp
    src/parser.cpp
    src/kernels.cuh
)

target_link_libraries(raycaster PRIVATE
    glfw
    OpenGL::GL
)
set_target_properties(raycaster PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)