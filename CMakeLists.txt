cmake_minimum_required(VERSION 3.25)
project(Flux VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(flux_core src/simulation.cpp)
target_include_directories(flux_core PUBLIC include)
target_compile_options(flux_core PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>)

include(CTest)
if(BUILD_TESTING)
    find_package(GTest CONFIG QUIET)
    if(NOT GTest_FOUND)
        include(FetchContent)
        FetchContent_Declare(googletest
            URL https://codeload.github.com/google/googletest/tar.gz/refs/tags/v1.16.0
            URL_HASH SHA256=78c676fc63881529bf97bf9d45948d905a66833fbfa5318ea2cd7478cb98f399
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
        FetchContent_MakeAvailable(googletest)
    endif()
    add_executable(flux_tests tests/cpu.cpp)
    target_link_libraries(flux_tests PRIVATE flux_core GTest::gtest_main)
    include(GoogleTest)
    gtest_discover_tests(flux_tests)
endif()

option(FLUX_VIEWER "Build the interactive OpenGL viewer" ON)
if(FLUX_VIEWER)
    enable_language(C)
    find_package(OpenGL REQUIRED)
    find_package(glfw3 3.3 REQUIRED)
    find_package(glm CONFIG REQUIRED)
    include(FetchContent)
    FetchContent_Declare(glad
        URL https://codeload.github.com/Dav1dde/glad/tar.gz/refs/tags/v2.0.8
        URL_HASH SHA256=44f06f9195427c7017f5028d0894f57eb216b0a8f7c4eda7ce883732aeb2d0fc
        SOURCE_SUBDIR cmake
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_Declare(imgui
        URL https://codeload.github.com/ocornut/imgui/tar.gz/refs/tags/v1.91.9b
        URL_HASH SHA256=8e1bbc76c71d74fef2fb85db7e7ca8eba13d6a86623c54992b60162db554ffdb
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(glad imgui)
    glad_add_library(flux_glad STATIC REPRODUCIBLE API gl:core=3.3 EXTENSIONS NONE)

    add_library(flux_imgui STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
    target_include_directories(flux_imgui PUBLIC ${imgui_SOURCE_DIR})
    target_link_libraries(flux_imgui PUBLIC glfw PRIVATE ${CMAKE_DL_LIBS})

    add_executable(flux src/viewer.cpp src/renderer.cpp)
    target_link_libraries(flux PRIVATE flux_core flux_glad flux_imgui glm::glm OpenGL::GL)
endif()

option(FLUX_CUDA "Build the CUDA backend" ON)
if(FLUX_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA compute architectures")
        endif()
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        add_library(flux_cuda src/cuda_simulation.cu)
        target_link_libraries(flux_cuda PUBLIC flux_core CUDA::cudart)
        set_target_properties(flux_cuda PROPERTIES
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
        target_compile_options(flux_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
        if(BUILD_TESTING)
            add_executable(flux_cuda_tests tests/cuda.cpp)
            target_link_libraries(flux_cuda_tests PRIVATE flux_cuda GTest::gtest_main)
            gtest_discover_tests(flux_cuda_tests)
        endif()
    else()
        message(STATUS "CUDA compiler unavailable. Building CPU targets.")
    endif()
endif()

add_executable(flux_bench src/benchmark.cpp)
target_link_libraries(flux_bench PRIVATE flux_core)
if(TARGET flux_cuda)
    target_link_libraries(flux_bench PRIVATE flux_cuda)
    target_compile_definitions(flux_bench PRIVATE FLUX_HAS_CUDA)
endif()

if(TARGET flux AND TARGET flux_cuda)
    target_sources(flux PRIVATE src/interop.cpp)
    target_link_libraries(flux PRIVATE flux_cuda)
    target_compile_definitions(flux PRIVATE FLUX_HAS_CUDA)
endif()

if(TARGET flux_cuda AND TARGET CUDA::nvtx3)
    target_link_libraries(flux_bench PRIVATE CUDA::nvtx3)
    target_compile_definitions(flux_bench PRIVATE FLUX_NVTX)
    if(TARGET flux)
        target_link_libraries(flux PRIVATE CUDA::nvtx3)
        target_compile_definitions(flux PRIVATE FLUX_NVTX)
    endif()
endif()
