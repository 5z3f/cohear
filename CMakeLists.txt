cmake_minimum_required(VERSION 3.25)

project(cohear
    VERSION 0.1.0
    DESCRIPTION "Inference for Cohere Transcribe 2.0 in C++"
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin/$<LOWER_CASE:$<CONFIG>>")
endif()

option(COHEAR_BUILD_TESTS "Build cohear tests" ${PROJECT_IS_TOP_LEVEL})
option(COHEAR_BUILD_BENCH "Build cohear benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(COHEAR_BUILD_CLI "Build the cohear command-line tool" ${PROJECT_IS_TOP_LEVEL})
option(COHEAR_CUDA "Build the CUDA backend (needs the CUDA Toolkit)" OFF)
# x86-64 builds use AVX2 and FMA; ARM64 uses NEON; anything else, or OFF, the portable fallback in src/cpu/simd.h
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
    set(cohear_x86 ON)
else()
    set(cohear_x86 OFF)
endif()
option(COHEAR_AVX2 "Use AVX2 and FMA (x86-64)" ${cohear_x86})
option(COHEAR_PROFILE "Time each step of the forward passes (see src/util/profile.h)" OFF)

add_library(cohear_build_options INTERFACE)
if(COHEAR_PROFILE)
    target_compile_definitions(cohear_build_options INTERFACE COHEAR_PROFILE)
endif()
if(MSVC)
    target_compile_options(cohear_build_options INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /WX /permissive- /utf-8 /Zc:__cplusplus /Zc:inline /EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /Oi /GL>
    )
    if(COHEAR_AVX2)
        target_compile_options(cohear_build_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
    endif()
    target_link_options(cohear_build_options INTERFACE $<$<CONFIG:Release>:/LTCG>)
    target_compile_definitions(cohear_build_options INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(cohear_build_options INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3>
    )
    if(COHEAR_AVX2)
        target_compile_options(cohear_build_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma>)
    endif()
endif()

# =============================================================================
# LIBRARY
# =============================================================================

add_library(cohear STATIC
    src/util/json.cpp
    src/util/strings.cpp
    src/util/thread_pool.cpp
    src/io/mapped_file.cpp
    src/io/safetensors.cpp
    src/io/wav.cpp
    src/audio/fft.cpp
    src/audio/chunks.cpp
    src/audio/features.cpp
    src/audio/resample.cpp
    src/text/script.cpp
    src/text/subtitles.cpp
    src/text/tokenizer.cpp
    src/text/unicode.cpp
    src/cpu/gemm.cpp
    src/cpu/ops.cpp
    src/model/weights.cpp
    src/model/encoder.cpp
    src/model/decoder.cpp
    src/model/alignment.cpp
    src/model/cpu_backend.cpp
    src/model/model.cpp
)
add_library(cohear::cohear ALIAS cohear)
target_include_directories(cohear
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_features(cohear PUBLIC cxx_std_23)
target_link_libraries(cohear PRIVATE cohear_build_options)

# the CUDA backend: kernels in C++20 (src/cuda), driven by src/model/cuda_backend.cpp; the runtime linked statically,
# so the binaries need only the NVIDIA driver
if(COHEAR_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(cohear PRIVATE
        src/cuda/driver.cpp
        src/cuda/runtime.cu
        src/cuda/kernels.cu
        src/cuda/gemm.cu
        src/cuda/attention.cu
        src/model/cuda_backend.cpp
        src/model/cuda_upload.cpp
    )
    # the target existed before CUDA was enabled, so it takes the architectures explicitly
    set_target_properties(cohear PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    # a * b + c rounds twice unless written as fmaf, as on the CPU; warnings are errors as for C++
    target_compile_options(cohear PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false --Werror all-warnings>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${MSVC}>>:-Xcompiler=/utf-8>
    )
    target_link_libraries(cohear PUBLIC CUDA::cudart_static PRIVATE ${CMAKE_DL_LIBS})
else()
    target_sources(cohear PRIVATE src/model/no_cuda_backend.cpp)
endif()

# =============================================================================
# CLI
# =============================================================================

if(COHEAR_BUILD_CLI)
    add_executable(cohear_cli tools/cli/main.cpp)
    set_target_properties(cohear_cli PROPERTIES OUTPUT_NAME cohear)
    target_link_libraries(cohear_cli PRIVATE cohear_build_options cohear::cohear)
endif()

# =============================================================================
# TESTS
# =============================================================================

if(COHEAR_BUILD_TESTS)
    include(cmake/doctest.cmake)
    enable_testing()

    add_library(cohear_test_main OBJECT tests/main.cpp)
    target_link_libraries(cohear_test_main PRIVATE cohear_build_options cohear_doctest)

    # unit tests: no model needed
    add_executable(cohear_unit_tests
        tests/unit/json_test.cpp
        tests/unit/fft_test.cpp
        tests/unit/gemm_test.cpp
        tests/unit/ops_test.cpp
    )
    target_include_directories(cohear_unit_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    if(COHEAR_CUDA)
        target_sources(cohear_unit_tests PRIVATE tests/unit/cuda_test.cpp)
    endif()
    target_link_libraries(cohear_unit_tests PRIVATE
        cohear_build_options cohear_doctest cohear_test_main cohear::cohear)
    add_test(NAME unit COMMAND cohear_unit_tests)
    set_tests_properties(unit PROPERTIES LABELS "fast" TIMEOUT 60)

    # reference tests: compare against tensors dumped from the transformers model
    set(COHEAR_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/models/cohere-transcribe-2.0-nano"
        CACHE PATH "Model directory the reference tests load")
    set(COHEAR_REFDATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/refdata"
        CACHE PATH "Directory of tensors dumped by tools/reference/dump_reference.py")
    set(COHEAR_TIMESTAMP_REFDATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/refdata-ts"
        CACHE PATH "Directory of word timestamp references (dump_reference.py --timestamps, dump_alignment_cases.py)")
    add_executable(cohear_reference_tests
        tests/reference/features_test.cpp
        tests/reference/model_test.cpp
        tests/reference/alignment_test.cpp
    )
    target_include_directories(cohear_reference_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_compile_definitions(cohear_reference_tests PRIVATE
        COHEAR_MODEL_DIR="${COHEAR_MODEL_DIR}"
        COHEAR_REFDATA_DIR="${COHEAR_REFDATA_DIR}"
        COHEAR_TIMESTAMP_REFDATA_DIR="${COHEAR_TIMESTAMP_REFDATA_DIR}"
    )
    target_link_libraries(cohear_reference_tests PRIVATE
        cohear_build_options cohear_doctest cohear_test_main cohear::cohear)
    add_test(NAME reference COMMAND cohear_reference_tests)
    set_tests_properties(reference PROPERTIES LABELS "reference" TIMEOUT 600)
endif()

# =============================================================================
# BENCHMARKS
# =============================================================================

if(COHEAR_BUILD_BENCH)
    add_executable(cohear_bench bench/bench.cpp)
    target_include_directories(cohear_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(cohear_bench PRIVATE cohear_build_options cohear::cohear)
endif()

if(COHEAR_BUILD_BENCH)
    add_executable(cohear_gemm_bench bench/gemm_bench.cpp)
    target_include_directories(cohear_gemm_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(cohear_gemm_bench PRIVATE cohear_build_options cohear::cohear)
endif()

# =============================================================================
# SERVER
# =============================================================================

option(COHEAR_BUILD_SERVER "Build the HTTP API server" ${PROJECT_IS_TOP_LEVEL})
if(COHEAR_BUILD_SERVER)
    find_package(Threads REQUIRED)
    add_executable(cohear_server
        tools/server/api.cpp
        tools/server/engine.cpp
        tools/server/http.cpp
        tools/server/main.cpp
        tools/server/metrics.cpp
    )
    # the server is a client of the public API, plus the library's util/ helpers (JSON, strings) and nothing else
    # from src/
    target_include_directories(cohear_server PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(cohear_server PRIVATE cohear_build_options cohear::cohear Threads::Threads)
    if(WIN32)
        target_link_libraries(cohear_server PRIVATE ws2_32)
    endif()
    # the page is served from web/ next to the executable
    add_custom_command(TARGET cohear_server POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/tools/server/web"
            "$<TARGET_FILE_DIR:cohear_server>/web")
endif()
