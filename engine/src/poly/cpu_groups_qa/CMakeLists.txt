# Standalone public CPU entry point: no CUDA, GGUF, Python deps, GPU or network.
# cmake -S engine/src/poly/cpu_groups_qa -B build-cpu-qa -DCMAKE_BUILD_TYPE=Release
# cmake --build build-cpu-qa --config Release --target mx_groups_test
# ctest --test-dir build-cpu-qa -C Release --output-on-failure
cmake_minimum_required(VERSION 3.24)
project(PolyStrataCpuGroupsQA LANGUAGES CXX)
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    message(FATAL_ERROR "This test targets x86-64 AVX2. Other backends are unchanged.")
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(STRATA_QUANT_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(STRATA_CPU_X86 TRUE)
set(STRATA_BUILD_TESTS FALSE)
include("${STRATA_QUANT_ROOT}/cmake/backends/quant.cmake")
strata_quant_layer()
find_package(Threads REQUIRED)
add_executable(mx_groups_test ../cpu_mxfp4_groups_test.cpp ../cpu_experts.cpp)
target_link_libraries(mx_groups_test PRIVATE strata_quant Threads::Threads)
enable_testing()
foreach(mode IN ITEMS 0 1)
    add_test(NAME "mxfp4_groups_${mode}" COMMAND mx_groups_test)
    set_tests_properties("mxfp4_groups_${mode}" PROPERTIES
        ENVIRONMENT "STRATA_FORCE_ISA=avx2;STRATA_POLY_MXFP4_GROUPS=${mode}" SKIP_RETURN_CODE 77)
endforeach()

# Optional standalone qualification of the signed-dot decode path. On MSVC
# use the real Intel instruction with CPUID guard. GNU defaults to an exact
# AVX2 signed-dot emulation so that cloud CPUs can verify scheduling parity.
add_executable(nemo_tiles_test EXCLUDE_FROM_ALL ../nemochonk_cpu_tiles_test.cpp ../cpu_experts.cpp)
target_compile_definitions(nemo_tiles_test PRIVATE STRATA_NEMO_TEST_REAL_DISPATCH=1)
target_link_libraries(nemo_tiles_test PRIVATE strata_quant Threads::Threads)
if(MSVC)
    target_compile_options(nemo_tiles_test PRIVATE /arch:AVX2)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND MSVC_VERSION GREATER_EQUAL 1938)
        target_compile_definitions(nemo_tiles_test PRIVATE STRATA_NEMO_TEST_NATIVE=1)
    endif()
else()
    target_compile_options(nemo_tiles_test PRIVATE -mavx2 -mfma -mf16c -ffp-contract=off)
    option(STRATA_NEMO_QA_NATIVE_INT8 "Exercise VPDPBSSD on a supported test machine" OFF)
    if(STRATA_NEMO_QA_NATIVE_INT8)
        check_cxx_compiler_flag(-mavxvnniint8 STRATA_QA_COMPILER_INT8)
        if(NOT STRATA_QA_COMPILER_INT8)
            message(FATAL_ERROR "The C++ compiler does not support -mavxvnniint8")
        endif()
        target_compile_options(nemo_tiles_test PRIVATE -mavxvnniint8)
        target_compile_definitions(nemo_tiles_test PRIVATE STRATA_NEMO_TEST_NATIVE=1)
    endif()
endif()
