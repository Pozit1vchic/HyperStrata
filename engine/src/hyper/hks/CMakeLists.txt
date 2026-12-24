if(STRATA_BUILD_TESTS)
  add_executable(hyper-hks-policy-test policy_test.cpp)
  target_compile_features(hyper-hks-policy-test PRIVATE cxx_std_17)
  add_test(NAME hyper_hks_policy COMMAND hyper-hks-policy-test)
endif()
if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND TARGET strata_poly_kernels)
  # Recompute the profile ABI if code, policy or numerical helper changes. Apply to precisely one TU
  # in its defining target's directory, not every CUDA kernel in this project.
  set(_sources ${PROJECT_SOURCE_DIR}/src/poly/nemochonk_kernels.cu
    ${PROJECT_SOURCE_DIR}/src/poly/nemochonk_attention_split_math.inl
    ${PROJECT_SOURCE_DIR}/src/poly/nemochonk_kernels.hpp
    ${PROJECT_SOURCE_DIR}/src/poly/kernels.cu
    ${PROJECT_SOURCE_DIR}/include/strata/poly/kernels.hpp
    ${PROJECT_SOURCE_DIR}/include/strata/kernels/q8_1_finite.hpp
    ${PROJECT_SOURCE_DIR}/include/strata/kernels/dp4a.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime.cuh ${CMAKE_CURRENT_SOURCE_DIR}/policy.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/host_cpu.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/qualification.hpp ${CMAKE_CURRENT_SOURCE_DIR}/qualify.cpp)
  if(WIN32)
    # Keep windows.h, CPUID intrinsics, driver version and RPC macros away from the CUDA frontend.
    # Explicit target for CI/developers; not linked, run or added to an ordinary user build.
    add_library(hyper-hks-winrpc-compile OBJECT EXCLUDE_FROM_ALL win_rpc_compile.cpp)
    target_compile_features(hyper-hks-winrpc-compile PRIVATE cxx_std_17)
    target_compile_definitions(hyper-hks-winrpc-compile PRIVATE HYPER_HKS_WIN_PROBE=1)
    target_link_libraries(hyper-hks-winrpc-compile PRIVATE CUDA::cudart)
    set(_win_probe "${CMAKE_CURRENT_SOURCE_DIR}/win_platform.cpp")
    target_sources(strata_poly_kernels PRIVATE "${_win_probe}")
    list(APPEND _sources "${_win_probe}")
    set_property(SOURCE "${PROJECT_SOURCE_DIR}/src/poly/nemochonk_kernels.cu" TARGET_DIRECTORY strata_poly_kernels
      APPEND PROPERTY COMPILE_DEFINITIONS HYPER_HKS_WIN_PROBE=1)
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_sources})
  set(_stamp "HKS2|${CMAKE_SYSTEM_NAME}|${CMAKE_CUDA_COMPILER_VERSION}|${CMAKE_CXX_COMPILER_ID}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CUDA_ARCHITECTURES}|${CMAKE_CUDA_FLAGS}")
  foreach(_config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    string(APPEND _stamp "|${CMAKE_CUDA_FLAGS_${_config}}")
  endforeach()
  foreach(_s IN LISTS _sources)
    file(SHA256 "${_s}" _hash)
    string(APPEND _stamp "|${_hash}")
  endforeach()
  string(SHA256 _id "${_stamp}")
  set_property(SOURCE "${PROJECT_SOURCE_DIR}/src/poly/nemochonk_kernels.cu" TARGET_DIRECTORY strata_poly_kernels
    APPEND PROPERTY COMPILE_DEFINITIONS "HYPER_HKS_BUILD=\"hks2-${_id}-$<CONFIG>\"")
  add_executable(hyper-hks-qualify qualify.cpp)
  target_compile_features(hyper-hks-qualify PRIVATE cxx_std_17)
  target_include_directories(hyper-hks-qualify PRIVATE "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(hyper-hks-qualify PRIVATE strata_poly_kernels CUDA::cudart)
  set_target_properties(hyper-hks-qualify PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  strata_utf8_manifest(hyper-hks-qualify)
endif()

# Explicit local-only parity/timing tool. Never started by CTest or an ordinary build.
if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND TARGET strata_kernels)
  add_executable(hyper-mxfp4-probe EXCLUDE_FROM_ALL mxfp4_probe.cpp)
  target_compile_features(hyper-mxfp4-probe PRIVATE cxx_std_17)
  target_include_directories(hyper-mxfp4-probe PRIVATE "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(hyper-mxfp4-probe PRIVATE strata_kernels CUDA::cudart)
  set_target_properties(hyper-mxfp4-probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  strata_utf8_manifest(hyper-mxfp4-probe)
endif()
