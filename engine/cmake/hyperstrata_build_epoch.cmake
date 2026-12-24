# Build-cache provenance (used by the Windows content-aware Ninja driver).
# Once per unbound build tree, a different command-line definition makes every
# translation unit dirty even if an overlay restored earlier source mtimes.
# A stable epoch is reused on subsequent incremental builds.
set(HYPERSTRATA_BUILD_EPOCH "" CACHE STRING "Opaque source-cache binding (not a feature flag)")
if(NOT HYPERSTRATA_BUILD_EPOCH STREQUAL "")
  string(LENGTH "${HYPERSTRATA_BUILD_EPOCH}" _h_epoch_len)
  if(NOT _h_epoch_len EQUAL 32 OR NOT HYPERSTRATA_BUILD_EPOCH MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "Invalid HyperStrata build-cache epoch")
  endif()
  add_compile_definitions(HYPERSTRATA_BUILD_EPOCH_${HYPERSTRATA_BUILD_EPOCH}=1)
endif()
