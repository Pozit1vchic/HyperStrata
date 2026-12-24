# HyperStrata Windows diagnostic policy.
# Suppress known warning IDs from the 0.1.0 Windows compile log only. Errors
# remain fatal, new warning IDs remain visible, and full diagnostics can be
# restored with -DHYPERSTRATA_FULL_WARNINGS=ON.
option(HYPERSTRATA_FULL_WARNINGS "Show all MSVC and NVIDIA warnings (including known upstream diagnostic noise)" OFF)
if(WIN32 AND NOT HYPERSTRATA_FULL_WARNINGS AND NOT STRATA_WERROR)
  if(MSVC)
    # Legacy CRT APIs, intentional aligned padding, unused variables or
    # parameters, compile-time branches, shadowed local names, unsupported
    # unroll pragma, size conversions inherited from fixed model geometry.
    # This avoids moving arithmetic or changing ABIs just to quiet diagnostics.
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    set(_hyper_msvc_known 4996 4324 4100 4189 4127 4458 4459 4068 4702 4244 4267)
    foreach(_wd IN LISTS _hyper_msvc_known)
      add_compile_options(
        "$<$<COMPILE_LANGUAGE:C,CXX>:/wd${_wd}>"
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:-Xcompiler=/wd${_wd}>")
    endforeach()
  endif()
  # Existing code intentionally spells an IEEE infinity sentinel using a
  # floating constant outside float range (#221); this is not a request for
  # reduced arithmetic precision. Other IDs are unused/unreachable template
  # branches and the upcoming static-global-template-stub default notice.
  # Do NOT suppress shift-range #63, syntax recovery #12, or parser #607.
  add_compile_options("$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:--diag-suppress=177,128,221,550,20281>")
endif()
