#=========================================================================================
# Parthenon performance portable AMR framework
# Copyright(C) 2026 The Parthenon collaboration
# Licensed under the 3-clause BSD License, see LICENSE file for details
#=========================================================================================

# This file was made in part with generative AI.

get_property(DRIVER_LIST GLOBAL PROPERTY DRIVERS_USED_IN_TESTS)
if( "solver-utils-benchmark" IN_LIST DRIVER_LIST OR NOT PARTHENON_DISABLE_EXAMPLES)
  add_executable(solver-utils-benchmark main.cpp)
  target_link_libraries(solver-utils-benchmark PRIVATE Parthenon::parthenon)
  lint_target(solver-utils-benchmark)
endif()
